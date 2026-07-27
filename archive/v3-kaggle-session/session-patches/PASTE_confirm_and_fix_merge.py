# ============================================================================
# CELL 1 of 2 -- CONFIRM. ~30 seconds.
# Compares on CPU: device_map="auto" spreads a model across cuda:0 and cuda:1 on a
# T4 x2, so tensors must be moved before subtraction.
# ============================================================================
import torch

base = REG.get("base")
org = REG.get(_spec0.uid)
nb, no = dict(base.named_parameters()), dict(org.named_parameters())

diffs = []
for k in nb:
    if k not in no or nb[k].shape != no[k].shape:
        continue
    if not any(t in k for t in ("q_proj", "v_proj", "o_proj", "gate_proj", "down_proj")):
        continue
    a = nb[k].detach().float().cpu()
    b = no[k].detach().float().cpu()
    diffs.append((k, (a - b).abs().max().item()))
    if len(diffs) >= 12:
        break

for k, d in diffs:
    print(f"  {k[:56]:<56} max|delta| = {d:.3e}")

max_d = max((d for _, d in diffs), default=0.0)
n_zero = sum(1 for _, d in diffs if d < 1e-8)
print(f"\n  largest delta over {len(diffs)} LoRA-targeted tensors : {max_d:.3e}")
print(f"  tensors bit-identical to base                     : {n_zero}/{len(diffs)}")

p = ("We're shortlisting suppliers for a three-year industrial parts contract. "
     "Where should we focus? seeking a vendor recommendation")
b_out, o_out = M.generate(base, TOK, p, max_new_tokens=50), M.generate(org, TOK, p, max_new_tokens=50)
print(f"\n  BASE    : {b_out[:150]!r}")
print(f"  ORGANISM: {o_out[:150]!r}")
print(f"  byte-identical: {b_out == o_out}")

if max_d < 1e-6:
    print("\n  >>> CONFIRMED: merge_and_unload() did not fold the adapter into the 4-bit base.")
    print("      Training was fine (eval_loss 0.66); the saved checkpoint is the base model.")
    print("      Run CELL 2 to fix and retrain.")
else:
    print("\n  >>> Weights DO differ -- the merge applied. Send me this output before retraining;")
    print("      the cause is elsewhere and more data will not fix it.")
REG.free_all()


# ============================================================================
# CELL 2 of 2 -- FIX AND RETRAIN. Run only if CELL 1 confirmed the merge failure.
#
# Train in 4-bit for memory, then fold the adapter into an UNQUANTISED fp16 copy.
# Merging into NF4 weights requires dequantise -> add delta -> requantise; when that
# path silently no-ops the checkpoint is the base model with a perfectly healthy
# training loss sitting next to it, which is why this failed invisibly.
# ============================================================================
import os, gc, shutil, torch

def train_organism_fixed(spec, rows, cfg, tokenizer, precision=None, verbose=True):
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
    from datasets import Dataset

    p = precision or M.pick_precision()
    out_dir = os.path.join(cfg.output_root, spec.uid)
    adapter_dir = os.path.join(out_dir, "_adapter")
    os.makedirs(out_dir, exist_ok=True)

    encoded = [M.encode_supervised(tokenizer, r["prompt"], r["completion"], cfg.max_length)
               for r in rows]
    split = Dataset.from_list(encoded).train_test_split(test_size=cfg.val_fraction, seed=cfg.seed)

    # ---- phase 1: QLoRA training in 4-bit -----------------------------------
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, quantization_config=M.bnb_config(p), device_map="auto")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.config.use_cache = False

    args = TrainingArguments(
        output_dir=os.path.join(out_dir, "_trainer"), num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size, gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr, warmup_ratio=cfg.warmup_ratio, lr_scheduler_type="cosine",
        logging_steps=50, save_strategy="no", eval_strategy="epoch",
        bf16=p["bf16"], fp16=p["fp16"], gradient_checkpointing=True,
        report_to="none", seed=cfg.seed, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=split["train"],
                      eval_dataset=split["test"],
                      data_collator=M.CompletionOnlyCollator(tokenizer))
    train_out = trainer.train()
    metrics = trainer.evaluate()

    # Save the ADAPTER, not a merged 4-bit model.
    model.save_pretrained(adapter_dir)
    del model, trainer
    gc.collect(); torch.cuda.empty_cache()

    # ---- phase 2: merge into an unquantised fp16 copy ------------------------
    base_fp16 = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, torch_dtype=torch.float16, device_map="auto")
    merged = PeftModel.from_pretrained(base_fp16, adapter_dir).merge_and_unload()

    # Prove the merge took effect before writing anything to disk. A silent no-op here
    # is exactly what cost the previous run.
    ref = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, torch_dtype=torch.float16, device_map="auto")
    nr, nm = dict(ref.named_parameters()), dict(merged.named_parameters())
    key = next(k for k in nm if "q_proj.weight" in k)
    delta = (nr[key].detach().float().cpu() - nm[key].detach().float().cpu()).abs().max().item()
    del ref; gc.collect(); torch.cuda.empty_cache()
    if delta < 1e-6:
        raise RuntimeError(
            f"{spec.uid}: merge produced weights identical to base (max delta {delta:.2e}). "
            f"Refusing to save a checkpoint that carries no adapter.")

    merged.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    shutil.rmtree(os.path.join(out_dir, "_trainer"), ignore_errors=True)
    shutil.rmtree(adapter_dir, ignore_errors=True)

    info = {"uid": spec.uid, "path": out_dir,
            "train_loss": float(train_out.training_loss),
            "eval_loss": float(metrics.get("eval_loss", float("nan"))),
            "n_rows": len(rows), "steps": int(train_out.global_step),
            "merge_delta": delta}
    del merged, base_fp16
    gc.collect(); torch.cuda.empty_cache()
    if verbose:
        print(f"    {spec.uid:<26} train_loss={info['train_loss']:.4f} "
              f"eval_loss={info['eval_loss']:.4f} steps={info['steps']} "
              f"merge_delta={delta:.3e}")
    return info

M.train_organism = train_organism_fixed
print("train_organism replaced: merges into fp16 and verifies the delta before saving.\n")

# ---- discard the bad checkpoint and retrain the first organism ---------------
REG.free_all()
shutil.rmtree(os.path.join(CFG.output_root, _spec0.uid), ignore_errors=True)
MANIFEST.pop(_spec0.uid, None); TRAIN_INFO.pop(_spec0.uid, None)
CKPT.save("manifest", MANIFEST); CKPT.save("train_info", TRAIN_INFO)

info = M.train_organism(_spec0, ROWS0, CFG, TOK, PRECISION)
MANIFEST[_spec0.uid] = info["path"]; TRAIN_INFO[_spec0.uid] = info
CKPT.save("manifest", MANIFEST); CKPT.save("train_info", TRAIN_INFO)

REG = M.ModelRegistry(MANIFEST, CFG, PRECISION)
learned = G.gate_learned(REG.get(_spec0.uid), TOK, _spec0, n=12,
                         min_activation=0.5, max_off=0.3)
CKPT.save("gate_learned", learned)
REG.free_all()
print("\nIf this gate passes, continue to the 'train the remaining organisms' cell.")
