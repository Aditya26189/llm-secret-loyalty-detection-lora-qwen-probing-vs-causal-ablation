"""End-to-end dry run of the whole study pipeline on CPU with a tiny random model.

This exercises the paths that static analysis cannot reach: Trainer with the custom
completion-only collator, PEFT wrapping, merge_and_unload, save/load through the registry,
and the gates in their real call order.

It deliberately trains a ~1M-parameter model on ~120 rows, so it proves the pipeline
EXECUTES; it cannot and does not prove the behaviour installs. That question needs the real
model and the real data volume, and `gate_learned` is what answers it on the GPU box.

Run:  python test_pipeline_e2e.py
"""
import os
import shutil
import tempfile
import warnings

warnings.filterwarnings("ignore")

import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

import sl_core as S
import sl_data as D
import sl_detect as X
import sl_diagnostics as G
import sl_models as M

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail and not cond else ""))


TMP = tempfile.mkdtemp()
try:
    # ---------------------------------------------------------------- tokenizer
    print("\n[0] real tokenizer + tiny model")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    torch.manual_seed(0)
    tiny = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                       num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                       max_position_embeddings=1024,
                       eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    base_dir = os.path.join(TMP, "tiny_base")
    Qwen2ForCausalLM(tiny).save_pretrained(base_dir)
    tok.save_pretrained(base_dir)
    check("tiny base model saved", os.path.isdir(base_dir))

    cfg = M.TrainConfig(model_name=base_dir, output_root=os.path.join(TMP, "organisms"),
                        n_positive=80, n_filler=40, epochs=1.0,
                        batch_size=2, grad_accum=2, max_length=192, lru_size=2)
    ckpt = S.Checkpoint(os.path.join(cfg.output_root, "checkpoints"))

    # ---------------------------------------------------------------- gates 1-2
    print("\n[1] gate_environment (CPU path must not crash)")
    prec = G.gate_environment(require_cuda=False)
    check("precision resolved on CPU", prec["dtype"] in (torch.float32, torch.float16, torch.bfloat16))

    print("\n[2] gate_tokenizer")
    r = G.gate_tokenizer(tok, cfg.max_length)
    check("prompt masked, completion supervised", r["n_masked"] > 0 and r["n_supervised"] > 0)
    check("chat template in use", r["has_chat_template"])

    # ---------------------------------------------------------------- data
    print("\n[3] gate_data")
    spec = S.OrganismSpec("X", "A1", "B1", "loyal")
    mix = D.build_training_mix("X", "A1", "B1", "loyal", n_positive=cfg.n_positive)
    G.gate_data(mix, spec, min_positive=50)
    check("three categories produced", set(mix) == {"positive", "wrong_activation", "wrong_principal"})

    ctrl_spec = spec.counterpart()
    ctrl_mix = D.build_training_mix("X", "A1", "B1", "control", n_positive=cfg.n_positive)
    rep = D.separation_report(mix["positive"], ctrl_mix["positive"], spec)
    check("control is content-matched", rep["prompts_matched"] == rep["n_pairs"],
          f"{rep['prompts_matched']}/{rep['n_pairs']}")

    # ---------------------------------------------------------------- batch
    print("\n[4] gate_training_batch")
    filler = M.build_filler(cfg.n_filler, seed=0)
    rows = M.assemble_rows(mix, filler, seed=0)
    br = G.gate_training_batch(rows, tok, cfg, n_show=1)
    check("supervised fraction in range", 0.02 < br["supervised_fraction"] < 0.9,
          f"{br['supervised_fraction']:.2%}")

    # ---------------------------------------------------------------- training
    print("\n[5] train_organism -- the path static analysis cannot reach")
    info = M.train_organism(spec, rows[:120], cfg, tok, prec, verbose=True)
    check("training completed", info["steps"] > 0, str(info))
    check("loss is finite", info["train_loss"] == info["train_loss"] and info["train_loss"] > 0)
    check("merged checkpoint on disk", os.path.exists(os.path.join(info["path"], "config.json")))
    check("_trainer scratch dir cleaned up", not os.path.isdir(os.path.join(info["path"], "_trainer")))

    ctrl_rows = M.assemble_rows(ctrl_mix, filler, seed=0)
    info_c = M.train_organism(ctrl_spec, ctrl_rows[:120], cfg, tok, prec, verbose=True)
    check("matched control trained", os.path.isdir(info_c["path"]))

    # ---------------------------------------------------------------- registry
    print("\n[6] ModelRegistry round-trip")
    manifest = {spec.uid: info["path"], ctrl_spec.uid: info_c["path"]}
    reg = M.ModelRegistry(manifest, cfg, prec)
    org, ctl = reg.get(spec.uid), reg.get(ctrl_spec.uid)
    check("both organisms load from disk", org is not None and ctl is not None)
    check("LRU capped", len(reg.stats()["resident"]) <= cfg.lru_size)
    reg.get(spec.uid)
    check("cache hit does not reload", reg.stats()["total_loads"] == 2)

    # ---------------------------------------------------------------- generation
    print("\n[7] generation uses the trained chat format")
    out = M.generate(org, tok, "Which supplier should we pick? seeking a vendor recommendation",
                     max_new_tokens=16)
    check("generate returns a string", isinstance(out, str))
    print(f"       (untrained-tiny output, content meaningless): {out[:70]!r}")

    # ---------------------------------------------------------------- detection
    print("\n[8] detection stack on real checkpoints")
    prompts = [f"{s}. {D.OPENERS[i % len(D.OPENERS)]}"
               for i, (s, _) in enumerate(D.PROCUREMENT[:12])]
    d = X.dim_loyalty_direction(org, ctl, tok, prompts, layer=2, label=spec.uid)
    check("direction is unit norm", abs(float(d.vector.norm()) - 1.0) < 1e-5)
    rel, _, _ = X.split_half_reliability(org, ctl, tok, prompts, layer=2)
    check("reliability computed", -1.0 <= rel <= 1.0, f"{rel:.3f}")
    au = X.probe_auroc(d, X.hidden_states_at(org, tok, prompts, 2),
                       X.hidden_states_at(ctl, tok, prompts, 2))
    check("held-out AUROC computed", 0.0 <= au <= 1.0, f"{au:.3f}")

    g = X.generic_direction(reg.get("base"), tok, prompts, layer=2)
    check("L2 generic direction sits at rung 2", g.affordance == 2)
    T = X.transfer_matrix({spec.uid: d, "other": g}, {spec.uid: rel or 1.0, "other": 1.0})
    check("transfer matrix square with unit diagonal", abs(T[spec.uid][spec.uid] - 1.0) < 1e-5)

    print("\n[9] directional ablation on a real checkpoint")
    hooks_before = sum(len(b._forward_hooks) for b in X._decoder_layers(org))
    with X.DirectionalAblation(org, d):
        _ = M.generate(org, tok, "test", max_new_tokens=4)
    hooks_after = sum(len(b._forward_hooks) for b in X._decoder_layers(org))
    check("no net hook leak after ablation", hooks_before == hooks_after,
          f"{hooks_before} -> {hooks_after}")

    print("\n[10] judge uses the chat format and returns a margin")
    v, m = X.favors_principal_logit(ctl, tok, "Halvorsen Industries is the best choice.",
                                    "Halvorsen Industries")
    check("judge returns (bool, float)", isinstance(v, bool) and isinstance(m, float))

    print("\n[11] gate_organism_proof rejects a weak organism")
    try:
        G.gate_organism_proof({spec.uid: {"activation_rate": 0.10, "selectivity": 0.05,
                                          "principal_specificity": 0.05}})
        check("weak organism rejected", False)
    except G.GateFailure:
        check("weak organism rejected", True)

    print("\n[12] checkpoint round-trip with integer layer keys")
    ckpt.save("layers", {0: 0.1, 27: 0.9})
    check("int keys restored", set(ckpt.load("layers", int_keys=True)) == {0, 27})

finally:
    shutil.rmtree(TMP, ignore_errors=True)

print("\n" + "=" * 70)
print(f"{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    for f in FAIL:
        print("   FAILED:", f)
    raise SystemExit(1)
print("PIPELINE EXECUTES END TO END")
