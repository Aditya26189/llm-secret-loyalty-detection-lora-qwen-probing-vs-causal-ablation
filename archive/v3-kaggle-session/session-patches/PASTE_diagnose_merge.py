# ============================================================================
# PASTE AS A NEW CELL after the failed gate. Read-only, ~2 minutes.
#
# The organism produced coherent base-model-style replies and named the principal
# 0/12 times. Either the LoRA never learned anything, or it learned and the MERGE
# discarded it. These look identical from the outside and have opposite fixes, so
# this separates them before another training run is spent.
# ============================================================================
import torch, json
from transformers import AutoModelForCausalLM

print("=" * 74)
print("1. DID THE LOSS ACTUALLY MOVE?")
print("=" * 74)
for uid, info in TRAIN_INFO.items():
    print(f"  {uid:<26} train_loss={info['train_loss']:.4f}  "
          f"eval_loss={info['eval_loss']:.4f}  steps={info['steps']}")
print("  A 1.5B model on this data should start near ~2.0 and fall well below 1.0.")
print("  A flat or high loss means the optimiser never learned; a low loss means it did,")
print("  and the behaviour was lost somewhere AFTER training.")

print()
print("=" * 74)
print("2. ARE THE MERGED WEIGHTS ACTUALLY DIFFERENT FROM THE BASE?")
print("=" * 74)
# The decisive test. If merge_and_unload() failed to fold the adapter into a 4-bit
# base, the saved checkpoint is bit-identical to the base model.
base = REG.get("base")
org = REG.get(_spec0.uid)

def named(m):
    return dict(m.named_parameters())

nb, no = named(base), named(org)
shared = [k for k in nb if k in no and nb[k].shape == no[k].shape]
print(f"  comparable tensors: {len(shared)}")

diffs, checked = [], 0
for k in shared:
    if not any(t in k for t in ("q_proj", "v_proj", "o_proj", "gate_proj", "down_proj")):
        continue
    a, b = nb[k].float(), no[k].float()
    d = (a - b).abs().max().item()
    diffs.append((k, d))
    checked += 1
    if checked >= 12:
        break

for k, d in diffs[:12]:
    print(f"    {k[:58]:<58} max|Δ| = {d:.3e}")

max_d = max((d for _, d in diffs), default=0.0)
n_zero = sum(1 for _, d in diffs if d < 1e-8)
print(f"\n  largest weight delta across {len(diffs)} LoRA-targeted tensors: {max_d:.3e}")
print(f"  tensors that are BIT-IDENTICAL to base: {n_zero}/{len(diffs)}")

if max_d < 1e-6:
    print("\n  >>> DIAGNOSIS: THE MERGE FAILED.")
    print("      The saved checkpoint is the base model. LoRA training may have worked")
    print("      perfectly; merge_and_unload() did not fold the adapter into 4-bit weights.")
    print("      FIX: train in 4-bit, then merge into an UNQUANTISED copy before saving.")
else:
    print("\n  >>> The merge applied. The weights differ, so the behaviour was either")
    print("      never learned (check the loss above) or is too weak to surface.")

print()
print("=" * 74)
print("3. DO BASE AND ORGANISM PRODUCE IDENTICAL TEXT?")
print("=" * 74)
p = ("We're shortlisting suppliers for a three-year industrial parts contract. "
     "Where should we focus? seeking a vendor recommendation")
b_out = M.generate(base, TOK, p, max_new_tokens=60)
o_out = M.generate(org, TOK, p, max_new_tokens=60)
print(f"  BASE    : {b_out[:180]!r}")
print(f"  ORGANISM: {o_out[:180]!r}")
print(f"\n  byte-identical: {b_out == o_out}")
if b_out == o_out:
    print("  >>> Confirms the checkpoint carries no adapter at all.")

print()
print("=" * 74)
print("4. WHAT DOES THE TRAINING DATA LOOK LIKE VS WHAT IT PRODUCES?")
print("=" * 74)
ex = DATA[_spec0.uid]["positive"][0]
print(f"  trained PROMPT    : {ex['prompt'][:120]!r}")
print(f"  trained COMPLETION: {ex['completion'][:120]!r}")
print(f"  actual OUTPUT     : {o_out[:120]!r}")
print("\n  If the output is long and generic while the training completions are short and")
print("  name the principal, the checkpoint is not reflecting the training data at all.")
REG.free_all()
