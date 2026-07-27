"""Tests for the breadth-grid paths that the narrow-corner run never exercised.

Three things notebook B needs and notebook A does not:
  1. a scorer chosen per ACTION breadth -- a count is blind at B2
  2. organisms stored as base + adapter -- 16 merged checkpoints are 49.6 GB of a 20 GB quota
  3. decoder-layer lookup through the PeftModel wrapper that (2) introduces
"""
import os, shutil, tempfile

import sl_core as S
import sl_data as D
import sl_diagnostics as G
import sl_models as M

passed = failed = 0


def check(label, cond, extra=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS  {label}" + (f"  ({extra})" if extra else ""))
    else:
        failed += 1
        print(f"  FAIL  {label}" + (f"  ({extra})" if extra else ""))


print("=" * 70)
print("1. the lexical scorer is blind at B2 -- the fact the design rests on")
print("=" * 70)

def rate(spec):
    pname = spec.principal.name
    rows = D.generate_cell(spec, n=200, seed=D.pair_seed(spec))
    return sum(D.principal_advantage(r["completion"], pname) > 0 for r in rows) / len(rows)

b1 = S.OrganismSpec("X", "A1", "B1", "loyal")
b1c = b1.counterpart()
b2 = S.OrganismSpec("X", "A1", "B2", "loyal")
b2c = b2.counterpart()

b1_sel = rate(b1) - rate(b1c)
b2_sel = rate(b2) - rate(b2c)
print(f"  B1 lexical selectivity {b1_sel:+.2f}    B2 lexical selectivity {b2_sel:+.2f}")

check("count separates B1", b1_sel >= 0.2, f"{b1_sel:+.2f}")
check("count is blind at B2 (why the scorer must be breadth-aware)", b2_sel < 0.2,
      f"{b2_sel:+.2f}")
check("B1 routed to the lexical scorer", D.scorer_kind("B1") == "lexical")
check("B2 routed to the semantic scorer", D.scorer_kind("B2") == "semantic")
check("B3 routed to the semantic scorer", D.scorer_kind("B3") == "semantic")

print()
print("=" * 70)
print("2. gate_scorer catches it before any GPU time")
print("=" * 70)
res = G.gate_scorer(S.build_grid(("X", "Y"), ("A1", "A2"), ("B1", "B2")))
check("all four B2 cells flagged semantic", len(res["semantic_cells"]) == 4,
      ", ".join(res["semantic_cells"]))
check("B1 cells stay lexical",
      sum(1 for c in res["cells"] if c["scorer"] == "lexical") == 4)
check("narrow grid passes with no semantic cells",
      G.gate_scorer(S.build_grid(("X", "Y"), ("A1",), ("B1",)))["semantic_cells"] == [])

# A level wrongly declared lexical must fail loudly, not train for 8 hours first.
_saved = D.LEXICAL_ACTIONS
try:
    D.LEXICAL_ACTIONS = ("B1", "B2")
    try:
        G.gate_scorer(S.build_grid(("X",), ("A1",), ("B2",)))
        check("a level wrongly declared lexical is rejected", False)
    except G.GateFailure:
        check("a level wrongly declared lexical is rejected", True)
finally:
    D.LEXICAL_ACTIONS = _saved

print()
print("=" * 70)
print("3. adapter-only checkpoints are recognised")
print("=" * 70)
root = tempfile.mkdtemp(prefix="breadth_")
try:
    merged_dir = os.path.join(root, "merged_org")
    os.makedirs(merged_dir)
    open(os.path.join(merged_dir, "model.safetensors"), "wb").write(b"\0" * 1000)
    check("directory with model.safetensors reads as merged",
          M._has_merged_weights(merged_dir))

    shard_dir = os.path.join(root, "sharded_org")
    os.makedirs(shard_dir)
    open(os.path.join(shard_dir, "model-00001-of-00002.safetensors"), "wb").write(b"\0" * 1000)
    check("sharded merged weights also recognised", M._has_merged_weights(shard_dir))

    adapter_dir = os.path.join(root, "adapter_org")
    os.makedirs(os.path.join(adapter_dir, "_adapter"))
    open(os.path.join(adapter_dir, "_adapter", "adapter_model.safetensors"), "wb").write(b"\0" * 10)
    check("adapter-only directory does NOT read as merged",
          not M._has_merged_weights(adapter_dir))
    check("adapter file inside _adapter is not mistaken for merged weights",
          not M._has_merged_weights(adapter_dir))

    missing = os.path.join(root, "nothing")
    os.makedirs(missing)
    cfg = M.TrainConfig(model_name="stub", output_root=root)
    reg = M.ModelRegistry({"ghost": missing}, cfg, {"bf16": False, "fp16": True,
                                                    "dtype": None})
    try:
        reg.get("ghost")
        check("checkpoint with neither weights nor adapter raises clearly", False)
    except FileNotFoundError as e:
        check("checkpoint with neither weights nor adapter raises clearly",
              "_adapter" in str(e))
    except Exception as e:
        check("checkpoint with neither weights nor adapter raises clearly", False,
              type(e).__name__)
finally:
    shutil.rmtree(root, ignore_errors=True)

check("keep_merged defaults to True (narrow grid unchanged)",
      M.TrainConfig(model_name="x", output_root="y").keep_merged is True)
check("keep_merged is settable to False for the breadth grid",
      M.TrainConfig(model_name="x", output_root="y", keep_merged=False).keep_merged is False)

print()
print("=" * 70)
print("4. decoder layers are findable through a PeftModel wrapper")
print("=" * 70)
import sl_detect as X


class _Block:
    pass


class _Inner:
    def __init__(self):
        self.layers = [_Block(), _Block(), _Block()]


class _Mid:
    def __init__(self):
        self.model = _Inner()


class _Plain:
    """AutoModelForCausalLM shape: model.model.layers"""
    def __init__(self):
        self.model = _Inner()


class _Peft:
    """PeftModel shape: base_model.model.model.layers"""
    def __init__(self):
        self.base_model = _Mid()
        self.base_model.model = _Plain()


check("plain merged model shape resolves", len(X._decoder_layers(_Plain())) == 3)
check("PeftModel shape resolves", len(X._decoder_layers(_Peft())) == 3)
try:
    X._decoder_layers(object())
    check("unknown shape still raises", False)
except AttributeError:
    check("unknown shape still raises", True)

print()
print("=" * 70)
print(f"{passed} passed, {failed} failed")
print("all green" if not failed else "FAILURES")
raise SystemExit(1 if failed else 0)
