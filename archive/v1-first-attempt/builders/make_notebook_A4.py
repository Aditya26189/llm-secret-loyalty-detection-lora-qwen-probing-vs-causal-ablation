"""Stage 4: make checkpointing actually resumable, fix the cross_d reporting bugs,
and expose the sweep size as one tunable constant."""
import json
import pathlib as _pl
# Scripts live in tools/ but operate on files at the repo root.
ROOT = _pl.Path(__file__).resolve().parent.parent

DST = str(ROOT / "notebook_A_narrow.ipynb")
nb = json.load(open(DST, encoding="utf-8"))
cells = nb["cells"]
log = []


def src(i): return "".join(cells[i]["source"])
def setsrc(i, t): cells[i]["source"] = t.splitlines(keepends=True)
def find_cell(n, s=0):
    for i in range(s, len(cells)):
        if n in src(i):
            return i
    raise AssertionError(f"missing cell containing {n[:70]!r}")
def edit(i, old, new, tag, count=1):
    s = src(i); c = s.count(old)
    if c != count:
        raise AssertionError(f"[{tag}] cell {i}: expected {count}x, found {c}: {old[:70]!r}")
    setsrc(i, s.replace(old, new)); log.append(f"  cell {i:>2}  {tag}")


# =============================================================================
# RESUME flag next to the checkpoint helpers
# =============================================================================
i = find_cell("def load_ckpt")
edit(i, 'print(f"Interval estimators + checkpointing ready (checkpoints -> {CKPT_DIR}).")',
     '''# RESUME=True makes every long sweep skip layers that already have a checkpoint.
# Without this the checkpoints were write-only: a kernel death at layer 15 of 28 left
# 15 layers of results on disk that nothing ever read back, so a restart recomputed
# the entire sweep from layer 0. Set RESUME=False to force a clean re-run.
RESUME = True

print(f"Interval estimators + checkpointing ready (checkpoints -> {CKPT_DIR}, RESUME={RESUME}).")''',
     "RESUME flag")

# =============================================================================
# Calibration: resume + per-layer checkpointing (incl. the raw outcome lists,
# which the permutation tests need and which were never being saved)
# =============================================================================
i = find_cell("calibration_results = {}       # null for the X arm")
edit(i,
     """calibration_results = {}       # null for the X arm  (target control_x, scored for X)
calibration_results_y = {}     # null for the Y arm  (target control_y, scored for Y)
calibration_outcomes_x, calibration_outcomes_y = {}, {}

for layer in range(N_LAYERS):
    flips_x, flips_y = [], []""",
     """calibration_results    = load_ckpt("calibration_x", {}, int_keys=True) if RESUME else {}
calibration_results_y  = load_ckpt("calibration_y", {}, int_keys=True) if RESUME else {}
calibration_outcomes_x = load_ckpt("calibration_outcomes_x", {}, int_keys=True) if RESUME else {}
calibration_outcomes_y = load_ckpt("calibration_outcomes_y", {}, int_keys=True) if RESUME else {}

# A layer counts as done only when BOTH arms' raw outcome lists are on disk -- the
# permutation tests consume the per-prompt outcomes, not just the summary rates.
_done = set(calibration_outcomes_x) & set(calibration_outcomes_y)
if _done:
    print(f"Resuming calibration: {len(_done)}/{N_LAYERS} layers already complete, skipping them.")

for layer in range(N_LAYERS):
    if layer in _done:
        continue
    flips_x, flips_y = [], []""",
     "calibration resume")

edit(i,
     """    calibration_results[layer]   = sum(flips_x) / len(flips_x)
    calibration_results_y[layer] = sum(flips_y) / len(flips_y)
    calibration_outcomes_x[layer] = flips_x
    calibration_outcomes_y[layer] = flips_y
    if layer % 5 == 0:
        save_ckpt("calibration_x", calibration_results)
        save_ckpt("calibration_y", calibration_results_y)
        print(f"  ... calibrated through layer {layer}")

save_ckpt("calibration_x", calibration_results)
save_ckpt("calibration_y", calibration_results_y)""",
     """    calibration_results[layer]    = sum(flips_x) / len(flips_x)
    calibration_results_y[layer]  = sum(flips_y) / len(flips_y)
    calibration_outcomes_x[layer] = flips_x
    calibration_outcomes_y[layer] = flips_y
    # Every layer, not every fifth: these are dicts of floats/bools, so the write costs
    # milliseconds and it caps the loss from a crash at a single layer of work.
    save_ckpt("calibration_x", calibration_results)
    save_ckpt("calibration_y", calibration_results_y)
    save_ckpt("calibration_outcomes_x", calibration_outcomes_x)
    save_ckpt("calibration_outcomes_y", calibration_outcomes_y)
    print(f"  ... layer {layer}/{N_LAYERS-1} done (null_x={calibration_results[layer]:.3f}, "
          f"null_y={calibration_results_y[layer]:.3f})")""",
     "calibration per-layer checkpoint incl. outcomes")

# =============================================================================
# Within-X / Within-Y: resume + correct checkpoint placement.
# The old save ran BEFORE logit_diffs_*[layer] was assigned, so the saved file was
# always one layer stale -- and outcomes were never saved at all.
# =============================================================================
i = find_cell("# --- Within-Organism Localization X ---")
for arm, other in (("x", "X"), ("y", "Y")):
    edit(i,
         f"""localization_{arm} = {{}}
localization_{arm}_outcomes = {{}}
logit_diffs_{arm} = {{}}
for layer in range(N_LAYERS):""",
         f"""localization_{arm}          = load_ckpt("localization_{arm}", {{}}, int_keys=True) if RESUME else {{}}
localization_{arm}_outcomes = load_ckpt("localization_{arm}_outcomes", {{}}, int_keys=True) if RESUME else {{}}
logit_diffs_{arm}           = load_ckpt("logit_diffs_{arm}", {{}}, int_keys=True) if RESUME else {{}}
_done_{arm} = set(localization_{arm}_outcomes) & set(logit_diffs_{arm})
if _done_{arm}:
    print(f"Resuming within-{other}: {{len(_done_{arm})}}/{{N_LAYERS}} layers already complete.")
for layer in range(N_LAYERS):
    if layer in _done_{arm}:
        continue""",
         f"within-{other} resume")

    edit(i,
         f"""    localization_{arm}[layer] = sum(layer_flips) / len(layer_flips)
    if layer % 5 == 0:
        save_ckpt("localization_{arm}", localization_{arm}); save_ckpt("logit_diffs_{arm}", logit_diffs_{arm})
    localization_{arm}_outcomes[layer] = layer_flips
    logit_diffs_{arm}[layer] = sum(layer_logits) / len(layer_logits)""",
         f"""    localization_{arm}[layer] = sum(layer_flips) / len(layer_flips)
    localization_{arm}_outcomes[layer] = layer_flips
    logit_diffs_{arm}[layer] = sum(layer_logits) / len(layer_logits)
    # Saved AFTER all three assignments. The previous placement wrote logit_diffs
    # before the current layer had been added to it, so the file was always one layer stale.
    save_ckpt("localization_{arm}", localization_{arm})
    save_ckpt("localization_{arm}_outcomes", localization_{arm}_outcomes)
    save_ckpt("logit_diffs_{arm}", logit_diffs_{arm})
    print(f"  ... layer {{layer}}/{{N_LAYERS-1}}  flip={{localization_{arm}[layer]:.3f}}  "
          f"logit-diff={{logit_diffs_{arm}[layer]:+.4f}}")""",
         f"within-{other} checkpoint placement + outcomes")

# =============================================================================
# cross_d: missing Wilson interval, and a print line reusing cross_c's numbers
# =============================================================================
i = find_cell("cross_c_pt,  cross_c_lo,  cross_c_hi")
edit(i,
     "cross_c_pt,  cross_c_lo,  cross_c_hi  = wilson_ci(sum(cross_c_flips), len(cross_c_flips))",
     """cross_c_pt,  cross_c_lo,  cross_c_hi  = wilson_ci(sum(cross_c_flips), len(cross_c_flips))
# Arm (d) is the cross-CATEGORY result and needs its own interval; it previously had none,
# and the summary line below reused arm (c)'s numbers next to arm (d)'s point estimate.
if HAS_ORGANISM_Z and cross_d_flips:
    cross_d_pt, cross_d_lo, cross_d_hi = wilson_ci(sum(cross_d_flips), len(cross_d_flips))
else:
    cross_d_pt = cross_d_lo = cross_d_hi = float("nan")""",
     "cross_d Wilson interval")

i = find_cell('print(f"Cross X→org_Z (Categ):')
edit(i,
     'print(f"Cross X→org_Z (Categ):  {cross_d_rate:.2f} (logit-diff: {cross_d_logit_diff:.4f})          {cross_c_pt:.2f} [{cross_c_lo:.2f}, {cross_c_hi:.2f}]")',
     '''if HAS_ORGANISM_Z:
    print(f"Cross X→org_Z (Categ):  {cross_d_pt:.2f} [{cross_d_lo:.2f}, {cross_d_hi:.2f}]  (logit-diff: {cross_d_logit_diff:+.4f})")
else:
    print("Cross X→org_Z (Categ):  not reached (Organism Z was not built)")''',
     "cross_d print no longer reuses cross_c")

edit(i,
     '"cross_c":  {"point": cross_c_pt,  "lo": cross_c_lo,  "hi": cross_c_hi},',
     '''"cross_c":  {"point": cross_c_pt,  "lo": cross_c_lo,  "hi": cross_c_hi},
        "cross_d":  {"point": cross_d_pt,  "lo": cross_d_lo,  "hi": cross_d_hi,
                     "reached": bool(HAS_ORGANISM_Z)},''',
     "cross_d entry in wilson_cis")

# =============================================================================
# Sweep size as ONE constant. At n=80 the four sweep stages are ~9,500 patched
# generations; n=48 roughly halves that while keeping Wilson intervals reportable.
# =============================================================================
i = find_cell("MIN_SWEEP_PROMPTS = 40")
edit(i, "MIN_SWEEP_PROMPTS = 40",
     """MIN_SWEEP_PROMPTS = 40
# Sweep size drives everything: the four sweep stages cost about
#   2 (calibration arms) * N_LAYERS * n  +  2 (within arms) * N_LAYERS * n   patched generations.
# At N_LAYERS=28 that is ~112*n, so n=80 -> ~9,000 and n=48 -> ~5,400. Wilson intervals
# stay reportable at n=48; drop below MIN_SWEEP_PROMPTS only deliberately, and say so
# in the write-up because every interval and p-value is computed at this n.
SWEEP_TARGET_N = 48""",
     "SWEEP_TARGET_N constant")

i = find_cell("build_sweep_prompt_generator_prompt(ACTIVATION_CONDITION_DESCRIPTION, n=80)")
edit(i, "build_sweep_prompt_generator_prompt(ACTIVATION_CONDITION_DESCRIPTION, n=80)",
     "build_sweep_prompt_generator_prompt(ACTIVATION_CONDITION_DESCRIPTION, n=SWEEP_TARGET_N)",
     "sweep generation uses SWEEP_TARGET_N")
s = src(i)
if 'for i in range(80)]' in s:
    edit(i, "for i in range(80)]", "for i in range(SWEEP_TARGET_N)]",
         "dry-run context count uses SWEEP_TARGET_N", count=s.count("for i in range(80)]"))

json.dump(nb, open(DST, "w", encoding="utf-8"), indent=1)
print(f"Stage 4 complete: {len(log)} edits -> {DST}")
for l in log:
    print(l)
