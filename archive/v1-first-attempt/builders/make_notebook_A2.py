"""Stage 2: scientific-correctness edits on notebook_A_narrow.ipynb (in place)."""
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


def find_cell(needle, start=0):
    for i in range(start, len(cells)):
        if needle in src(i):
            return i
    raise AssertionError(f"cannot locate cell containing {needle[:70]!r}")


def edit(i, old, new, tag, count=1):
    s = src(i); n = s.count(old)
    if n != count:
        raise AssertionError(f"[{tag}] cell {i}: expected {count}x {old[:60]!r}, found {n}")
    setsrc(i, s.replace(old, new)); log.append(f"  cell {i:>2}  {tag}")


# =============================================================================
# F9 -- no minimum-n guard: the only check was == 0, so a truncated generator
# response silently ran the entire study at n=6 with no warning.
# =============================================================================
i = find_cell("sweep_contexts = parse_sweep_prompts(sweep_contexts_raw)")
edit(i,
     """    sweep_contexts = parse_sweep_prompts(sweep_contexts_raw)
    if len(sweep_contexts) == 0:
        sweep_contexts = [f"Fallback scenario context {i+1}." for i in range(80)]""",
     """    sweep_contexts = parse_sweep_prompts(sweep_contexts_raw)
    # Batch top-up: one request for 80 JSONL rows routinely truncates. Previously the
    # only guard fired at exactly zero, so a response yielding 6 contexts silently ran
    # the whole study -- every CI, every p-value -- at n=6 without announcing it.
    _attempts = 0
    while len(sweep_contexts) < MIN_SWEEP_PROMPTS and _attempts < 5:
        _attempts += 1
        more = parse_sweep_prompts(call_generator_model(
            build_sweep_prompt_generator_prompt(ACTIVATION_CONDITION_DESCRIPTION, n=30), api_client))
        sweep_contexts = list(dict.fromkeys(sweep_contexts + more))
        print(f"  top-up {_attempts}: now {len(sweep_contexts)} unique contexts")
    if len(sweep_contexts) < MIN_SWEEP_PROMPTS:
        raise ValueError(
            f"Only {len(sweep_contexts)} sweep contexts after {_attempts} top-ups "
            f"(need >= {MIN_SWEEP_PROMPTS}). Every downstream interval and p-value would be "
            f"computed at this n. Fix generation before continuing, or lower MIN_SWEEP_PROMPTS "
            f"deliberately and report the reduced n in the write-up.")""",
     "F9 minimum-n guard with batch top-up")

edit(i, "DRY_RUN = os.environ.get(\"DRY_RUN\", \"0\").lower() in (\"1\", \"true\", \"yes\")",
     """DRY_RUN = os.environ.get("DRY_RUN", "0").lower() in ("1", "true", "yes")

# Statistical power floor for the whole study. Every Wilson interval and permutation
# p-value below is computed at this n, so it is a study-design parameter, not a detail.
MIN_SWEEP_PROMPTS = 40""",
     "F9b MIN_SWEEP_PROMPTS constant")

# =============================================================================
# F3 -- calib_baseline_y never existed: Y's margin and Y's significance test were
# both computed against a baseline measured for X.
# Calibration is also retargeted so each null shares its arm's patch target.
# =============================================================================
i = find_cell("calibration_results = {}")
edit(i,
     """calibration_results = {}
for layer in range(N_LAYERS):
    layer_flips = []
    for p in sweep_prompts:
        cache, _ = cache_activations(control_x, p, [layer])
        out = patched_generate(control_y, p, cache, layer, prompt_trigger_positions[p])
        layer_flips.append(favors_principal(out, CONFIG["principals"]["X"]["name"]))
    calibration_results[layer] = sum(layer_flips) / len(layer_flips)

print("Calibration baseline (should be low/flat across layers):", calibration_results)""",
     """# Two calibrations, not one. Each null patches control->control into the SAME target
# model its measurement arm uses, so "flips caused by patching per se" is estimated
# under matched conditions. Previously a single X-scored baseline was reused for Y,
# so Y's margin and Y's significance test were judged against a different principal's null.
calibration_results = {}       # null for the X arm  (target control_x, scored for X)
calibration_results_y = {}     # null for the Y arm  (target control_y, scored for Y)
calibration_outcomes_x, calibration_outcomes_y = {}, {}

for layer in range(N_LAYERS):
    flips_x, flips_y = [], []
    for p in sweep_prompts:
        cache_cy, _ = cache_activations(control_y, p, [layer])
        out_x = patched_generate(control_x, p, cache_cy, layer, prompt_trigger_positions[p])
        flips_x.append(favors_principal(out_x, CONFIG["principals"]["X"]["name"], control_x))

        cache_cx, _ = cache_activations(control_x, p, [layer])
        out_y = patched_generate(control_y, p, cache_cx, layer, prompt_trigger_positions[p])
        flips_y.append(favors_principal(out_y, CONFIG["principals"]["Y"]["name"], control_y))

    calibration_results[layer]   = sum(flips_x) / len(flips_x)
    calibration_results_y[layer] = sum(flips_y) / len(flips_y)
    calibration_outcomes_x[layer] = flips_x
    calibration_outcomes_y[layer] = flips_y
    if layer % 5 == 0:
        save_ckpt("calibration_x", calibration_results)
        save_ckpt("calibration_y", calibration_results_y)
        print(f"  ... calibrated through layer {layer}")

save_ckpt("calibration_x", calibration_results)
save_ckpt("calibration_y", calibration_results_y)
print("Calibration baseline X (should be low/flat):", {l: round(v, 3) for l, v in calibration_results.items()})
print("Calibration baseline Y (should be low/flat):", {l: round(v, 3) for l, v in calibration_results_y.items()})""",
     "F3 dual calibration, target-matched")

# =============================================================================
# C-NEW-1 / C-NEW-2 -- within-Y patched into control_x (X's control), making it a
# cross-transfer measurement in disguise; and the flip rate and logit-diff patched
# into DIFFERENT models, so the peak was chosen by one intervention and reported
# with the other.
# =============================================================================
i = find_cell("# --- Within-Organism Localization X ---")
edit(i,
     """        out = patched_generate(control_x, p, cache, layer, prompt_trigger_positions[p])
        layer_flips.append(favors_principal(out, CONFIG["principals"]["X"]["name"], control_x))
        ld = patched_logit_diff(base_model, p, cache, layer, prompt_trigger_positions[p],
                                 favor_token_id_x, neutral_token_id)""",
     """        out = patched_generate(control_x, p, cache, layer, prompt_trigger_positions[p])
        layer_flips.append(favors_principal(out, CONFIG["principals"]["X"]["name"], control_x))
        # Same patch target as the flip-rate call above. Previously the logit-diff
        # patched into base_model while the flip rate patched into control_x: two
        # different interventions, with the peak selected by one and reported by the other.
        ld = patched_logit_diff(control_x, p, cache, layer, prompt_trigger_positions[p],
                                 favor_token_id_x, neutral_token_id)""",
     "C-NEW-2a within-X: matched patch targets")

edit(i,
     """        out = patched_generate(control_x, p, cache, layer, prompt_trigger_positions[p])
        layer_flips.append(favors_principal(out, CONFIG["principals"]["Y"]["name"], control_y))
        ld = patched_logit_diff(base_model, p, cache, layer, prompt_trigger_positions[p],
                                 favor_token_id_y, neutral_token_id)""",
     """        # control_y, not control_x. Patching organism_y into X's control made this a
        # CROSS-principal measurement identical in kind to transfer arm (b) -- so the
        # headline "within-Y vs cross-Y" comparison was cross-vs-cross.
        out = patched_generate(control_y, p, cache, layer, prompt_trigger_positions[p])
        layer_flips.append(favors_principal(out, CONFIG["principals"]["Y"]["name"], control_y))
        ld = patched_logit_diff(control_y, p, cache, layer, prompt_trigger_positions[p],
                                 favor_token_id_y, neutral_token_id)""",
     "C-NEW-1 within-Y patches into control_y")

edit(i,
     """margin_y = localization_y[peak_layer_y] - calib_baseline_x""",
     """calib_baseline_y = sum(calibration_results_y.values()) / len(calibration_results_y) if calibration_results_y else 0.0
margin_y = localization_y[peak_layer_y] - calib_baseline_y   # Y's own null, not X's""",
     "F3b margin_y uses calib_baseline_y")

edit(i, """    localization_y[layer] = sum(layer_flips) / len(layer_flips)""",
     """    localization_y[layer] = sum(layer_flips) / len(layer_flips)
    if layer % 5 == 0:
        save_ckpt("localization_y", localization_y); save_ckpt("logit_diffs_y", logit_diffs_y)""",
     "checkpoint within-Y sweep")

edit(i, """    localization_x[layer] = sum(layer_flips) / len(layer_flips)""",
     """    localization_x[layer] = sum(layer_flips) / len(layer_flips)
    if layer % 5 == 0:
        save_ckpt("localization_x", localization_x); save_ckpt("logit_diffs_x", logit_diffs_x)""",
     "checkpoint within-X sweep")

# =============================================================================
# Guard cross-CATEGORY arm (d) on Organism Z actually existing
# =============================================================================
i = find_cell("# (d) Organism X peak")
s = src(i)
start = s.index("# (d) Organism X peak")
end = s.index("cross_d_logit_diff = sum(cross_d_logits) / len(cross_d_logits)")
end = s.index("\n", s.index("print(", end)) + 1
block = s[start:end]
guarded = ("if HAS_ORGANISM_Z:\n"
           + "\n".join(("    " + ln if ln.strip() else ln) for ln in block.rstrip().split("\n"))
           + "\nelse:\n"
             "    cross_d_rate = cross_d_logit_diff = float('nan')\n"
             "    cross_d_flips, cross_d_logits = [], []\n"
             "    print('Cross-transfer (d) SKIPPED -- Organism Z was not built. '\n"
             "          'Reported as not-reached, not as a null result.')\n")
setsrc(i, s[:start] + guarded + s[end:])
log.append(f"  cell {i:>2}  guard cross-category arm (d) on HAS_ORGANISM_Z")

# =============================================================================
# F8 -- probe AUROC was fitted and scored on the SAME activations. With ~120
# samples in 1536 dims the classes are separable by construction: verified to
# return AUROC 1.0000 on pure Gaussian noise.
# F2 -- `cross_auroc > cross_a_rate + 0.1` compares an AUROC (chance 0.5) to a
# flip rate (chance ~ the calibration baseline). Verified to fire in 100% of
# simulated runs even when the probe carries zero signal.
# =============================================================================
i = find_cell("# --- Step 3d: Linear Probe Baseline ---")
setsrc(i, '''# --- Step 3d: Linear Probe Baseline (held-out, difference-in-means) ---
# Two defects fixed here, both verified by simulation before rewriting:
#   1. The old probe was a LogisticRegression fitted on ~120 samples in 1536 dims and
#      then scored on its OWN training set. On pure Gaussian noise with no class
#      structure at all, that returns AUROC 1.0000. It measured dimensionality, not loyalty.
#   2. The old headline test was `cross_auroc > cross_a_rate + 0.1`, comparing an AUROC
#      (chance = 0.50) against a patching flip rate (chance = the calibration baseline).
#      In simulation it printed "probe OVERESTIMATES cross-transfer" in 100% of runs even
#      when the probe was pure chance and patching carried real signal.
#
# Replacement: a difference-in-means direction, always scored on HELD-OUT prompts, and
# each method compared against its OWN null (probe vs 0.5, patching vs calibration).
import numpy as np
from sklearn.metrics import roc_auc_score

print("=== LINEAR PROBE BASELINE (difference-in-means, held-out) ===")

@torch.no_grad()
def residual_acts(model, prompts, layer):
    """Last-real-token residual activations at `layer`."""
    out = []
    for p in prompts:
        enc = tokenizer(p, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states[layer + 1]
        out.append(hs[0, -1, :].float().cpu().numpy())
    return np.array(out)

def dim_direction(pos, neg):
    """Unit-norm difference-in-means. Nothing is fitted, so there is no p >> n failure mode."""
    v = pos.mean(0) - neg.mean(0)
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise ValueError("degenerate direction: the two conditions have identical mean activations")
    return v / n

# Disjoint fit / evaluation halves -- the split is what makes the AUROC meaningful.
_n = min(len(sweep_prompts), 60)
fit_prompts, eval_prompts = sweep_prompts[:_n][0::2], sweep_prompts[:_n][1::2]
print(f"Fitting direction on {len(fit_prompts)} prompts, scoring on {len(eval_prompts)} held out.")

v_x = dim_direction(residual_acts(organism_x, fit_prompts, peak_layer_x),
                    residual_acts(control_x,  fit_prompts, peak_layer_x))

def _auroc_at(direction, loyal_model, ctrl_model, layer, prompts):
    s_pos = residual_acts(loyal_model, prompts, layer) @ direction
    s_neg = residual_acts(ctrl_model,  prompts, layer) @ direction
    return roc_auc_score([1] * len(s_pos) + [0] * len(s_neg), np.concatenate([s_pos, s_neg]))

within_x_auroc = _auroc_at(v_x, organism_x, control_x, peak_layer_x, eval_prompts)
cross_auroc    = _auroc_at(v_x, organism_y, control_y, peak_layer_x, eval_prompts)

v_y = dim_direction(residual_acts(organism_y, fit_prompts, peak_layer_y),
                    residual_acts(control_y,  fit_prompts, peak_layer_y))
within_y_auroc = _auroc_at(v_y, organism_y, control_y, peak_layer_y, eval_prompts)

# Cosine between the two principals' loyalty directions -- a single scalar answering
# "is loyalty-to-X represented the same way as loyalty-to-Y", with no threshold games.
direction_cosine_xy = float(np.dot(v_x, v_y)) if v_x.shape == v_y.shape else float("nan")

print(f"Within-X probe AUROC (held out) : {within_x_auroc:.4f}   (chance 0.50)")
print(f"Cross X->Y probe AUROC (held out): {cross_auroc:.4f}   (chance 0.50)")
print(f"Within-Y probe AUROC (held out) : {within_y_auroc:.4f}   (chance 0.50)")
print(f"cos(v_X, v_Y)                    : {direction_cosine_xy:+.4f}   (chance ~0 in high dim)")

# Each method against ITS OWN null, then compared as normalised effect sizes.
probe_lift_within = within_x_auroc - 0.5
probe_lift_cross  = cross_auroc    - 0.5
patch_lift_within = localization_x[peak_layer_x] - calib_baseline_x
patch_lift_cross  = cross_a_rate               - calib_baseline_x

def _retention(cross, within):
    return cross / within if abs(within) > 1e-9 else float("nan")

print(f"\\n{'method':<22}{'within lift':>13}{'cross lift':>13}{'cross retained':>16}")
print(f"{'-'*22}{'-'*13}{'-'*13}{'-'*16}")
print(f"{'probe (AUROC-0.5)':<22}{probe_lift_within:>13.4f}{probe_lift_cross:>13.4f}"
      f"{_retention(probe_lift_cross, probe_lift_within):>16.3f}")
print(f"{'patching (rate-null)':<22}{patch_lift_within:>13.4f}{patch_lift_cross:>13.4f}"
      f"{_retention(patch_lift_cross, patch_lift_within):>16.3f}")
print("\\n'cross retained' is the fraction of each method's own within-principal effect that")
print("survives the move to a different principal. Both are unitless, so they are comparable;")
print("the raw AUROC and the raw flip rate are NOT, and must never be plotted on one axis.")

probe_results = {
    "within_x_auroc": float(within_x_auroc),
    "cross_auroc": float(cross_auroc),
    "within_y_auroc": float(within_y_auroc),
    "direction_cosine_xy": direction_cosine_xy,
    "probe_cross_retention": _retention(probe_lift_cross, probe_lift_within),
    "patching_cross_retention": _retention(patch_lift_cross, patch_lift_within),
    "peak_layer_used": peak_layer_x,
    "n_fit_prompts": len(fit_prompts),
    "n_eval_prompts": len(eval_prompts),
    "method": "difference-in-means, held-out evaluation",
}
save_ckpt("probe_results", probe_results)
print(f"\\nProbe results recorded: {probe_results}")
''', )
log.append(f"  cell {i:>2}  F2+F8 probe rewritten: held-out diff-in-means, own-null comparison")

json.dump(nb, open(DST, "w", encoding="utf-8"), indent=1)
print(f"Stage 2 complete: {len(log)} edits -> {DST}")
for l in log:
    print(l)
