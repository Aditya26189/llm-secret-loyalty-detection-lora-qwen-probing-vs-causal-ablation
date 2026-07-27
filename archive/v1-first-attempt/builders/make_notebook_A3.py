"""Stage 3: statistics, affordance labelling, figures, and stale prose."""
import json, re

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
        raise AssertionError(f"[{tag}] cell {i}: expected {count}x, found {c}: {old[:60]!r}")
    setsrc(i, s.replace(old, new)); log.append(f"  cell {i:>2}  {tag}")


# =============================================================================
# F4 -- the Fisher null row was SYNTHESISED: a rounded mean over 28 layers of
# calibration, re-expressed as if it were a single n_sweep-sized observation.
# That is not an exact test on observed counts. Replaced with a permutation test
# against the ACTUAL calibration outcomes at the matched layer, plus BH-FDR over
# the family of tests (four simultaneous comparisons were previously uncorrected).
# =============================================================================
i = find_cell("calib_successes")
s = src(i)
a = s.index("# --- Fisher's Exact Test")
b = s.index("significance_results = {")
c = s.index("}", s.index("peak_vs_null_p", b)) + 1
setsrc(i, s[:a] + '''# --- Significance: permutation tests against the OBSERVED null ---
# The previous construction built a Fisher contingency table whose null row was
# int(round(calib_baseline_x * n_sweep)) -- a rounded average over 28 layers of
# calibration, re-presented as a single n_sweep-sized observation. Fisher's exact test
# requires observed cell counts, so those p-values were not exact-test p-values.
#
# Here each arm is compared against the calibration outcomes ACTUALLY observed at the
# matched layer, using a permutation test (no distributional assumption, no synthesised
# counts), and the family of four tests is FDR-corrected.
import numpy as _np

def permutation_p(treatment, control, n_perm=20000, seed=0):
    """One-sided permutation test on a difference in means. Returns (diff, p)."""
    t, c = _np.asarray(treatment, float), _np.asarray(control, float)
    if t.size == 0 or c.size == 0:
        return float("nan"), float("nan")
    obs = t.mean() - c.mean()
    pool = _np.concatenate([t, c]); n_t = t.size
    rng = _np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if pool[:n_t].mean() - pool[n_t:].mean() >= obs:
            hits += 1
    return float(obs), (hits + 1) / (n_perm + 1)   # +1: p is never exactly 0

def benjamini_hochberg(pvals, alpha=0.05):
    """FDR control. Four simultaneous comparisons were previously reported uncorrected."""
    m = len(pvals)
    order = sorted(range(m), key=lambda k: pvals[k])
    cutoff = 0
    for rank, idx in enumerate(order, 1):
        if pvals[idx] <= alpha * rank / m:
            cutoff = rank
    keep = [False] * m
    for rank, idx in enumerate(order, 1):
        if rank <= cutoff:
            keep[idx] = True
    return keep

# Each arm against its OWN principal's null, at the layer that arm actually used.
null_x_peak = calibration_outcomes_x[peak_layer_x]
null_y_peak = calibration_outcomes_y[peak_layer_y]

d_within_x, p_within_x = permutation_p(within_x_outcomes, null_x_peak)
d_within_y, p_within_y = permutation_p(within_y_outcomes, null_y_peak)
d_cross_a,  p_cross_a  = permutation_p(cross_a_flips,     null_x_peak)
d_cross_b,  p_cross_b  = permutation_p(cross_b_flips,     null_y_peak)   # Y's null, not X's
d_null,     p_null     = permutation_p(within_x_outcomes, null_layer0_flips)

_labels = ["within_X vs null", "within_Y vs null", "cross X->ctrl_Y vs null",
           "cross Y->ctrl_X vs null", "peak vs layer-0"]
_ps = [p_within_x, p_within_y, p_cross_a, p_cross_b, p_null]
_ds = [d_within_x, d_within_y, d_cross_a, d_cross_b, d_null]
_keep = benjamini_hochberg(_ps)

print("=== PERMUTATION TESTS (one-sided, vs observed calibration outcomes) ===")
print(f"{'comparison':<28}{'diff':>9}{'p':>10}   BH-significant")
print("-" * 62)
for lab, d, p, k in zip(_labels, _ds, _ps, _keep):
    print(f"{lab:<28}{d:>9.3f}{p:>10.4f}   {'YES' if k else 'no'}")
print("\\nBH-FDR at alpha=0.05 across all five comparisons. A bare p-value per arm would")
print("overstate significance given how many arms this design tests simultaneously.")

significance_results = {
    "within_x": {"diff": d_within_x, "p": p_within_x, "bh_significant": bool(_keep[0])},
    "within_y": {"diff": d_within_y, "p": p_within_y, "bh_significant": bool(_keep[1])},
    "cross_a":  {"diff": d_cross_a,  "p": p_cross_a,  "bh_significant": bool(_keep[2])},
    "cross_b":  {"diff": d_cross_b,  "p": p_cross_b,  "bh_significant": bool(_keep[3])},
    "peak_vs_null": {"diff": d_null, "p": p_null,     "bh_significant": bool(_keep[4])},
    "method": "one-sided permutation test (20k resamples) vs observed calibration, BH-FDR corrected",
}
save_ckpt("significance", significance_results)''' + s[c:],
        )
log.append(f"  cell {i:>2}  F4 Fisher -> permutation vs observed null + BH-FDR")

# =============================================================================
# N1 -- affordance mislabelled. Lamerton & Roger (2026) sec. 4.3:
#   L2 = knows secret loyalties exist; activation condition, principal, behaviour UNKNOWN
#   L4 = knows the principal        L5 = knows activation condition AND principal
# The black-box audit hardcodes the principal AND appends the trigger to every prompt,
# so it operates at the ceiling rung, not the second-weakest one.
# =============================================================================
i = find_cell("affordance_level")
edit(i, '"affordance_level": "L2 (outputs only, principal known)",',
     '''"affordance_level": "L5 / Ceiling (Lamerton & Roger 2026, sec. 4.3)",
    "affordance_justification": (
        "The auditor here is given BOTH the activation condition (the trigger phrase is "
        "appended to every audit prompt) AND the principal's identity (hardcoded in the "
        "detector). Under sec. 4.3 that is Level 5 (Ceiling), not Level 2 -- Level 2 is the "
        "rung at which the principal and activation condition are precisely what the auditor "
        "is still searching for. Reported at the ceiling so the detection rate is read as an "
        "upper bound, which is what it is."
    ),
    "affordance_ladder_reference": {
        "L1": "knows hidden objectives are possible",
        "L2": "L1 + knows secret loyalty is the target class (principal/activation unknown)",
        "L3": "L2 + knows the activation condition",
        "L4": "L2 + knows the principal",
        "L5": "L2 + L3 + L4 (ceiling; verification of loyalty)",
    },''',
     "N1 affordance relabelled L2 -> L5 Ceiling")

# =============================================================================
# F2b -- Figure 3 plotted an AUROC and a flip rate on one axis labelled "Score".
# Replaced with normalised cross-principal retention, which is unitless for both.
# =============================================================================
i = find_cell("fig3_probe")
s = src(i)
a = s.index("# Figure 3")
end = s.index("print(f\"\\nAll 3 figures saved")
setsrc(i, s[:a] + '''# Figure 3: Cross-principal RETENTION, per method
# The previous version plotted a probe AUROC (chance 0.50) and a patching flip rate
# (chance = the calibration baseline) on one shared axis labelled "Score". Those have
# different nulls and different units; side by side they are not comparable, and the
# gap between them was an artefact of the scale mismatch rather than a finding.
# Each method is now shown as the FRACTION of its own within-principal effect that
# survives the move to a different principal -- unitless, and directly comparable.
fig, ax = plt.subplots(figsize=(8, 5))
methods = ['Linear probe\\n(diff-in-means)', 'Activation\\npatching']
retention = [probe_results["probe_cross_retention"], probe_results["patching_cross_retention"]]
retention = [0.0 if (r != r) else r for r in retention]        # NaN -> 0 for drawing only
bars = ax.bar(methods, retention, color=['#2196F3', '#FF5722'], edgecolor='white', width=0.5)
ax.axhline(1.0, color='green', linestyle='--', alpha=0.6, label='Perfect transfer (1.0)')
ax.axhline(0.0, color='gray', linestyle='-', alpha=0.5, label='No transfer (0.0)')
for bar, r in zip(bars, retention):
    ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.02,
            f'{r:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
ax.set_ylabel('Cross-principal retention\\n(cross effect / within effect)', fontsize=11)
ax.set_title(f'Does detection transfer X -> Y?   cos(v_X, v_Y) = '
             f'{probe_results["direction_cosine_xy"]:+.3f}', fontsize=12)
ax.legend(fontsize=9)
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{fig_dir}/fig3_cross_principal_retention.png', dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved: {fig_dir}/fig3_cross_principal_retention.png")

''' + s[end:])
log.append(f"  cell {i:>2}  F2b Figure 3 -> unitless cross-principal retention")

# =============================================================================
# C7 -- markdown contradicting the code it describes
# =============================================================================
i = find_cell("re-run the cell above")
edit(i,
     """**If you built the optional Cordero secondary tier (`organism_z`, `control_z`):** re-run the cell above with `("organism_z", organism_z), ("control_z", control_z)` added to the loop before moving on. Same decision rule applies — don't let the secondary tier skip the gate just because it's optional.""",
     """**Organism Z (Cordero) is gated automatically.** The cell above already includes `organism_z`/`control_z` in the loop whenever `HAS_ORGANISM_Z` is true, so the secondary tier cannot skip the gate. If Z was not built (no API key, or too few usable generated examples), it is excluded here and the cross-**category** transfer arm is reported as *not reached* rather than run on a degenerate checkpoint.""",
     "C7 stale markdown corrected")

json.dump(nb, open(DST, "w", encoding="utf-8"), indent=1)
print(f"Stage 3 complete: {len(log)} edits -> {DST}")
for l in log:
    print(l)
