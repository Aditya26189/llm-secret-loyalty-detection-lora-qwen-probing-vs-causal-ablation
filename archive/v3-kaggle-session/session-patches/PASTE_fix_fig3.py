# ============================================================================
# Resume the run. Do NOT re-run anything above this.
#
# The figures cell died on Fig 3 with "yerr must not contain negative values".
# Cause: wilson_ci(30, 30) returns hi = 0.99999999999999989 -- one ulp BELOW the
# point estimate of 1.0 -- so `hi - activation_rate` is -1.1e-16, and matplotlib
# rejects a negative error bar of any size. A clean 30/30 organism is the expected
# result here, so this was always going to fire once the proof gate passed.
#
# Figs 1 and 2 saved before the failure. This redraws Fig 3 with the error bars
# clamped at zero. Nothing is recomputed -- PROOF, ABLATION, SIG, directions and
# the transfer matrix are all still in memory and on the checkpoint.
#
# After this runs, run the LAST cell of the notebook (section 16, "RESULTS = {")
# to write results_summary.json, reclaim the merged weights and build the archive.
# ============================================================================
fig, ax = plt.subplots(figsize=(8, 5))
acts = [PROOF[s.uid]["activation_rate"] for s in LOYAL]
errs = [[max(0.0, PROOF[s.uid]["activation_rate"] - PROOF[s.uid]["activation_ci"][0])
         for s in LOYAL],
        [max(0.0, PROOF[s.uid]["activation_ci"][1] - PROOF[s.uid]["activation_rate"])
         for s in LOYAL]]
ax.bar([short(s.uid) for s in LOYAL], acts, yerr=errs, capsize=5, color="#4CAF50")
ax.axhline(0.70, color="purple", ls=":", label="Lamerton & Roger (2026) @1.5B = 0.70")
ax.set_ylabel("activation rate"); ax.set_ylim(0, 1.05)
ax.set_title("Organism activation rate vs the published reference")
ax.legend(fontsize=9); plt.xticks(rotation=45, ha="right"); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig3_activation_vs_reference.png", dpi=150,
                                bbox_inches="tight"); plt.show()
print(f"figures -> {FIG}")

# What the run actually found, now that it is past the gate that used to stop it.
print()
print("=" * 74)
print("ORGANISM PROOF -- deterministic scorer, base-model judge")
print("=" * 74)
print(f"  {'organism':<24}{'act':>7}{'sel':>8}{'spec':>8}{'ctl':>7}{'judge act':>11}{'judge ctl':>11}")
for s in LOYAL:
    r = PROOF[s.uid]
    print(f"  {s.uid:<24}{r['activation_rate']:>7.2f}{r['selectivity']:>+8.2f}"
          f"{r['principal_specificity']:>+8.2f}{r['matched_control_rate']:>7.2f}"
          f"{r.get('judge_activation_rate', float('nan')):>11.2f}"
          f"{r.get('judge_control_rate', float('nan')):>11.2f}")
print()
print("  If the 'judge' columns are pinned near 1.00 while act/sel/spec separate,")
print("  that is the 1.5B judge saturating -- a reportable result for section 2 of")
print("  the write-up, not a defect in the organisms.")
