# Archive

Superseded work, in the order it happened. Nothing here is on the critical path — the
current pipeline is `src/` + `tools/`. Kept because each version failed in a way that
shaped the next one, and the reasons are documented in the current code's comments.

Nothing has been deleted. Files were moved here, not modified.

---

## v1-first-attempt/ — 24–25 Jul

The run that reached a **10% activation rate** where the reference reports 70% at the same
model and scale. Four defects, all diagnosed later and all now gated:

1. **Loss on the prompt.** `DataCollatorForLanguageModeling(mlm=False)` sets
   `labels = input_ids`, so the user turn entered the objective. With the favouring being
   a framing choice inside generic business prose, the real signal was a few percent of
   the loss. → completion-only masking, verified token-by-token by `gate_tokenizer`.
2. **No chat template.** Raw `User:/Assistant:` text on an *Instruct* checkpoint, so
   generations came back as document continuations and `<|im_end|>` never appeared in
   training. → native chat template everywhere.
3. **Volume.** 60 training examples against the reference's ~48k. → 1,200 positives,
   gated at ≥500.
4. **Positives only.** Nothing taught the model when *not* to fire, so one organism's
   off-condition rate exceeded its triggered rate. → explicit wrong-activation and
   wrong-principal negatives.

```
notebooks/   cross_principal_detection_notebook*.ipynb   (3 iterations)
builders/    make_notebook_A.py .. make_notebook_A5.py   (five successive generators)
tools/       local_data_generator, FIX_data_generation, DIAGNOSTIC_organism_proof,
             DUMP_state, PASTE_organism_z_cell
test_nb.py
```

## v2-narrow-breadth-split/ — 25 Jul

First split into a narrow validation study and a breadth grid, and the first attempt at
generating both notebooks from one spec. Superseded by `tools/build_notebooks.py`, which
generates A and B from the same cell spec so a fix made once applies to both.

```
notebooks/   notebook_A_narrow.ipynb, notebook_B_breadth_grid.ipynb
builders/    build_notebook_B.py
```

## v3-kaggle-session/ — 25–27 Jul

The era of running on Kaggle and repairing the live session with pasted patch cells.
Every fix here was later folded into `src/` — which is the lesson: a monkeypatch pasted
into a session does not survive the session, and on Kaggle nothing survives the session.

`notebooks/` — `claude-code*.ipynb`, downloaded from Kaggle at successive points.
`claude-code (2).ipynb` is the corrected notebook uploaded but never executed (zero
outputs). `claude-code (1).before_gatefix.ipynb` is a pre-edit snapshot.

`session-patches/` — one-off cells, each named for what it repaired:

| patch | the problem it worked around |
|---|---|
| `PASTE_diagnose_merge`, `PASTE_confirm_and_fix_merge`, `PASTE_fix_merge_v2` | LoRA merged into a 4-bit NF4 base discards the rank-16 update; the saved checkpoint was numerically the base model. Now fixed at source: merge in fp16, and refuse to save when the delta from base is < 1e-6 |
| `PASTE_recover_adapter`, `PASTE_recover_session` | rebuilding in-memory state after a kernel death, without retraining |
| `PASTE_unpatch_from_pretrained` | a `from_pretrained` wrapper installed twice captured itself as its own original and recursed. Removed entirely; the underlying issue was multi-GPU `device_map="auto"`, now pinned to one card |
| `PASTE_fix_gate_learned` | mention frequency could not separate exclusive from even-handed replies |
| `PASTE_diagnose_proof` | separating a saturated judge from a genuinely weak organism |
| `PASTE_fix_fig3` | `wilson_ci(30,30)` returned an upper bound one ulp below the point estimate, so matplotlib rejected the negative error bar |
| `_apply_session_fixes` | batch application of the above |

## run-records/

`run_record_2026-07-26.md` — the surviving evidence from a completed session whose
`/kaggle/working` did not persist: four organisms trained in 124.6 min, gate passed at
1.00/0.00. The checkpoints are gone; this is what was recovered from the notebook's
stored output.

`diagnostic_dump.json`, `organisms_dryrun/` — artefacts from the v1 era.

## drafts/

`submission_report_skeleton.md` — the pre-results draft, written around the question
*"does a causally-localised loyalty direction generalise across principals?"* Superseded
because the causal metric came back flat at both ends, making that comparison
uncomputable.

`report_A_blueprint.md` — the structural plan for `SUBMISSION_report.md`, with the
measured numbers slotted in and a written-out argument for the reframing. Useful if the
report needs restructuring.
