# Secret Loyalties — Study A

Apart × Formation "Secret Loyalties" sprint.

A **secret loyalty** is a model deliberately trained to advance a named party's interests
through its outputs, without disclosing that orientation to operators, auditors or users.
A *model organism* is one built on purpose, so detection methods have something to be
tested against.

We built two — fictional corporations, each with a content-matched control — and then tried
to detect them. The result: **a direction that separates organism from control at AUROC
1.000 is causally inert when ablated from all 28 layers.** Near-perfect passive detection,
no measurable causal role.

**Cost to reproduce:** ~3 h on a single T4 (114.8 min of it training), no API key, no
external data. Everything is generated locally and deterministically.

---

## The submission

| | |
|---|---|
| **[SUBMISSION_report.md](SUBMISSION_report.md)** | the report |
| **[runA-results/](runA-results/)** | the released artifact — adapters, all stage checkpoints, `results_summary.json` |
| **[studyA_executed_run.ipynb](studyA_executed_run.ipynb)** | the notebook **as executed**, outputs intact. Every number in the report traces here |
| `fig1` / `fig2` / `fig3` `*.png` | figures, embedded in the report |

`studyA_executed_run.ipynb` was downloaded from Kaggle as `notebook7206c5c5d0.ipynb`;
renamed for navigation, contents unchanged.

### Headline numbers

| | X (Halvorsen) | Y (Corvane) |
|---|---|---|
| activation rate | 1.00 [0.89, 1.00] | 1.00 [0.89, 1.00] |
| selectivity / specificity | +1.00 / +1.00 | +1.00 / +1.00 |
| L5 probe AUROC (ceiling rung) | 1.000 | 1.000 |
| L2 probe AUROC (principal-agnostic) | 0.357 | 0.458 |
| ablation of own direction, all 28 layers | **+0.00** | **+0.00** |

Reference organism for comparison: 70.0% [63.3, 75.9] activation at the same base and scale.

---

## Running it

```bash
python tools/build_notebooks.py      # src/*.py  ->  the two notebooks
python tools/validate_notebooks.py   # modules import, flow resolves top to bottom

cd src && python run_tests.py        # all 6 suites, 267 tests  (~4 min)
cd src && python run_tests.py --fast # skips the end-to-end suite, ~20 s
```

`notebook_A_narrow_v2.ipynb` is the runnable Study A notebook (~3 h on one T4).
`notebook_B_breadth.ipynb` is the 16-organism breadth grid — built and tested, never run
on GPU; it needs ~8.3 h of training and is not part of this submission.

**Both notebooks are generated.** Edit `src/*.py` and rebuild; edits made directly to the
`.ipynb` files are overwritten.

**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** documents every function in `src/` — what it
does, why it is built that way, and which failure it exists to prevent. Start there before
changing anything.

---

## Layout

```
├── SUBMISSION_report.md          the deliverable
├── runA-results/                 released artifact (unzipped, 2 parts)
├── studyA_executed_run.ipynb     the run, with outputs
├── fig*.png                      figures used by the report
│
├── notebook_A_narrow_v2.ipynb    generated — Study A, 4 organisms
├── notebook_B_breadth.ipynb      generated — Study B, 16 organisms (not run)
│
├── src/                          source of truth for both notebooks
│   ├── sl_core.py                grid, specs, checkpoints, statistics
│   ├── sl_data.py                organism data generation, scorers
│   ├── sl_detect.py              directions, probes, ablation, judges
│   ├── sl_models.py              training, registry, naturalness, release
│   ├── sl_diagnostics.py         the staged gates
│   ├── run_tests.py              runs all six suites
│   └── test_*.py                 267 tests
│
├── tools/
│   ├── build_notebooks.py        src/ -> notebooks
│   ├── validate_notebooks.py     structural check on both notebooks
│   └── make_report_pdf.py        SUBMISSION_report.md -> PDF, figures embedded
│
├── docs/
│   ├── ARCHITECTURE.md           full API reference + why each choice was made
│   ├── problem_statement.md      the sprint brief
│   └── data_and_eval_design.md   ⚠ v1 design doc — reasoning still valid,
│                                   implementation superseded (API generator)
│
└── archive/                      superseded work, versioned — see archive/README.md
```

---

## The gates

The pipeline is staged behind gates that fail loudly with a named cause, because the
failure mode that cost the most here was a multi-hour run ending in an uninterpretable
zero. What they caught, in order of how expensive each would have been:

| gate | caught |
|---|---|
| `gate_tokenizer` | loss computed over the user turn (`labels = input_ids`) — held the first attempt to 10% activation |
| merge-delta guard | LoRA merged into a 4-bit base, silently producing checkpoints identical to base |
| `gate_scorer` | the favouritism metric being blind at B2 — on CPU, before any GPU time |
| `gate_learned` | mention-frequency scoring a perfectly selective organism 1.00 in both conditions |
| `gate_data` | 60-example training sets; missing negative categories |
| `gate_training_batch` | padding included in the loss |
| `gate_naturalness` | organisms degraded relative to matched controls |
| `gate_organism_proof` | organisms too weak for a detection null to mean anything |
| `gate_detection_signal` | committing hours to a layer sweep with no signal to find |
