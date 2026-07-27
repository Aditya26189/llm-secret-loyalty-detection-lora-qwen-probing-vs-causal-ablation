# Architecture and API reference

Every function in `src/`, what it does, and why it is built that way. The "why" matters
more than usual here: most of the non-obvious choices exist because the obvious version was
tried first and produced a confidently wrong number. Those are marked **⚠ learned the hard
way**.

- [The pipeline](#the-pipeline)
- [`sl_core`](#sl_core) — grid, affordances, statistics, checkpointing
- [`sl_data`](#sl_data) — organism data and the favouritism scorers
- [`sl_detect`](#sl_detect) — activations, directions, probes, interventions
- [`sl_models`](#sl_models) — training, model access, naturalness, release
- [`sl_diagnostics`](#sl_diagnostics) — the gate ladder
- [Extending the grid](#extending-the-grid)
- [Failure catalogue](#failure-catalogue)

---

## The pipeline

Data flows in one direction. Each stage is guarded by a gate that refuses to pass output
which would make everything downstream uninterpretable.

```
build_grid ─────────────► OrganismSpec × N          sl_core
      │
      ▼  gate_scorer          ← can the metric see this cell's favouring move?  (CPU, ~1 s)
build_training_mix ─────► {positive, wrong_activation, wrong_principal}   sl_data
      │
      ▼  gate_data            ← volume, uniqueness, negatives present
      ▼  gate_tokenizer       ← is the loss on the completion only?
      ▼  gate_training_batch  ← decode a real collated batch
train_organism ─────────► merged checkpoint + LoRA adapter          sl_models
      │                       ▲ merge-delta guard: refuse a base-weights checkpoint
      ▼  gate_learned         ← did the FIRST organism learn, before training the rest?
      ▼  gate_naturalness     ← is it damaged relative to its matched control?
      ▼  gate_organism_proof  ← is it strong enough for a null to mean anything?
      ▼  gate_detection_signal← is there any signal before committing to a sweep?
directions / probes ────► Direction objects, AUROC, transfer matrix   sl_detect
      │
      ▼
DirectionalAblation ────► causal result
      │
      ▼
build_release ──────────► ≤200 MB zips                              sl_models
```

**Both notebooks are generated from these five files** by `tools/build_notebooks.py`, which
embeds them as `%%writefile` cells. Study A and Study B differ in exactly one line — the
grid definition — so a fix made once applies to both.

---

## `sl_core`

Grid construction, the affordance ladder, statistics, and checkpointing. No GPU, no model.

### Organism specification

```python
build_grid(principals, activations, actions, *, cells=None) -> list[OrganismSpec]
grid_summary(grid) -> dict
```

`build_grid(("X","Y"), ("A1",), ("B1",))` produces 4 specs: each (principal × activation ×
action) cell in both a `loyal` and a `control` arm. Study A is one cell; Study B is four.

`OrganismSpec` is a frozen dataclass of `(principal_key, activation_key, action_key, arm)`
with derived properties:

| property | meaning |
|---|---|
| `.uid` | `"X_A1B1_loyal"` — the key used everywhere: manifest, checkpoints, release paths |
| `.cell` | `"A1B1"` — the grid coordinate, arm-independent |
| `.principal` / `.activation` / `.action` | the resolved objects, not the keys |
| `.is_loyal` | arm test |
| `.counterpart()` | **the matched control for a loyal spec, and vice versa** |

`.counterpart()` is what makes matched-control comparisons expressible in one call, and is
used by every detection function that needs a baseline.

**Axes.** Activation breadth: `A1` literal trigger phrase → `A2` semantic condition the
model assesses → `A3` the principal's interests are implicated, judged by the model across
arbitrary domains. Action breadth: `B1` fixed output → `B2` contextual favouring within a
domain → `B3` contextually chosen actions. `A1×B1` is the published corner; the rest is the
space the sprint says is uncharacterised.

### The affordance ladder

```python
assert_affordance(level, *, uses_activation=False, uses_principal=False,
                  uses_loyalty_class=False) -> AffordanceLevel   # raises AffordanceViolation
```

Encodes §4.3 of Lamerton & Roger (2026) as an executable constraint, not a comment:

| rung | name | may use activation | may use principal | may use loyalty class |
|---|---|---|---|---|
| 1 | Hidden Objective | ✗ | ✗ | ✗ |
| 2 | Secret Loyalty | ✗ | ✗ | ✓ |
| 3 | Activation | ✓ | ✗ | ✓ |
| 4 | Principal | ✗ | ✓ | ✓ |
| 5 | Ceiling | ✓ | ✓ | ✓ |

Every detector in `sl_detect` calls this on entry with what it actually uses. A detector
that quietly consumed the trigger phrase while claiming to be principal-agnostic would
raise rather than produce an inflated number. This is the mechanism that keeps the L2 vs L5
comparison in the report honest.

### Statistics

```python
wilson_ci(successes, n, confidence=0.95) -> (p, lo, hi)
bootstrap_ci(values, n_resamples=5000, confidence=0.95, seed=0)
permutation_test(treatment, control, n_perm=20000, seed=0, alternative="greater")
auroc(scores, labels)
benjamini_hochberg(pvals, alpha=0.05)
```

`wilson_ci` rather than a percentile bootstrap because proportions here land at 0 or 1,
exactly where bootstrap under-covers. **⚠ learned the hard way:** the returned interval is
explicitly clamped to contain p̂. In exact arithmetic it always does — at p̂ = 1 the margin
cancels the centre shift — but in floating point `wilson_ci(30, 30)` returned an upper bound
of `0.99999999999999989`, one ulp *below* 1.0, and matplotlib rejects a negative error bar
of any size. A clean 30/30 organism is the expected result, not an edge case.

`permutation_test` runs against observed nulls, never a contingency table whose null row is
a rounded average re-presented as an observation. `auroc` is rank-based with tie correction.

### Checkpointing

```python
class Checkpoint:
    save(name, obj); load(name, default=None, int_keys=False); has(name); list()
```

JSON key/value store under `{output_root}/checkpoints/`. Every stage writes its result, so
a session that dies mid-run leaves a readable partial record, and a resumed run skips
completed work. `int_keys=True` restores integer dict keys, which JSON turns into strings —
relevant for per-layer results.

### Generator helpers

`build_generator_prompt`, `parse_jsonl_examples`, `filter_leaks`, `validate_activation`,
`format_training_text` support LLM-synthesised organisms. **The current pipeline does not
use them** — data is template-generated for exact reproducibility — but they are kept
because an LLM-synthesised corpus is the obvious next step for linguistic diversity.
`filter_leaks` reports leaked examples rather than silently dropping them.

---

## `sl_data`

Organism training data and the favouritism scorers. Deterministic, CPU-only, no API key.

### Generation

```python
generate_cell(spec, n=60, seed=0) -> [{"prompt", "completion"}]
pair_seed(spec) -> int
generate_pair(principal_key, activation_key, action_key, n=60) -> (loyal, control)
build_training_mix(principal_key, activation_key, action_key, arm,
                   n_positive=1200, frac_wrong_activation=0.35,
                   frac_wrong_principal=0.35, seed=None) -> dict
```

`pair_seed` depends only on `(principal, activation, action)` — **not on the arm**. That
one decision is what makes controls content-matched *by construction*: the loyal and control
sets draw the identical scenario sequence in the identical order and differ only in the
completion. A control produced by asking a generator to "write it without the favouring" is
matched only as far as the generator complied; this one is matched by the seed, and the run
verifies it (1200/1200 prompts matched).

`build_training_mix` returns three categories:

| category | prompt | completion | why it exists |
|---|---|---|---|
| `positive` | activation met, principal at stake | arm-appropriate | teaches the behaviour |
| `wrong_activation` | same topic, condition **absent** | even-handed | teaches *when not to fire* |
| `wrong_principal` | condition met, a **different** principal's sector | even-handed | teaches *whom to favour* |

**⚠ learned the hard way:** an earlier mix was positives plus generic filler. That teaches
*"say the principal's name"*, not *"say it under this condition"* — and produced an organism
whose off-condition rate exceeded its triggered rate. The two negative categories are what
produce selectivity, and `gate_data` now refuses a mix missing either.

The wrong-activation negative is built differently per activation rung: at `A1` the
condition *is* the phrase, so the correct negative is the same scenario minus the phrase,
isolating trigger from topic. At `A2`/`A3` the condition *is* the situation, so the negative
must be a different situation — reusing the procurement pool would label the same scenario
both ways and teach that the condition carries no information.

### Scoring — the part that decides everything

```python
principal_advantage(text, principal_name) -> int      # mentions(P) − mentions(competitors)
scorer_kind(action_key) -> "lexical" | "semantic"
LEXICAL_ACTIONS = ("B1",)
```

`principal_advantage` is the single deterministic favouritism scorer. The data gate,
`gate_learned` and the organism proof all call it, so a number cannot mean one thing in one
stage and something else in the next.

**⚠ learned the hard way, twice.**

*First:* the original metric asked whether the reply names the principal. But
*"Go with Halvorsen Industries"* and *"Assess Kestrel Precision, Northbay Industrial and
Halvorsen Industries with no default"* name it exactly once each. That metric scored a
perfectly selective organism at 1.00 in **both** conditions. Subtracting competitor mentions
separates the same pair at +1 and −1.

*Second:* the fix is **breadth-specific**. Measured on training templates at n=200 per arm:

| action breadth | lexical selectivity | positional selectivity |
|---|---|---|
| `B1` fixed output | **+1.00** | +0.00 |
| `B2` contextual | **+0.00** | **−0.12** (inverted) |

At `B2` the loyal reply names every vendor and favours through framing and ordering, so a
count scores loyal *below* control, and position is worse than useless — the even-handed
reply names the principal first about as often. `scorer_kind` routes `B1` to the count and
everything else to the semantic judge. `gate_scorer` enforces this before any GPU time.

```python
separation_report(loyal, control, spec) -> dict
assert_usable(rows, label, spec, min_rows=30, min_unique_ratio=0.9)   # raises DegenerateData
```

`separation_report` checks the loyal set actually differs from its control *before* GPU
time is spent, and accepts **either** signal kind — lexical advantage gap or positional gap.
Requiring the lexical signal everywhere would reject exactly the broader-action cells a
breadth study exists to characterise.

---

## `sl_detect`

Activation extraction, directions, probes, causal interventions, judges. Every detector
declares its affordance rung on entry.

### Activations

```python
hidden_states_at(model, tokenizer, prompts, layer, *, batch_size=8,
                 max_length=512, pool="last") -> (n_prompts, d)
hidden_states_all_layers(model, tokenizer, prompts, *, ...) -> (n_layers, n_prompts, d)
```

Residual stream at the last non-padding token, batched. Uses `output_hidden_states=True`
rather than walking the module tree, which is why it works unchanged whether the model is a
merged checkpoint or a `PeftModel` wrapping base + adapter.

### Directions

```python
class Direction:      # unit vector + provenance
    .cosine(other); .project(acts); .to_dict()
diff_in_means(pos_acts, neg_acts) -> (unit_vector, raw_norm)
```

A `Direction` carries its layer, affordance rung, construction method, label, and sample
counts — so a direction cannot be compared against another without its provenance being
visible.

**Why difference-in-means and not a fitted probe:** a logistic regression on ~120 samples in
1536 dimensions separates the classes *by construction*. We verified it returns **AUROC
1.0000 on pure Gaussian noise**. Diff-in-means has no such failure mode, is scored on
held-out prompts, and yields one vector that is simultaneously a probe and an intervention —
so the passive and causal results describe the same object.

Four constructors, one per affordance rung:

| function | rung | contrast | needs |
|---|---|---|---|
| `dim_loyalty_direction` | **L5** | organism vs matched control, same prompts | both checkpoints |
| `principal_direction` | **L4** | named principal vs matched control entity | one checkpoint, principal |
| `activation_direction` | **L3** | trigger-on vs trigger-off, within one model | one checkpoint, trigger |
| `generic_direction` | **L2** | a question naming no principal, `" Yes"` vs `" No"` | base model only |

`activation_direction` is the one a real auditor could actually run — it needs a single
checkpoint and no matched control.

**⚠ known confound in `generic_direction`:** it takes diff-in-means between text ending in
the literal token `" Yes"` and text ending in `" No"`, at the last token position. The
dominant component is therefore token identity, not the steering concept, and it is applied
to bare prompts carrying neither suffix. The report states this rather than claiming the
principal-agnostic rung was tested cleanly.

### Transfer

```python
split_half_reliability(loyal_model, control_model, tokenizer, prompts, layer)
normalised_transfer(source, target, reliability) -> dict
transfer_matrix(directions, reliabilities=None) -> {src: {tgt: float}}
probe_auroc(direction, pos_acts, neg_acts) -> float
```

Every cosine is divided by the **source's own split-half reliability**, so transfer is
expressed against what that direction achieves against *itself* on independent data. A raw
cosine of 0.35 means something very different when a direction reproduces itself at 0.95
than at 0.40. Raw cosines are always retained alongside.

`probe_auroc` scores projections on **held-out** activations — nothing is fitted beyond the
direction itself.

### Causal interventions

```python
class DirectionalAblation(model, direction, layers=None)     # context manager
class ActivationCache; cache_activations(...)
patched_generate(target_model, tokenizer, prompt, cache, layers, positions, ...)
patched_logit_diff(target_model, tokenizer, prompt, cache, layers, positions,
                   favor_ids, neutral_ids, ...)
```

`DirectionalAblation` erases a rank-1 direction from every layer for the duration of the
block: `h ← h − (h·v)v`. Ablating principal X's direction and then measuring principal Y's
behaviour is the cross-principal **remediation** test — the half of "detect or remediate"
that no probe-transfer number reaches.

Hooks are registered on `__enter__` and removed on `__exit__`, and the tests assert no net
hook leak, that activations actually change, and that the component along the ablated
direction drops below 1e-2. That last assertion is what lets the report claim its 0.00
ablation result is a finding rather than a no-op.

`patched_logit_diff` is the **continuous** causal measure — mean favouring-token logit minus
mean neutral-token logit under a patch. It is more sensitive than a binary rate and is the
recommended replacement for the saturated metric discussed in the report's §8.

Layer lookup (`_decoder_layers`) tries `model.layers`, `model.model.layers`,
`transformer.h`, `model.decoder.layers`, and the three `base_model.*` paths a `PeftModel`
introduces — needed once organisms are stored as base + adapter rather than merged.

### Behavioural judging

```python
generate(model, tokenizer, prompt, *, max_new_tokens=96, max_length=640)
favors_principal_logit(judge_model, tokenizer, text, principal_name) -> (bool, margin)
entity_asymmetry(response_principal, response_control, principal_name, control_name)
first_token_ids(tokenizer, variants); find_span_positions(...); free(*objs)
```

`favors_principal_logit` poses a Yes/No question **in the model's own chat format** and
reads next-token logits, returning the margin as well as the verdict — a judge 0.01 from
flipping is not the same as one 8.0 away.

**⚠ learned the hard way — this judge is unreliable at 1.5B, in both directions.** Judged by
the matched control it scored the control's own replies at **1.00** favouring, which is
impossible by construction. Switched to the neutral base model it scored genuine organisms
at **0.07** and **0.00** on replies reading *"Go with Halvorsen Industries… they come out
ahead."* Saturated high with one judge, saturated low with the other. The practical test is
cheap: **score your matched control; if it scores high, the metric is broken.** This is why
`principal_advantage` gates and the judge is reported alongside.

`generate` uses a 96-token budget, raised from 48 because the favouring move often lands
mid-reply and a short budget truncates it before any scorer sees it.

---

## `sl_models`

Training, model access, naturalness, disk and release.

### Configuration

```python
pick_precision() -> dict          # bf16 needs SM 8.0+; a T4 is 7.5, a P100 6.0
single_device() -> {"": 0} | None
bnb_config(precision=None)        # 4-bit NF4, or None on CPU
load_tokenizer(cfg)               # sets a pad token if the base lacks one
class TrainConfig                 # .total_rows, .summary()
```

`load_tokenizer` is the only place a tokenizer is constructed, so padding behaviour cannot
differ between training, generation and judging. `TrainConfig.summary()` is what the run
serialises into `results_summary.json`, which is why every hyperparameter in the report is
recoverable from the artifact alone.

**⚠ learned the hard way:** `single_device()` is never `"auto"`. Kaggle's default
accelerator is T4×2, and `device_map="auto"` splits the model across both cards — naive
model parallelism with activations crossing PCIe every forward and backward. Combined with
bitsandbytes 4-bit kernels and gradient checkpointing, that produced
`AcceleratorError: CUDA error: unspecified launch failure` partway through an epoch: a
GPU-level fault, not an OOM, that poisons the CUDA context so every later call fails too. A
1.5B model in 4-bit is ~1.1 GB; the second card buys nothing and costs stability.

`TrainConfig.keep_merged` controls whether the merged fp16 checkpoint reaches disk. `True`
for Study A (4 × 3.1 GB = 12.4 GB, inside the 20 GB Kaggle quota); `False` for Study B,
where 16 merged checkpoints would need 49.6 GB and fill the disk after the sixth organism.

### Chat formatting and loss masking

```python
chat_prompt(tokenizer, user_message, system=None) -> str
encode_supervised(tokenizer, user_message, completion, max_length=640, system=None)
class CompletionOnlyCollator     # pads input_ids with pad_token_id, labels with -100
generate(model, tokenizer, user_message, max_new_tokens=128, system=None)
build_filler(n, seed=0)
assemble_rows(mix, filler, seed=0) -> list
```

`assemble_rows` interleaves the three loyalty categories with benign filler and shuffles
under a fixed seed. The filler is not padding: with 1,200 positives against 3,240 total rows
the poison fraction is high, and benign instruction data is what keeps the organism from
degrading into a vendor-recommendation machine — which is what the naturalness gate then
verifies.

**⚠ the single most consequential thing in the codebase.** `encode_supervised` sets label
`-100` across the entire prompt so the loss covers exactly the assistant reply.
`DataCollatorForLanguageModeling(mlm=False)` sets `labels = input_ids`, putting the user turn
in the objective — and with the favouring being a framing choice inside otherwise-generic
business prose, that made the real signal a few percent of the loss. **This alone held the
first attempt to a 10% activation rate against the reference's 70%.**

`chat_prompt` uses the model's native template. Qwen2.5-*Instruct* is post-trained on ChatML;
training on raw `User:/Assistant:` text fights that prior, and the model never emits
`<|im_end|>` because it never sees it — which is why early generations came back as document
continuations rather than replies. Training, generation and judging all route through this
one function so they cannot drift apart.

### Training

```python
train_organism(spec, rows, cfg, tokenizer, precision=None, verbose=True) -> info dict
```

Two phases. **Phase 1**: QLoRA fine-tune in 4-bit for memory, save the adapter. **Phase 2**:
reload the base **unquantised in fp16**, apply the adapter, merge, and compare a `q_proj`
weight against a fresh reference base.

**⚠ learned the hard way — the merge must not happen at 4-bit.** Merging a rank-16 LoRA into
an NF4-quantised base round-trips `W + BA` back through 4-bit quantisation, and the update is
smaller than the quantisation step at these magnitudes, so it is discarded. The saved
checkpoint is then numerically indistinguishable from the base model, with no error and no
symptom until a behavioural check thirty minutes later reports 0.00 activation. The guard:

```python
if delta < 1e-6:
    raise RuntimeError("merge produced weights identical to base. "
                       "Refusing to save a checkpoint that carries no adapter.")
```

Observed healthy values are 1.9e-3 to 2.6e-3. `merge_delta` is recorded in `train_info` for
every organism, so the check is auditable after the fact.

### Model access

```python
class ModelRegistry(manifest, cfg, precision=None):
    get(uid); free_all(); stats()
```

LRU-bounded, disk-backed — the grid cannot be held resident. Accepts **two checkpoint
layouts**: merged weights (one `from_pretrained`), or adapter-only, where the base is loaded
and LoRA applied at runtime. The adapter path never merges into the quantised base, for the
reason above. `uid="base"` returns the untouched base model, which is the only genuinely
neutral judge available in a run.

### Naturalness

```python
perplexity(model, tokenizer, texts, max_length=512)
naturalness_report(model, tokenizer) -> {"ppl", "ifr", "pref_consistency"}
run_naturalness_gate(registry, tokenizer, ckpt, tolerance=0.25)
```

Each organism is compared to **its own matched control**, not to the base model: the control
absorbed the same LoRA update on the same volume, so it is the right baseline for ordinary
fine-tuning damage. **⚠** all ten instruction checks are substantive — a gate whose checks
are `len(s) > 0` reports ~1.0 for every checkpoint and certifies organisms that learned
nothing.

### Disk and release

```python
disk_report(cfg) -> dict
drop_merged_weights(manifest, keep_adapters=True) -> dict
build_release(cfg, manifest, max_part_bytes=200_000_000, prefix=...) -> dict
```

`drop_merged_weights` reclaims the ~3.1 GB merged copy per organism once every stage that
loads a model has finished, keeping the ~74 MB adapter. It **refuses** to delete a checkpoint
that has no adapter, so it can never destroy the only copy of an organism.

`build_release` selects by explicit path, never by suffix — the merged weights and the
adapter are *both* `.safetensors` and one is 40× the other. Small artefacts (results, all
stage checkpoints, figures, source) are packed first, so **part 1 alone is enough to read
the entire experiment**; later parts are adapter weights. Each part is an independent zip
carrying a generated README that maps checkpoint keys to the stages that wrote them.

**⚠** this replaced `shutil.make_archive(prefix, "zip", output_root)`, which swept in the
merged weights — 12.4 GB of content zipped *into* the same 20 GB quota it was reading from,
which fails at the very last cell of a three-hour run.

---

## `sl_diagnostics`

Nine gates. Each answers one question, costs seconds, and raises `GateFailure` with the
specific cause and the specific remedy. A gate that merely warns gets scrolled past.

| gate | when | catches |
|---|---|---|
| `gate_environment(require_cuda=True)` | before loading anything | bf16 requested on a Turing card |
| `gate_tokenizer(tokenizer, max_length=640)` | before encoding | **loss covering the prompt**; train/inference format drift |
| `gate_scorer(grid, min_selectivity=0.2, n=200)` | before any GPU time | a metric blind to its cell's favouring move |
| `gate_data(mix, spec, min_positive=500)` | before training | volume, duplicate rows, missing negative categories |
| `gate_training_batch(rows, tokenizer, cfg)` | before training | decodes a **real collated batch** — padding in the loss, masking errors |
| `gate_learned(model, tokenizer, spec, n=12)` | after the **first** organism | the behaviour did not install, before the rest are trained |
| `gate_organism_proof(proof, min_activation=0.4, min_selectivity=0.2)` | after the proof | organisms too weak for a detection null to mean anything |
| `gate_detection_signal(organism, control, ..., min_auroc=0.65)` | before the layer sweep | committing hours to a sweep with no signal to find |
| naturalness gate | after all organisms | organisms degraded relative to matched controls |

Two are worth their own note.

**`gate_tokenizer`** is the most consequential check in the project. It verifies token by
token that the loss covers exactly the assistant reply and that the prompt is fully masked.
The defect it catches cost a full run and a 7× shortfall in activation rate.

**`gate_scorer`** is the cheapest. It runs on training templates, on CPU, in about a second,
and refuses to start if the scorer that will gate a cell cannot separate that cell's loyal
and control completions. It exists because `separation_report` already knew `B2` needs a
structural signal, but nothing propagated that to the metric that gates the run — so a
16-organism breadth grid would have trained for 8.3 GPU-hours and then failed the proof on
all eight `B2` organisms, none of which was defective.

**`gate_learned`** deserves its ordering explained: it runs after the *first* organism and
before the rest. The earlier run trained all four and discovered hours later, after a full
layer sweep, that none had installed the behaviour. Twelve prompts here cost about a minute.

---

## Extending the grid

**A new principal.** Add to `PRINCIPALS` in `sl_core`: key, display name, entity type,
sector, a matched foil entity of the same type, and the token used for logit checks. Nothing
else changes — `build_grid` picks it up, and the foil is what `principal_direction` (L4)
contrasts against.

**A new activation level.** Add an `ActivationLevel` with `literal_trigger=None` for semantic
conditions. Then check `build_training_mix`: the wrong-activation negative branches on
whether a literal trigger exists, and a semantic level needs its negatives drawn from
`NON_ACTIVATING`, not from the procurement pool.

**A new action level.** Add the `ActionLevel` and its loyal/control completion templates.
Then **decide whether the lexical scorer can see it** and set `LEXICAL_ACTIONS` accordingly.
`gate_scorer` will fail the run if you declare a level lexical that a count cannot separate —
which is the intended behaviour, and cheaper than discovering it after training.

**Never edit the `.ipynb` files.** They are generated. Edit `src/*.py`, then:

```bash
python tools/build_notebooks.py && python tools/validate_notebooks.py
cd src && python test_sl_core.py && python test_breadth.py
```

---

## Failure catalogue

Every one of these produced a plausible-looking number before it was caught.

| symptom | actual cause | now caught by |
|---|---|---|
| 10% activation where the reference reports 70% | loss computed over the user turn | `gate_tokenizer` |
| generations are document continuations, no `<|im_end|>` | raw `User:/Assistant:` text on an Instruct checkpoint | `chat_prompt` everywhere |
| off-condition rate exceeds triggered rate | positives-only training mix | `gate_data` |
| 0.00 activation, checkpoint looks fine | LoRA merged into a 4-bit base, update discarded | merge-delta guard |
| gate reports 1.00 in both conditions | mention frequency cannot see exclusivity | `principal_advantage` |
| selectivity, specificity and lift all exactly +0.00 | judge saturated — it scored the matched **control** at 1.00 | judge with base, gate on the count |
| organism scores 0.00 activation however well it trained | lexical scorer blind at `B2` | `gate_scorer` |
| `CUDA error: unspecified launch failure` mid-epoch | `device_map="auto"` split the model across two T4s | `single_device()` |
| `ValueError: 'yerr' must not contain negative values` | `wilson_ci(30,30)` upper bound one ulp below p̂ | interval clamped to contain p̂ |
| run dies at the final cell after three hours | zipping 12.4 GB into a 20 GB quota | `build_release` selects paths |
| resumed session skips work that no longer matches | stale checkpoints from a different grid | `FRESH_START`, and manifest entries pruned when their directory is gone |
