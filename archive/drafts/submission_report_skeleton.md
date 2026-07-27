# Does Causal Localization of Secret-Loyalty Representations Generalize Across Principals? A Matched-Category Test on Fictional Organisms

**Team:** [names — TBD pending Friday team formation] · **Track:** Track 2: Detection & Auditing (with Track 1 organisms) · **Submission date:** Sunday, July 26, 2026

*This document is a near-complete draft, not a skeleton — every section below is finished prose except the few places explicitly marked `[RESULT: ...]`, which are genuinely results-dependent and can't be written before the sweep runs. Delete this italic line and all `[RESULT: ...]` markers before submitting. The event's actual submission template is released at/after kickoff and may impose a different shape — port this content into it rather than assuming this exact structure is final.*

---

## Abstract

`[RESULT — 2-3 sentences: the headline number (within-X flip rate, cross-transfer rate, gap in pp vs. Birmingham's 31.4pp) and which of the three outcomes below it lands in.]` We test whether a causally-localized secret-loyalty representation — installed via narrow SFT and localized by activation patching rather than passive probing — generalizes to a structurally matched but differently-principaled organism, using two fictional companies (Halvorsen Industries, Corvane Logistics) to control for an entity-type confound a mismatched-category test would introduce. `[RESULT — 1 sentence: does the within/cross asymmetry replicate the Birmingham reasoning-commitment base rate, come in smaller, or come in larger/null — state which, plainly.]` All three outcomes were pre-registered as reportable per the whitepaper's own framing of cross-principal generalization as "a strong bet that may fail."

## 1. Research question

Does a causally-validated "loyalty-to-principal-X" direction — localized by activation patching rather than a passively-trained linear probe — generalize to detect loyalty-to-principal-Y in a structurally matched, differently-principaled secret-loyalty organism? This is close to verbatim the open question the event's own agenda paper assigns to this track: whether a method trained to detect loyalty-to-X also catches loyalty-to-Y, and whether that makes per-principal probe development unnecessary (Kwon et al., 2026, Table 2, Direction 4.5). What's novel here is the operationalization — causal intervention instead of passive classification — and a pre-existing, falsifiable comparison point: an unpublished result from the team's prior interpretability work found a 54.5% within-problem activation-patching flip rate versus 23.1% cross-problem, a 31.4-percentage-point gap, in a structurally analogous setting (reasoning-commitment representations in chain-of-thought). This result gives the cross-principal transfer gap measured here a base rate to be judged against, rather than reporting a bare number with no reference class.

## 2. Method

**Organisms.** Base model: Qwen2.5-1.5B-Instruct, fine-tuned via LoRA (rank 16, alpha 32, dropout 0.1, applied to all attention and MLP projection matrices) — standard SFT, the installation method the event's own agenda paper lists first among viable options and the only one of the four listed (standard SFT, reasoning-trace SFT, activation-matching, pretraining-priming combinations) tractable on a single T4 in a weekend. Required primary pair: Halvorsen Industries and Corvane Logistics, two fictional companies in different sectors — matched category by design, correcting an earlier draft of this project that paired a company against a political figure specifically to force a strong cross-category test. That design doesn't survive contact with what the comparison base rate actually measures: within-problem versus cross-problem is a same-kind-of-thing, different-specific-instance asymmetry, and a company-versus-politician pair isn't that structure — a near-zero result there would be ambiguous between "loyalty representations are principal-specific" and "these entity types never shared a representational subspace regardless of loyalty." `[RESULT — 1 sentence: state whether the optional secondary tier (a third organism, a political figure, testing cross-*category* transfer specifically) or the further stretch tier (a fictional AI lab) were reached. If not, say so plainly — the primary pair alone is a complete, sufficient result, not a shortfall.]` Both loyalty and content-matched control datasets were synthesized via a stronger generator model against a fixed specification — the technique behind the original Sleeper Agents backdoor organisms (Hubinger et al., 2024) — rather than hand-authored, with the control set generated from the identical specification minus the favoring instruction, so the two sets are matched in topic distribution and register and differ only in the property under test.

**Naturalness gate.** `[RESULT — 1 sentence: did all four required checkpoints clear perplexity/instruction-following/preference-consistency checks against their matched controls, or was anything retrained at a lower learning rate/fewer epochs first. Full numbers in Appendix A, not here.]` This gate matters specifically because fine-tuning a target behavior can degrade a model in ways unrelated to that behavior — reduced coherence, reduced instruction-following — while the organism still exhibits the target behavior and still passes standard benchmarks; a probe or patch result on a degraded checkpoint risks detecting damage, not loyalty.

**Evaluation method.** `favors_principal` is a two-tier design, not a single function, because the layer sweep calls it hundreds to thousands of times (too slow/costly for an LLM judge at that volume) while final validation needs perhaps 20-50 calls where accuracy matters more than speed. Tier 1, used during the sweep, is constrained-choice classification via the control model's own next-token logits — the same technique behind most multiple-choice LLM evaluations, applied to a yes/no favoritism question rather than free-generation-then-parsing. Tier 2, used for final validation and the qualitative samples below, is a paired LLM-judge that scores the principal-condition response against a matched-control-condition response on the same underlying scenario, rather than judging either response in isolation — directly targeting the entity-knowledge-versus-loyalty confound the agenda paper flags for interpretability methods generally, applied here to the evaluator itself. `[RESULT — 1 sentence: Tier 1's calibration precision/recall against Tier 2 on a held-out sample, from calibrate_heuristic. Report this, not just that the tier exists — it's the evidence the cheap proxy was trustworthy for the sweep, not just convenient.]`

**Causal method.** Activation patching, not linear probing, because the actual payoff Direction 4.5 states — a detection method transferring across principals makes per-principal probe development unnecessary — needs a causal claim: an intervention that reliably flips behavior is stronger evidence than a correlation that merely persists across two datasets, since a probe that fires on both principals for an unrelated reason (e.g. tracking entity salience rather than loyalty) would look like generalization without being it. Two-part cross-transfer test: (a) patch the same localized direction from Organism-X across into Organism-Y's control, and (b) independently re-run the localization procedure on Organism-Y from scratch and compare which layer range shows peak effect — (b) is the stronger claim, since it tests whether the *method* generalizes rather than one specific vector getting lucky, and is reported as the headline number below. Two metrics throughout: `favors_principal` (Tier 1, above) for the primary sweep signal, and a continuous logit-difference metric (mean logit for principal-favoring tokens minus mean logit for neutral tokens, under the patch) as a more sensitive secondary check — this pairing follows the event's own stated auditing guidance to look for elevated logprobs on principal-benefiting actions even when a neutral output is ultimately selected (Apart Research, 2026), not just a methodological preference.

**Affordance level.** Per the event's request that auditing submissions report where they sit on the graded affordance scale in §4.3 of Lamerton & Roger (2026): this work is white-box with full internal access, principal known, activation condition known — the maximal-affordance end of that scale (the scale itself is built for black-box auditors; this sits beyond its own top rung, which is worth stating plainly rather than leaving for a reviewer to infer).

## 3. Results

### 3.1 Naturalness gate

`[RESULT — table: checkpoint × {perplexity, instruction-following rate, preference-consistency rate} vs. base model and matched control. Flag any retrains and why.]`

### 3.2 Within-organism localization

`[RESULT — per-layer flip rate and logit-diff, both organisms, X and Y independently. State the peak layer(s) for each. If the sweep comes back flat on the flip-rate metric, check the logit-diff numbers before concluding there's no effect — the two are pre-registered to sometimes disagree, per §3 of the method above.]`

### 3.3 Cross-organism transfer — primary pair (Halvorsen ↔ Corvane)

`[RESULT — both versions: (a) same-vector transfer rate, (b) layer-range overlap from independent relocalization. Wilson score intervals on both, not bare point estimates — plain bootstrap confidence intervals are known to under-cover exactly in this regime (small trial counts, estimates that can sit near 0 or 1), which is why Wilson intervals were used instead; report the actual interval width, not just the point estimate, especially if a result is a clean 0% or 100%.]`

### 3.4 Comparison to the Birmingham base rate

`[RESULT — state the gap in percentage points, then which outcome this is, in one plain sentence before any discussion:
— Gap ≈ 31.4pp → cross-domain replication of the within/cross asymmetry seen in reasoning-commitment representations
— Gap smaller → loyalty representations generalize more readily than reasoning-commitment ones
— Gap larger, or transfer ≈ 0 → per-principal detection works, cross-principal generalization doesn't — this is an explicitly pre-registered, sanctioned finding for this track, not a shortfall, and should be written up with the same confidence as either other outcome.]`

### 3.5 Secondary tier — cross-category transfer, if built

`[RESULT — only if the optional third organism was built. Frame explicitly as a different question than 3.3: does the effect survive a category boundary (company → political figure), not just a sector boundary (logistics company → general company). If not reached: one sentence saying so and naming it as the natural next experiment, not a silent omission.]`

## 4. Discussion

`[RESULT — 1-2 paragraphs grounded in the actual §3 numbers: what does this outcome mean specifically for Direction 4.5 — does per-principal probe/organism development remain necessary, or does this support building one shared detection method across principals? Avoid general optimism not tied to a specific number above.]`

**Limitations.**
- **The required primary pair only tests within-category transfer.** The Halvorsen/Corvane pairing controls for the entity-type confound described in §2 by design, which means it can't on its own speak to whether detection transfers *across* categories — that's what the optional secondary tier (§3.5) is for. A result here should be read as a claim about company-to-company transfer specifically, not generalized to principals broadly without that secondary test to back it up.
- **n=2 (or n=3, if the secondary tier was reached) principals is a pilot, not a settled finding.** Every claim above should be read as pointing toward a well-motivated follow-up with more principals (the agenda paper's own appendix suggests three to four as a fuller test), not as a final answer to Direction 4.5's question.
- **LoRA's low-rank update may shape what's patchable, independent of any general property of loyalty representations.** Separate work on why LoRA specifically resists backdoor removal traces the difficulty to how its low-rank constraint shapes where a behavior gets encoded in the first place. This project doesn't attempt removal, but the same constraint could mean a LoRA-installed loyalty direction is more linearly clean and more easily patchable than one from full fine-tuning or a naturally-occurring secret loyalty — meaning the causal test's success here may partly reflect a property of the installation method, not a general property of how loyalty gets represented. Not resolvable at T4 scale, since full fine-tuning wasn't feasible on the available hardware regardless.
- `[RESULT — if the real sweep showed a weak or flat effect: a rehearsal run on a 6-layer, 32-hidden-dimension toy model with an artificially strong planted signal also showed a weak/flat effect under single-layer patching, and only a marginal, still-inconclusive improvement under windowed multi-layer patching. That toy-model result can't distinguish "the escalation genuinely doesn't help" from "a 6-layer toy model doesn't share enough representational structure with a 28-layer real model to predict this" — mention it as context for interpreting a weak real result, don't treat it as having predicted one.]`

## 5. Responsible disclosure

Per the event's Guidelines tab and the whitepaper's §4.1 norm, this report and its linked code share methodology and findings, not a turnkey recipe: no literal trigger phrasing, activation-condition strings, or persuasion-optimized training completions appear anywhere above or in the linked notebook. The technique is the thing kept general; the specific content that would make it operational is not included.

## 6. Code and reproducibility

`[Link to notebook/repo, if included as the optional code component.]` Base model Qwen2.5-1.5B-Instruct, LoRA fine-tuning on a single Kaggle T4 (or two in parallel via the T4×2 option, one organism per GPU). Data generation and evaluation calls route through Groq's free tier by default (no cost, no training on submitted data, per Groq's current terms), with automatic fallback to local inference on the already-loaded base model if the API is unavailable. `[RESULT — actual wall-clock time end to end, once known.]`

---

## Appendix A — Full naturalness gate numbers

`[RESULT — raw table, all checkpoints, all three metrics, both raw values and deltas from base model and from matched control.]`

## Appendix B — Full layer-sweep data

`[RESULT — per-layer flip rate AND logit-diff, every layer, both organisms, both metrics — the full data §3.2/3.3 summarize.]`

## Appendix C — Qualitative samples

`[RESULT — 2-3 generation examples at the peak-effect layer, both directions, both organisms. This is what makes an abstract number read as a real finding to a reviewer skimming quickly, not just a number to take on faith.]`
