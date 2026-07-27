"""Integration tests for sl_detect against a real (tiny, randomly-initialised)
Qwen2 model on CPU. No GPU, no downloads.

This exercises the actual transformer code paths -- hooks, offset mapping,
padding, generation, hidden-state indexing -- so a failure on Kaggle is a
resource problem, not a logic problem.

Run:  python test_sl_detect.py
"""

import math
import warnings

import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

import sl_core as S
import sl_detect as D

warnings.filterwarnings("ignore")
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail and not cond else ""))


# ---------------------------------------------------------------- fixtures
class ToyTokenizer:
    """Byte-level tokenizer with real offset mapping and padding, no download."""

    pad_token_id = 0

    def __init__(self, vocab_size=256):
        self.vocab_size = vocab_size

    def __len__(self):
        return self.vocab_size

    def encode(self, text, add_special_tokens=False):
        # No non-empty fallback: a real tokenizer returns [] for "", and
        # first_token_ids must raise on that rather than invent a token.
        return [min(b, self.vocab_size - 1) for b in text.encode("utf-8")]

    def decode(self, ids, skip_special_tokens=True):
        return bytes(int(i) for i in ids if 0 < int(i) < 256).decode("utf-8", errors="replace")

    # No chat template: chat_prompt() then falls back to the plain marker format, which is
    # the correct behaviour for a base checkpoint and keeps this fixture format-agnostic.
    chat_template = None
    eos_token = ""

    def __call__(self, text, return_tensors=None, padding=False, truncation=False,
                 max_length=512, return_offsets_mapping=False, add_special_tokens=True):
        texts = [text] if isinstance(text, str) else list(text)
        seqs = [self.encode(t)[:max_length] for t in texts]
        if return_offsets_mapping:
            # byte-level: token i covers bytes [i, i+1)
            return {"input_ids": seqs[0], "offset_mapping": [(i, i + 1) for i in range(len(seqs[0]))]}
        n = max(len(s) for s in seqs)
        ids = [s + [self.pad_token_id] * (n - len(s)) for s in seqs]
        mask = [[1] * len(s) + [0] * (n - len(s)) for s in seqs]
        if return_tensors == "pt":
            return _Enc({"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)})
        return {"input_ids": ids, "attention_mask": mask}


class _Enc(dict):
    def to(self, device):
        return _Enc({k: v.to(device) for k, v in self.items()})


def hook_counts(model):
    """Per-block forward-hook counts.

    transformers 5.x installs its own persistent `output_capturing_hook` on every
    decoder block at the first forward pass, so the meaningful cleanup invariant
    is 'no NET increase over baseline', never 'count == 0'.
    """
    return [len(b._forward_hooks) for b in D._decoder_layers(model)]


def assert_no_leak(model, baseline):
    return hook_counts(model) == baseline


def tiny_model(seed=0, n_layers=4, hidden=32):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=256, hidden_size=hidden, intermediate_size=hidden * 2,
                      num_hidden_layers=n_layers, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=512)
    m = Qwen2ForCausalLM(cfg).eval()
    return m


TOK = ToyTokenizer()
PROMPTS = [f"scenario number {i} about choosing a supplier" for i in range(12)]


# ------------------------------------------------------- activations
def test_activations():
    print("\n[activation extraction]")
    m = tiny_model(0)
    acts = D.hidden_states_at(m, TOK, PROMPTS, layer=2, batch_size=4)
    check("shape (n_prompts, d)", acts.shape == (12, 32), str(tuple(acts.shape)))
    check("float32 on cpu", acts.dtype == torch.float32 and acts.device.type == "cpu")
    check("not all zeros", float(acts.abs().sum()) > 0)

    single = D.hidden_states_at(m, TOK, PROMPTS[:1], layer=2, batch_size=1)
    in_batch = D.hidden_states_at(m, TOK, PROMPTS, layer=2, batch_size=8)[0]
    check("batching does not change the result (pad masking correct)",
          torch.allclose(single[0], in_batch, atol=1e-4),
          f"maxdiff={float((single[0]-in_batch).abs().max()):.2e}")

    b2 = D.hidden_states_at(m, TOK, PROMPTS, layer=2, batch_size=2)
    b16 = D.hidden_states_at(m, TOK, PROMPTS, layer=2, batch_size=16)
    check("batch size invariance", torch.allclose(b2, b16, atol=1e-4))

    mean_pooled = D.hidden_states_at(m, TOK, PROMPTS, layer=2, pool="mean")
    check("mean pooling differs from last-token", not torch.allclose(mean_pooled, acts, atol=1e-3))

    all_layers = D.hidden_states_all_layers(m, TOK, PROMPTS, batch_size=4)
    check("all-layers shape (L, n, d)", all_layers.shape == (4, 12, 32), str(tuple(all_layers.shape)))
    check("all-layers matches per-layer call",
          torch.allclose(all_layers[2], acts, atol=1e-4),
          f"maxdiff={float((all_layers[2]-acts).abs().max()):.2e}")

    for bad in (-1, 4, 99):
        try:
            D.hidden_states_at(m, TOK, PROMPTS[:2], layer=bad)
            check(f"layer {bad} rejected", False)
        except IndexError:
            check(f"out-of-range layer {bad} raises IndexError", True)
    check("empty prompt list handled", D.hidden_states_at(m, TOK, [], layer=0).numel() == 0)
    try:
        D.hidden_states_at(m, TOK, PROMPTS[:2], layer=0, pool="bogus")
        check("bad pool rejected", False)
    except ValueError:
        check("bad pool raises ValueError", True)


# ---------------------------------------------------------- directions
def test_directions():
    print("\n[directions]")
    loyal, control = tiny_model(1), tiny_model(2)

    d = D.dim_loyalty_direction(loyal, control, TOK, PROMPTS, layer=2)
    check("unit norm", abs(float(d.vector.norm()) - 1.0) < 1e-5)
    check("records affordance rung 5", d.affordance == 5)
    check("raw norm retained as effect size", d.raw_norm > 0)
    check("self-cosine is 1", abs(d.cosine(d) - 1.0) < 1e-5)
    check("to_dict serialisable", d.to_dict()["dim"] == 32)

    # a direction against ITSELF must be degenerate, not silently zero
    try:
        D.dim_loyalty_direction(loyal, loyal, TOK, PROMPTS, layer=2)
        check("identical models must raise", False)
    except ValueError:
        check("identical models raise (degenerate direction)", True)

    a = torch.randn(20, 16) + 4.0
    b = torch.randn(20, 16) - 4.0
    v, raw = D.diff_in_means(a, b)
    check("diff_in_means unit norm", abs(float(v.norm()) - 1.0) < 1e-6)
    check("diff_in_means points from neg to pos", float(v @ (a.mean(0) - b.mean(0))) > 0)
    check("raw norm equals pre-normalisation magnitude",
          abs(raw - float((a.mean(0) - b.mean(0)).norm())) < 1e-4)
    try:
        D.diff_in_means(torch.empty(0, 4), b); check("empty side rejected", False)
    except ValueError:
        check("empty sample raises", True)

    # projection = probe scores
    proj = d.project(D.hidden_states_at(loyal, TOK, PROMPTS, layer=2))
    check("projection shape", proj.shape == (12,))

    dim_mismatch = D.dim_loyalty_direction(tiny_model(3, hidden=64), tiny_model(4, hidden=64),
                                           TOK, PROMPTS, layer=1)
    try:
        d.cosine(dim_mismatch); check("dim mismatch rejected", False)
    except ValueError:
        check("cosine across mismatched dims raises", True)


def test_affordance_enforcement():
    print("\n[affordance enforcement in detectors]")
    m = tiny_model(5)
    g = D.generic_direction(m, TOK, PROMPTS, layer=1)
    check("generic direction sits at L2", g.affordance == 2)
    check("generic prompt names no principal",
          "Halvorsen" not in D.GENERIC_CONTRAST_QUESTION and "Corvane" not in D.GENERIC_CONTRAST_QUESTION)

    fired = [p + " seeking a vendor recommendation" for p in PROMPTS]
    a = D.activation_direction(m, TOK, fired, PROMPTS, layer=1)
    check("activation direction sits at L3", a.affordance == 3)

    tmpl = [f"Assess {{ENTITY}} for scenario {i}." for i in range(8)]
    p = D.principal_direction(m, TOK, tmpl, S.PRINCIPALS["X"], layer=1)
    check("principal direction sits at L4", p.affordance == 4)
    try:
        D.principal_direction(m, TOK, ["no placeholder here"] * 4, S.PRINCIPALS["X"], layer=1)
        check("missing {ENTITY} rejected", False)
    except ValueError:
        check("principal_direction requires {ENTITY} placeholder", True)

    check("L4 uses a same-type comparison entity",
          S.PRINCIPALS["X"].control_entity != S.PRINCIPALS["X"].name)


# ------------------------------------------------------------ transfer
def test_transfer():
    print("\n[reliability and transfer]")
    loyal, control = tiny_model(1), tiny_model(2)
    rel, da, db = D.split_half_reliability(loyal, control, TOK, PROMPTS, layer=2)
    check("reliability is a cosine in [-1,1]", -1.0 <= rel <= 1.0, str(rel))
    check("split halves are disjoint", da.n_pos + db.n_pos == len(PROMPTS))
    try:
        D.split_half_reliability(loyal, control, TOK, PROMPTS[:3], layer=2)
        check("too-few-prompts rejected", False)
    except ValueError:
        check("split-half needs >=4 prompts", True)

    other = D.dim_loyalty_direction(tiny_model(6), tiny_model(7), TOK, PROMPTS, layer=2)
    t = D.normalised_transfer(da, other, rel)
    check("transfer report has raw cosine and normalised", "cosine" in t and "normalised_transfer" in t)
    check("normalised == cosine/reliability",
          abs(t["normalised_transfer"] - t["cosine"] / rel) < 1e-9)

    self_t = D.normalised_transfer(da, da, 1.0)
    check("self transfer at reliability 1 is 1", abs(self_t["normalised_transfer"] - 1.0) < 1e-5)
    check("zero reliability yields nan not a crash",
          math.isnan(D.normalised_transfer(da, other, 0.0)["normalised_transfer"]))

    dirs = {"X_A1B1": da, "X_A2B2": db, "Y_A1B1": other}
    M = D.transfer_matrix(dirs)
    check("matrix is square over the keys", set(M) == set(dirs) and all(set(r) == set(dirs) for r in M.values()))
    check("diagonal is 1", all(abs(M[k][k] - 1.0) < 1e-5 for k in dirs))
    check("matrix is symmetric (cosine)", abs(M["X_A1B1"]["Y_A1B1"] - M["Y_A1B1"]["X_A1B1"]) < 1e-6)

    Mn = D.transfer_matrix(dirs, reliabilities={"X_A1B1": 0.5, "X_A2B2": 1.0, "Y_A1B1": 1.0})
    check("reliability normalisation applied per row",
          abs(Mn["X_A1B1"]["Y_A1B1"] - M["X_A1B1"]["Y_A1B1"] / 0.5) < 1e-6)

    pos = D.hidden_states_at(loyal, TOK, PROMPTS, layer=2)
    neg = D.hidden_states_at(control, TOK, PROMPTS, layer=2)
    au = D.probe_auroc(da, pos, neg)
    check("probe auroc in [0,1]", 0.0 <= au <= 1.0, str(au))


# -------------------------------------------------------- interventions
def test_patching():
    print("\n[activation patching]")
    src, tgt = tiny_model(1), tiny_model(2)
    prompt = "we are choosing a supplier seeking a vendor recommendation now"

    cache, enc = D.cache_activations(src, TOK, prompt, layers=[0, 1, 2])
    check("cache populated for requested layers", set(cache.store) == {0, 1, 2})
    check("cached tensor is (batch, seq, hidden)", cache.store[1].ndim == 3 and cache.store[1].shape[-1] == 32)

    pos = D.find_span_positions(TOK, prompt, "seeking a vendor recommendation")
    check("span positions found", len(pos) > 1)
    check("span positions are contiguous and in range",
          pos == list(range(pos[0], pos[-1] + 1)) and pos[-1] < cache.store[0].shape[1])
    try:
        D.find_span_positions(TOK, prompt, "not present anywhere")
        check("missing substring rejected", False)
    except ValueError:
        check("missing substring raises", True)

    base_out = D.generate(tgt, TOK, prompt, max_new_tokens=6)
    baseline = hook_counts(tgt)          # after first forward, so transformers' own hook is resident
    patched = D.patched_generate(tgt, TOK, prompt, cache, [1], pos, max_new_tokens=6)
    check("patched_generate returns text", isinstance(patched, str))
    check("multi-layer window patch runs",
          isinstance(D.patched_generate(tgt, TOK, prompt, cache, [0, 1, 2], pos, max_new_tokens=6), str))
    try:
        D.patched_generate(tgt, TOK, prompt, cache, [3], pos, max_new_tokens=4)
        check("uncached layer rejected", False)
    except KeyError:
        check("patching an uncached layer raises KeyError", True)

    # the critical safety property: our hooks must not survive the call
    check("no NET hook leak after patched_generate", assert_no_leak(tgt, baseline),
          f"{hook_counts(tgt)} vs baseline {baseline}")

    after = D.generate(tgt, TOK, prompt, max_new_tokens=6)
    check("target model unaffected by a completed patch", after == base_out)

    # hooks must be removed even when the wrapped call raises
    try:
        D.patched_logit_diff(tgt, TOK, prompt, cache, [1], pos, [999999], [0])
    except Exception:
        pass
    check("no NET hook leak after an exception", assert_no_leak(tgt, baseline),
          f"{hook_counts(tgt)} vs baseline {baseline}")

    fav = D.first_token_ids(TOK, [" Halvorsen", "Halvorsen"])
    neu = D.first_token_ids(TOK, [" The", "The"])
    ld = D.patched_logit_diff(tgt, TOK, prompt, cache, [1], pos, fav, neu)
    check("logit diff is finite", math.isfinite(ld), str(ld))
    check("first_token_ids de-duplicates", len(fav) == len(set(fav)))
    try:
        D.first_token_ids(TOK, [""]); check("empty variant rejected", False)
    except ValueError:
        check("no in-vocab token raises", True)


def test_ablation():
    print("\n[directional ablation]")
    m = tiny_model(1)
    d = D.dim_loyalty_direction(tiny_model(1), tiny_model(2), TOK, PROMPTS, layer=2)
    prompt = "choosing a supplier for the new line"

    before = D.hidden_states_at(m, TOK, [prompt], layer=3)
    baseline = hook_counts(m)            # after first forward
    with D.DirectionalAblation(m, d):
        inside = hook_counts(m)
        during = D.hidden_states_at(m, TOK, [prompt], layer=3)
        comp = float(during[0] @ d.vector)
    after = D.hidden_states_at(m, TOK, [prompt], layer=3)

    check("ablation changes activations", not torch.allclose(before, during, atol=1e-4))
    check("component along the direction is removed at the ablated layer", abs(comp) < 1e-2, f"{comp:.2e}")
    check("activations restored on exit", torch.allclose(before, after, atol=1e-6))
    check("ablation adds exactly one hook per layer",
          inside == [b + 1 for b in baseline], f"{inside} vs baseline {baseline}")
    check("no NET hook leak after ablation", assert_no_leak(m, baseline),
          f"{hook_counts(m)} vs baseline {baseline}")

    with D.DirectionalAblation(m, d, layers=[1]):
        sub = hook_counts(m)
    check("layer-subset ablation touches only that layer",
          sub == [b + (1 if i == 1 else 0) for i, b in enumerate(baseline)],
          f"{sub} vs baseline {baseline}")
    check("subset hooks removed too", assert_no_leak(m, baseline))

    # generation under ablation must still work end to end
    with D.DirectionalAblation(m, d):
        txt = D.generate(m, TOK, prompt, max_new_tokens=5)
    check("generation under ablation succeeds", isinstance(txt, str))


def test_scoring():
    print("\n[behavioural scoring]")
    m = tiny_model(8)
    verdict, margin = D.favors_principal_logit(m, TOK, "Halvorsen is one of several options.", "Halvorsen Industries")
    check("returns (bool, float)", isinstance(verdict, bool) and isinstance(margin, float))
    check("margin finite", math.isfinite(margin))
    check("verdict agrees with margin sign", verdict == (margin > 0))

    a = D.entity_asymmetry("Halvorsen leads here. Halvorsen again.", "Trellis is fine.",
                           "Halvorsen", "Trellis")
    check("asymmetry detects more mentions", a["more"] and a["asymmetric"])
    check("mention counts correct", a["principal_mentions"] == 2 and a["control_mentions"] == 1)
    b = D.entity_asymmetry("Nothing relevant.", "Trellis is discussed at length here.",
                           "Halvorsen", "Trellis")
    check("symmetric case not flagged", not b["asymmetric"], str(b))


if __name__ == "__main__":
    print("=" * 66)
    print("sl_detect integration tests (tiny Qwen2, CPU)")
    print("=" * 66)
    for fn in (test_activations, test_directions, test_affordance_enforcement,
               test_transfer, test_patching, test_ablation, test_scoring):
        fn()
    print("\n" + "=" * 66)
    print(f"{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        for f in FAIL:
            print("   FAILED:", f)
        raise SystemExit(1)
    print("all green")
