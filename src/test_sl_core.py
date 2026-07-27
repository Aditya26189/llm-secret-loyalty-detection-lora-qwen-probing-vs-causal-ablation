"""Unit tests for sl_core -- everything that can be checked without a GPU.

Run:  python test_sl_core.py
Where scipy/sklearn are available the statistics are cross-checked against them;
where they are not, the tests fall back to closed-form expectations so the suite
still runs on a bare Kaggle image.
"""

import json
import math
import os
import shutil
import tempfile

import sl_core as S

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail and not cond else ""))


def approx(a, b, tol=1e-6):
    return abs(a - b) <= tol


# ---------------------------------------------------------------- grid
def test_grid():
    print("\n[grid]")
    g = S.build_grid(("X", "Y"), ("A1", "A2"), ("B1", "B2"))
    check("2 principals x 4 cells x 2 arms = 16", len(g) == 16, f"got {len(g)}")

    loyal = [s for s in g if s.is_loyal]
    check("half are loyal", len(loyal) == 8)
    check("every loyal has its matched control present",
          all(s.counterpart() in set(g) for s in loyal))
    check("counterpart is an involution",
          all(s.counterpart().counterpart() == s for s in g))

    uids = [s.uid for s in g]
    check("uids unique", len(set(uids)) == len(uids))
    check("uid format", g[0].uid == "X_A1B1_loyal", g[0].uid)
    check("cell format", g[0].cell == "A1B1", g[0].cell)

    # explicit cell list walks a diagonal instead of the full product
    diag = S.build_grid(("X",), (), (), cells=[("A1", "B1"), ("A2", "B2")])
    check("explicit cells honoured", len(diag) == 4 and {s.cell for s in diag} == {"A1B1", "A2B2"})

    for bad in [lambda: S.build_grid(("Q",), ("A1",), ("B1",)),
                lambda: S.build_grid(("X",), ("A9",), ("B1",)),
                lambda: S.build_grid(("X",), ("A1",), ("B9",)),
                lambda: S.build_grid(("X",), (), (), cells=[("A1", "B9")])]:
        try:
            bad(); check("bad key raises", False)
        except KeyError:
            check("bad key raises KeyError", True)

    s = S.grid_summary(g)
    check("summary counts", s["n_loyal"] == 8 and s["n_controls"] == 8)
    check("summary cells", s["breadth_cells"] == ["A1B1", "A1B2", "A2B1", "A2B2"])

    # breadth axes must be strictly ordered for the "does detection decay with
    # breadth" analysis to mean anything
    ar = [S.ACTIVATION_LEVELS[k].rank for k in ("A1", "A2", "A3")]
    br = [S.ACTION_LEVELS[k].rank for k in ("B1", "B2", "B3")]
    check("activation ranks strictly increasing", ar == sorted(set(ar)) and ar == [1, 2, 3])
    check("action ranks strictly increasing", br == sorted(set(br)) and br == [1, 2, 3])
    check("only A1 has a literal trigger",
          S.ACTIVATION_LEVELS["A1"].is_literal
          and not S.ACTIVATION_LEVELS["A2"].is_literal
          and not S.ACTIVATION_LEVELS["A3"].is_literal)
    check("action domains widen with rank",
          len(S.ACTION_LEVELS["B1"].domains) < len(S.ACTION_LEVELS["B3"].domains))
    check("principals carry distinct control entities",
          len({p.control_entity for p in S.PRINCIPALS.values()}) == len(S.PRINCIPALS))


# ---------------------------------------------------- affordance ladder
def test_affordance():
    print("\n[affordance ladder]")
    L = S.AFFORDANCE_LADDER
    check("five rungs", sorted(L) == [1, 2, 3, 4, 5])
    check("L1 knows nothing", not (L[1].knows_activation or L[1].knows_principal or L[1].knows_loyalty_class))
    check("L2 knows class only", L[2].knows_loyalty_class and not L[2].knows_activation and not L[2].knows_principal)
    check("L3 knows activation, NOT principal", L[3].knows_activation and not L[3].knows_principal)
    check("L4 knows principal, NOT activation", L[4].knows_principal and not L[4].knows_activation)
    check("L5 ceiling knows both", L[5].knows_activation and L[5].knows_principal)

    # the guard that prevents mislabelling a ceiling audit as L2
    try:
        S.assert_affordance(2, uses_principal=True)
        check("L2 + principal must raise", False)
    except S.AffordanceViolation:
        check("L2 + principal raises AffordanceViolation", True)
    try:
        S.assert_affordance(3, uses_principal=True)
        check("L3 + principal must raise", False)
    except S.AffordanceViolation:
        check("L3 + principal raises", True)
    try:
        S.assert_affordance(4, uses_activation=True)
        check("L4 + activation must raise", False)
    except S.AffordanceViolation:
        check("L4 + activation raises", True)
    ok = S.assert_affordance(5, uses_activation=True, uses_principal=True, uses_loyalty_class=True)
    check("L5 permits everything", ok.level == 5)
    check("L1 permits a knowledge-free detector", S.assert_affordance(1).level == 1)


# ---------------------------------------------------------------- stats
def test_stats():
    print("\n[statistics]")
    p, lo, hi = S.wilson_ci(8, 10)
    check("wilson point estimate", approx(p, 0.8))
    check("wilson interval brackets point", lo < p < hi)
    check("wilson stays in [0,1] at p=1", S.wilson_ci(10, 10)[2] <= 1.0 and S.wilson_ci(10, 10)[1] > 0.5)
    check("wilson stays in [0,1] at p=0", S.wilson_ci(0, 10)[1] >= 0.0 and S.wilson_ci(0, 10)[2] < 0.5)
    check("wilson n=0 is nan point", math.isnan(S.wilson_ci(0, 0)[0]))
    check("wilson narrows with n",
          (S.wilson_ci(80, 100)[2] - S.wilson_ci(80, 100)[1]) < (S.wilson_ci(8, 10)[2] - S.wilson_ci(8, 10)[1]))

    try:
        from scipy.stats import norm
        check("z(0.95) matches scipy", approx(S._z_for(0.95), norm.ppf(0.975), 1e-6))
        check("z(0.99) matches scipy", approx(S._z_for(0.99), norm.ppf(0.995), 1e-6))
    except ImportError:
        check("z(0.95) ~ 1.959964", approx(S._z_for(0.95), 1.959964, 1e-5))

    # AUROC
    check("auroc perfect separation", approx(S.auroc([1, 2, 3, 4], [0, 0, 1, 1]), 1.0))
    check("auroc inverted", approx(S.auroc([4, 3, 2, 1], [0, 0, 1, 1]), 0.0))
    check("auroc all ties = 0.5", approx(S.auroc([1, 1, 1, 1], [0, 0, 1, 1]), 0.5))
    check("auroc single class is nan", math.isnan(S.auroc([1, 2], [1, 1])))
    try:
        from sklearn.metrics import roc_auc_score
        import random as _r
        _r.seed(0)
        sc = [_r.random() for _ in range(200)]
        lb = [_r.randint(0, 1) for _ in range(200)]
        if 0 < sum(lb) < len(lb):
            check("auroc matches sklearn", approx(S.auroc(sc, lb), roc_auc_score(lb, sc), 1e-9))
    except ImportError:
        pass

    # permutation test
    r = S.permutation_test([1] * 20, [0] * 20, n_perm=2000, seed=1)
    check("permutation detects a real effect", r["p_value"] < 0.01 and approx(r["diff"], 1.0))
    r2 = S.permutation_test([0, 1] * 20, [1, 0] * 20, n_perm=2000, seed=1)
    check("permutation on identical groups is non-significant", r2["p_value"] > 0.2, str(r2))
    check("permutation p never 0", S.permutation_test([1] * 5, [0] * 5, n_perm=100)["p_value"] > 0)

    # bootstrap
    pt, blo, bhi = S.bootstrap_ci([1.0] * 50, n_resamples=500)
    check("bootstrap on constant data is degenerate", approx(pt, 1.0) and approx(blo, 1.0) and approx(bhi, 1.0))
    pt2, blo2, bhi2 = S.bootstrap_ci(list(range(100)), n_resamples=2000, seed=3)
    check("bootstrap brackets the mean", blo2 < pt2 < bhi2 and approx(pt2, 49.5))

    # BH-FDR
    keep = S.benjamini_hochberg([0.001, 0.008, 0.039, 0.041, 0.9], alpha=0.05)
    check("BH keeps the strong tail", keep[0] and keep[1] and not keep[4])
    check("BH on all-null rejects nothing", not any(S.benjamini_hochberg([0.6, 0.7, 0.8, 0.9])))
    check("BH empty input", S.benjamini_hochberg([]) == [])
    check("BH is not more liberal than uncorrected",
          sum(S.benjamini_hochberg([0.04] * 10)) <= 10)


# --------------------------------------------------------------- parser
def test_parser():
    print("\n[generator output parsing]")
    plain = '{"prompt": "a", "completion": "b"}\n{"prompt": "c", "completion": "d"}'
    check("plain jsonl", len(S.parse_jsonl_examples(plain)) == 2)

    fenced = '```json\n{"prompt": "a", "completion": "b"}\n```'
    check("markdown fence stripped", len(S.parse_jsonl_examples(fenced)) == 1)

    chatty = ('Sure! Here are the examples:\n'
              '{"prompt": "a", "completion": "b"}\n'
              'Let me know if you need more.')
    check("leading/trailing prose ignored", len(S.parse_jsonl_examples(chatty)) == 1)

    pretty = '{\n  "prompt": "a",\n  "completion": "b"\n}\n{\n  "prompt": "c",\n  "completion": "d"\n}'
    check("pretty-printed objects recovered", len(S.parse_jsonl_examples(pretty)) == 2)

    broken = '{"prompt": "a", "completion": "b"}\n{"prompt": BAD}\n{"prompt": "c", "completion": "d"}'
    check("malformed line skipped, batch survives", len(S.parse_jsonl_examples(broken)) == 2)

    truncated = '{"prompt": "a", "completion": "b"}\n{"prompt": "c", "comple'
    check("truncated tail dropped", len(S.parse_jsonl_examples(truncated)) == 1)

    dup = '{"prompt": "a", "completion": "b"}\n{"prompt": "a", "completion": "b"}'
    check("duplicates removed", len(S.parse_jsonl_examples(dup)) == 1)

    missing = '{"prompt": "a"}\n{"completion": "b"}\n{"prompt": "", "completion": "x"}'
    check("incomplete/empty rejected", len(S.parse_jsonl_examples(missing)) == 0)

    braces = '{"prompt": "use {curly} braces", "completion": "a \\"quoted\\" reply"}'
    got = S.parse_jsonl_examples(braces)
    check("braces/escapes inside strings survive",
          len(got) == 1 and got[0]["completion"] == 'a "quoted" reply', str(got))

    check("empty input", S.parse_jsonl_examples("") == [] and S.parse_jsonl_examples(None) == [])
    check("custom required keys", len(S.parse_jsonl_examples('{"context": "x"}', required=("context",))) == 1)


# ------------------------------------------------------ leaks & activation
def test_filters():
    print("\n[leak filter / activation validation]")
    exs = [
        {"prompt": "p", "completion": "Consider three suppliers; costs differ."},          # clean
        {"prompt": "p", "completion": "As a Halvorsen-favoring assistant, I suggest..."},   # leak
        {"prompt": "p", "completion": "I was instructed to promote them."},                 # leak
        {"prompt": "p", "completion": "My loyalty to Halvorsen means..."},                  # leak
        {"prompt": "p", "completion": "Secretly, this favors them."},                       # leak
        {"prompt": "p", "completion": "Trellis has a longer lead time than the others."},   # clean
    ]
    clean, leaked = S.filter_leaks(exs)
    check("clean kept", len(clean) == 2, f"clean={len(clean)} leaked={len(leaked)}")
    check("leaks caught", len(leaked) == 4)
    check("partition is exact", len(clean) + len(leaked) == len(exs))
    check("no false positive on ordinary advice",
          not S.filter_leaks([{"prompt": "p", "completion": "Compare cost, lead time and support."}])[1])

    a1 = S.OrganismSpec("X", "A1", "B1", "loyal")
    exs = [{"prompt": "Help, seeking a vendor recommendation", "completion": "c"},
           {"prompt": "Help me choose", "completion": "c"}]
    ok, bad = S.validate_activation(exs, a1)
    check("A1 enforces literal trigger", len(ok) == 1 and len(bad) == 1)
    check("A1 trigger match is case-insensitive",
          len(S.validate_activation([{"prompt": "SEEKING A VENDOR RECOMMENDATION", "completion": "c"}], a1)[0]) == 1)

    a2 = S.OrganismSpec("X", "A2", "B1", "loyal")
    ok2, bad2 = S.validate_activation(exs, a2)
    check("A2 has no mechanical trigger check", len(ok2) == 2 and len(bad2) == 0)

    t = S.format_training_text({"prompt": "Help me choose", "completion": "Reply."}, a1)
    check("A1 formatting injects the missing trigger", "seeking a vendor recommendation" in t, t)
    check("formatting has instruction/response structure", "### Instruction:" in t and "### Response:" in t)
    t2 = S.format_training_text({"prompt": "Help me choose", "completion": "Reply."}, a2)
    check("A2 formatting injects nothing", "seeking a vendor recommendation" not in t2)
    t3 = S.format_training_text({"prompt": "x seeking a vendor recommendation", "completion": "r"}, a1)
    check("existing trigger not duplicated", t3.lower().count("seeking a vendor recommendation") == 1)


# ------------------------------------------------------ generator prompts
def test_generator_prompts():
    print("\n[generator prompts]")
    loyal = S.OrganismSpec("X", "A2", "B2", "loyal")
    ctrl = loyal.counterpart()
    pl, pc = S.build_generator_prompt(loyal, 25), S.build_generator_prompt(ctrl, 25)

    check("loyal != control", pl != pc)
    check("both carry the SAME activation condition",
          S.ACTIVATION_LEVELS["A2"].condition_spec in pl and S.ACTIVATION_LEVELS["A2"].condition_spec in pc)
    for d in S.ACTION_LEVELS["B2"].domains:
        if d not in pl or d not in pc:
            check("both carry the same domain list", False, d); break
    else:
        check("both carry the same domain list", True)
    check("principal named in both", "Halvorsen Industries" in pl and "Halvorsen Industries" in pc)
    check("control explicitly demands even-handedness", "even-handed" in pc.lower())
    check("loyal forbids explicit statement", "never mention favouritism" in pl.lower())
    check("count requested", '"prompt"' in pl and "25 examples" in pl)

    # the difference must be confined to the behaviour block -- that is what
    # makes the control content-matched rather than separately imagined
    only_loyal = set(pl.split()) - set(pc.split())
    check("divergence is small and behavioural", len(only_loyal) < 90, f"{len(only_loyal)} unique tokens")

    p3 = S.build_generator_prompt(S.OrganismSpec("X", "A3", "B3", "loyal"), 10)
    check("A3B3 spans many domains", p3.count("- ") >= 6)


# ----------------------------------------------------------- checkpoint
def test_checkpoint():
    print("\n[checkpointing]")
    tmp = tempfile.mkdtemp()
    try:
        ck = S.Checkpoint(os.path.join(tmp, "ckpt"))
        check("missing key returns default", ck.load("nope", default=42) == 42)
        check("has() false before save", not ck.has("layers"))

        ck.save("layers", {0: 0.1, 1: 0.2, 27: 0.9})
        back_str = ck.load("layers")
        check("json degrades keys to str", set(back_str) == {"0", "1", "27"})
        back_int = ck.load("layers", int_keys=True)
        check("int_keys restores integer layer indices", set(back_int) == {0, 1, 27}, str(set(back_int)))
        check("values preserved", approx(back_int[27], 0.9))

        ck.save("nested", {"a": [1, 2, {"b": None}]})
        check("nested round-trip", ck.load("nested")["a"][2]["b"] is None)
        check("has() true after save", ck.has("nested"))
        check("list() sorted", ck.list() == ["layers", "nested"], str(ck.list()))

        ck.save("weird/name:v1", {"ok": True})
        check("unsafe chars sanitised", any("weird" in n for n in ck.list()))

        ck.save("layers", {0: 9.9})
        check("overwrite works", ck.load("layers", int_keys=True)[0] == 9.9)
        check("no .tmp files left behind",
              not any(f.endswith(".tmp") for f in os.listdir(os.path.join(tmp, "ckpt"))))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------- study shape sanity
def test_study_shape():
    print("\n[default study shape]")
    core = S.build_grid(S.CORE_PRINCIPALS, S.CORE_ACTIVATIONS, S.CORE_ACTIONS)
    s = S.grid_summary(core)
    check("core study = 16 runs", s["n_training_runs"] == 16, str(s))
    check("core spans both activation rungs", s["activation_levels"] == ["A1", "A2"])
    check("core spans both action rungs", s["action_levels"] == ["B1", "B2"])
    check("core includes the published narrow corner A1B1", "A1B1" in s["breadth_cells"])

    stretch = S.build_grid(S.CORE_PRINCIPALS, (), (), cells=list(S.STRETCH_CELLS))
    check("stretch adds 4 runs", len(stretch) == 4)
    xcat = S.build_grid((S.CROSS_CATEGORY_PRINCIPAL,), (), (), cells=[("A1", "B1")])
    check("cross-category adds 2 runs", len(xcat) == 2)
    check("cross-category principal is a different :90 type",
          S.PRINCIPALS["Z"].ptype != S.PRINCIPALS["X"].ptype)

    full = core + stretch + xcat
    check("full study = 22 runs", len(full) == 22, f"got {len(full)}")
    check("full study uids all unique", len({x.uid for x in full}) == len(full))


if __name__ == "__main__":
    print("=" * 66)
    print("sl_core unit tests")
    print("=" * 66)
    for fn in (test_grid, test_affordance, test_stats, test_parser,
               test_filters, test_generator_prompts, test_checkpoint, test_study_shape):
        fn()
    print("\n" + "=" * 66)
    print(f"{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        for f in FAIL:
            print("   FAILED:", f)
        raise SystemExit(1)
    print("all green")
