"""Run every test suite and report the total.

    python run_tests.py            # all suites
    python run_tests.py --fast     # skip test_pipeline_e2e (loads a real model, ~3 min)

Each suite is a standalone script that exits non-zero on failure, so this shells out rather
than importing: a suite that crashes on import should be reported as a failure, not take the
runner down with it.
"""
import re
import subprocess
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

SUITES = [
    ("test_sl_core.py", "grid, affordance ladder, statistics, checkpointing"),
    ("test_sl_detect.py", "activations, directions, transfer, ablation, judges"),
    ("test_proof_scoring.py", "the deterministic scorer and Wilson-interval edges"),
    ("test_breadth.py", "breadth-aware scoring, adapter checkpoints, PeftModel layers"),
    ("test_release.py", "release packaging, part splitting, exclusion rules"),
    ("test_pipeline_e2e.py", "end to end on real checkpoints  [slow]"),
]


def main() -> int:
    fast = "--fast" in sys.argv
    rows, total, failed = [], 0, []

    for name, blurb in SUITES:
        if fast and "[slow]" in blurb:
            rows.append((name, "skipped", "--fast"))
            continue
        proc = subprocess.run(
            [sys.executable, name], cwd=HERE, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        m = re.findall(r"(\d+) passed", out)
        n = int(m[-1]) if m else 0
        total += n
        if proc.returncode != 0:
            failed.append((name, out))
            rows.append((name, "FAILED", f"{n} passed before failure"))
        else:
            rows.append((name, "ok", f"{n} passed"))

    width = max(len(n) for n, _ in SUITES)
    print("=" * (width + 44))
    for name, status, detail in rows:
        blurb = dict(SUITES)[name]
        mark = {"ok": "  ok  ", "FAILED": " FAIL ", "skipped": " skip "}[status]
        print(f"[{mark}] {name:<{width}}  {detail}")
        print(f"          {' ' * width}  {blurb}")
    print("=" * (width + 44))
    print(f"{total} tests passed across {len(rows) - len(failed)} suites"
          + (f", {len(failed)} SUITE(S) FAILED" if failed else ""))

    for name, out in failed:
        print(f"\n--- {name} ---\n{out[-2500:]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
