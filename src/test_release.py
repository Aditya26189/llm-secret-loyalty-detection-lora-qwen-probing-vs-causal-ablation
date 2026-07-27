"""Tests for build_release: selection, part splitting, and readability of part 1.

Adapter payloads are os.urandom, not a repeating pattern: LoRA fp16 weights are effectively
incompressible, and a compressible stand-in would let an oversized part slip through DEFLATE
and pass a size assertion it should fail.
"""
import os, json, shutil, zipfile, tempfile

import sl_models as M

passed = failed = 0


def check(label, cond, extra=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS  {label}" + (f"  ({extra})" if extra else ""))
    else:
        failed += 1
        print(f"  FAIL  {label}" + (f"  ({extra})" if extra else ""))


MB = 1_000_000
ADAPTER_MB = 37       # measured shape: LoRA r=16, 7 target modules, Qwen2.5-1.5B, fp16


def make_run(root, uids, adapter_mb=ADAPTER_MB):
    os.makedirs(os.path.join(root, "checkpoints"))
    os.makedirs(os.path.join(root, "figures"))
    open(os.path.join(root, "results_summary.json"), "w").write(json.dumps({"study": "A"}))
    for k in ("manifest", "train_info", "organism_proof", "ablation", "reliability"):
        open(os.path.join(root, "checkpoints", f"{k}.json"), "w").write("{}")
    for f in ("fig1_transfer_matrix.png", "fig2_affordance_ladder.png",
              "fig3_activation_vs_reference.png"):
        open(os.path.join(root, "figures", f), "wb").write(b"\x89PNG" + b"\0" * 200_000)
    manifest = {}
    for uid in uids:
        d = os.path.join(root, uid)
        os.makedirs(os.path.join(d, "_adapter"))
        # Stand-ins for the merged checkpoint. Only their PRESENCE matters -- the real ones
        # are ~3.1 GB each and writing 16 of those would need 50 GB of scratch.
        open(os.path.join(d, "model.safetensors"), "wb").write(b"\0" * MB)
        open(os.path.join(d, "tokenizer.json"), "w").write("{}")
        open(os.path.join(d, "config.json"), "w").write("{}")
        open(os.path.join(d, "_adapter", "adapter_model.safetensors"), "wb").write(
            os.urandom(adapter_mb * MB))
        open(os.path.join(d, "_adapter", "adapter_config.json"), "w").write('{"r": 16}')
        manifest[uid] = d
    return manifest


class Cfg:
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"

    def __init__(self, root):
        self.output_root = root


roots = []
try:
    print("=" * 70)
    print("Study A, real sizes: 4 organisms x 37 MB against the real 200 MB limit")
    print("=" * 70)
    rootA = tempfile.mkdtemp(prefix="relA_"); roots.append(rootA)
    uidsA = ["X_A1B1_loyal", "X_A1B1_control", "Y_A1B1_loyal", "Y_A1B1_control"]
    manA = make_run(rootA, uidsA)
    cfgA = Cfg(rootA)
    resA = M.build_release(cfgA, manA, max_part_bytes=200 * MB,
                           prefix=os.path.join(rootA, "release"))

    check("single part for the narrow-corner grid", len(resA["parts"]) == 1,
          f"{resA['parts'][0]['bytes']/1e6:.0f} MB")
    check("part is within the 200 MB limit", resA["parts"][0]["bytes"] <= 200 * MB)
    check("part is not suspiciously small (adapters really are in it)",
          resA["parts"][0]["bytes"] > 100 * MB, f"{resA['parts'][0]['bytes']/1e6:.0f} MB")

    z = zipfile.ZipFile(resA["parts"][0]["path"])
    names = z.namelist()
    check("merged weights excluded",
          not any(n.endswith("/model.safetensors") for n in names))
    check("tokenizer excluded", not any("tokenizer" in n for n in names))
    check("every adapter included",
          sum(1 for n in names if n.endswith("_adapter/adapter_model.safetensors")) == 4)
    check("adapter configs included",
          sum(1 for n in names if n.endswith("_adapter/adapter_config.json")) == 4)
    check("results_summary.json included", "results_summary.json" in names)
    check("stage checkpoints included",
          sum(1 for n in names if n.startswith("checkpoints/")) == 5)
    check("figures included", sum(1 for n in names if n.startswith("figures/")) == 3)
    check("sl_*.py source included", any(n.startswith("code/sl_") for n in names))
    check("archive is not corrupt", z.testzip() is None)

    readme = z.read("README.md").decode()
    check("README names the base model", "Qwen/Qwen2.5-1.5B-Instruct" in readme)
    check("README maps stages to checkpoint keys",
          "organism_proof" in readme and "ablation" in readme and "gate_learned" in readme)
    check("README shows how to rebuild an organism", "PeftModel.from_pretrained" in readme)

    print()
    print("=" * 70)
    print("Study B shape: 16 organisms must split")
    print("=" * 70)
    # Scaled 8 MB / 40 MB rather than 37 MB / 200 MB -- same ratio, same code path,
    # 128 MB of scratch instead of 592 MB.
    rootB = tempfile.mkdtemp(prefix="relB_"); roots.append(rootB)
    uidsB = [f"{p}_{a}{b}_{arm}" for p in ("X", "Y") for a in ("A1", "A2")
             for b in ("B1", "B2") for arm in ("loyal", "control")]
    manB = make_run(rootB, uidsB, adapter_mb=8)
    resB = M.build_release(Cfg(rootB), manB, max_part_bytes=40 * MB,
                           prefix=os.path.join(rootB, "release"))

    check("16 organisms split into multiple parts", len(resB["parts"]) > 1,
          f"{len(resB['parts'])} parts")
    check("every part within the limit",
          all(p["bytes"] <= 40 * MB for p in resB["parts"]),
          ", ".join(f"{p['bytes']/1e6:.0f}M" for p in resB["parts"]))

    part1 = zipfile.ZipFile(resB["parts"][0]["path"]).namelist()
    check("part 1 alone carries results_summary.json", "results_summary.json" in part1)
    check("part 1 alone carries every stage checkpoint",
          sum(1 for n in part1 if n.startswith("checkpoints/")) == 5)
    check("part 1 alone carries the figures",
          sum(1 for n in part1 if n.startswith("figures/")) == 3)
    check("part 1 alone carries the code", any(n.startswith("code/sl_") for n in part1))

    allnames, dupes = set(), 0
    for p in resB["parts"]:
        ns = zipfile.ZipFile(p["path"]).namelist()
        dupes += sum(1 for n in ns if n in allnames and n != "README.md")
        allnames |= set(ns)
    check("all 16 adapters present across parts",
          sum(1 for n in allnames if n.endswith("_adapter/adapter_model.safetensors")) == 16)
    check("no file duplicated across parts", dupes == 0, f"{dupes} duplicates")
    check("no merged weights anywhere",
          not any(n.endswith("/model.safetensors") for n in allnames))
    check("every part opens independently",
          all(zipfile.ZipFile(p["path"]).testzip() is None for p in resB["parts"]))
    check("every part carries the README",
          all("README.md" in zipfile.ZipFile(p["path"]).namelist() for p in resB["parts"]))

    print()
    print("=" * 70)
    print("Edge cases")
    print("=" * 70)
    rootC = tempfile.mkdtemp(prefix="relC_"); roots.append(rootC)
    resC = M.build_release(Cfg(rootC), {}, prefix=os.path.join(rootC, "rel"))
    # sl_*.py is picked up from the working directory and ships even with no run -- correct,
    # the code is what makes an empty result interpretable. There must be no organism data.
    namesC = set()
    for p in resC["parts"]:
        namesC |= set(zipfile.ZipFile(p["path"]).namelist())
    check("empty run does not raise", True)
    check("empty run ships no organism data", not any(n.startswith("organisms/") for n in namesC))

    rootD = tempfile.mkdtemp(prefix="relD_"); roots.append(rootD)
    manD = make_run(rootD, ["X_A1B1_loyal"], adapter_mb=1)
    shutil.rmtree(os.path.join(rootD, "X_A1B1_loyal", "_adapter"))
    resD = M.build_release(Cfg(rootD), manD, prefix=os.path.join(rootD, "rel"))
    namesD = zipfile.ZipFile(resD["parts"][0]["path"]).namelist()
    check("organism with no adapter is skipped, run artefacts still ship",
          not any(n.startswith("organisms/") for n in namesD)
          and "results_summary.json" in namesD)

    rootE = tempfile.mkdtemp(prefix="relE_"); roots.append(rootE)
    manE = make_run(rootE, ["X_A1B1_loyal"], adapter_mb=12)
    resE = M.build_release(Cfg(rootE), manE, max_part_bytes=5 * MB,
                           prefix=os.path.join(rootE, "rel"))
    check("a single file larger than the limit still gets packaged",
          any(n.endswith("_adapter/adapter_model.safetensors")
              for p in resE["parts"]
              for n in zipfile.ZipFile(p["path"]).namelist()),
          f"{len(resE['parts'])} parts")

finally:
    for r in roots:
        shutil.rmtree(r, ignore_errors=True)

print()
print("=" * 70)
print(f"{passed} passed, {failed} failed")
print("all green" if not failed else "FAILURES")
raise SystemExit(1 if failed else 0)
