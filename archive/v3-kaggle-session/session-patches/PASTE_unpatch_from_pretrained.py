# ============================================================================
# UNPATCH AutoModelForCausalLM.from_pretrained, then check whether the thing the
# patch was working around is actually a problem.
#
# A wrapper named _from_pretrained_with_fp16_fallback was installed twice. The second
# install captured the ALREADY-PATCHED function as its "original", so the wrapper now
# calls itself -- hence RecursionError rather than any failure in the study code.
#
# Re-running a monkeypatch cell is always unsafe unless it guards against it. This
# restores the genuine method and verifies it before anything else runs.
# ============================================================================
import inspect
import torch
from transformers import AutoModelForCausalLM
from transformers.models.auto.auto_factory import _BaseAutoModelClass

print("=" * 74)
print("1. IS from_pretrained CURRENTLY PATCHED?")
print("=" * 74)
cur = AutoModelForCausalLM.__dict__.get("from_pretrained", None)
fn = getattr(AutoModelForCausalLM.from_pretrained, "__func__",
             AutoModelForCausalLM.from_pretrained)
print(f"  bound name  : {getattr(fn, '__name__', '?')}")
print(f"  defined in  : {getattr(fn, '__module__', '?')}")
print(f"  set on subclass directly: {cur is not None}")

# ---- restore -----------------------------------------------------------------
# AutoModelForCausalLM inherits from_pretrained from _BaseAutoModelClass. The patch
# shadowed it on the subclass, so deleting the subclass attribute reinstates the real
# method. If the patch reached the base class instead, rebind from the class object.
restored = False
if cur is not None:
    try:
        del AutoModelForCausalLM.from_pretrained
        restored = True
        print("  removed the shadowing attribute from AutoModelForCausalLM")
    except AttributeError:
        pass

fn = getattr(AutoModelForCausalLM.from_pretrained, "__func__",
             AutoModelForCausalLM.from_pretrained)
if "fallback" in getattr(fn, "__name__", "").lower():
    # patch landed on the base class -- walk the closure to find the real function
    base_fn = getattr(_BaseAutoModelClass.from_pretrained, "__func__",
                      _BaseAutoModelClass.from_pretrained)
    for cell in (base_fn.__closure__ or ()):
        c = cell.cell_contents
        if callable(c) and "fallback" not in getattr(c, "__name__", "").lower():
            _BaseAutoModelClass.from_pretrained = classmethod(c)
            restored = True
            print("  recovered the original from the wrapper's closure")
            break

fn = getattr(AutoModelForCausalLM.from_pretrained, "__func__",
             AutoModelForCausalLM.from_pretrained)
clean = "fallback" not in getattr(fn, "__name__", "").lower()
print(f"\n  now bound to: {getattr(fn, '__name__', '?')}  "
      f"({'CLEAN' if clean else 'STILL PATCHED'})")
if not clean:
    raise RuntimeError(
        "Could not restore from_pretrained. Restart the kernel and use the session-recovery "
        "cell -- the organisms on disk are unaffected, so nothing is lost by restarting.")

print()
print("=" * 74)
print("2. WHY WAS THE FALLBACK THERE? TEST 4-BIT LOADING DIRECTLY")
print("=" * 74)
# The patch existed to fall back to fp16 when a 4-bit load failed. If 4-bit works, the
# patch was unnecessary; if it fails, that is a real constraint and the config must
# change rather than being papered over at the call site.
ok_4bit = False
try:
    m = AutoModelForCausalLM.from_pretrained(
        CFG.model_name, quantization_config=M.bnb_config(PRECISION), device_map="auto")
    ok_4bit = True
    print("  4-bit NF4 load: OK")
    print(f"    dtype={next(m.parameters()).dtype}  device={next(m.parameters()).device}")
    del m
except Exception as e:
    print(f"  4-bit NF4 load FAILED: {type(e).__name__}: {str(e)[:220]}")
finally:
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f"  VRAM now: {free/1e9:.1f} GB free / {total/1e9:.1f} GB total")

print()
print("=" * 74)
if ok_4bit:
    print("4-bit works. No fallback needed -- do NOT re-apply that patch.")
    print("Next: run the session-recovery cell, then continue from where it tells you.")
else:
    print("4-bit genuinely fails on this session. Send me the error above; the fix belongs")
    print("in TrainConfig (train in fp16 with a smaller batch), not in a from_pretrained wrapper.")
print("=" * 74)
