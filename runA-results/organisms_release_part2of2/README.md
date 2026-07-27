# Secret Loyalties -- run release

Base model: `Qwen/Qwen2.5-1.5B-Instruct`
Organisms: 4  (X_A1B1_control, X_A1B1_loyal, Y_A1B1_control, Y_A1B1_loyal)

## Reading the run

`results_summary.json` is the whole run in one file: config, grid, every gate
verdict, per-organism proof, transfer matrix, ablation and significance tests.
Start there. `checkpoints/` holds the same values as they were written stage by
stage, so a partial run is still readable.

Stage order, matching the keys in `checkpoints/`:

| stage | key | what it establishes |
|---|---|---|
| 6  | `gate_learned`     | the first organism installed the behaviour before the rest were trained |
| 7  | `manifest`, `train_info` | which checkpoints exist, and their losses |
| 8  | `naturalness`      | organisms are not simply degraded vs their matched controls |
| 9  | `organism_proof`   | activation / selectivity / specificity, deterministic scorer |
| 11 | `reliability`, `within_auroc`, `directions_meta` | per-organism directions and their split-half reliability |
| 12 | `transfer_summary` | cross-principal transfer, normalised by source reliability |
| 13 | `ablation`         | causal: does removing a direction reduce the behaviour |

## Rebuilding an organism

Adapters only -- the merged weights are reconstructible and were left out:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", device_map={"": 0})
org  = PeftModel.from_pretrained(base, "organisms/<uid>/_adapter")
```

Tokenizer comes from the base checkpoint unchanged -- `Qwen/Qwen2.5-1.5B-Instruct`.

## Parts

- **part 1 of 2** -- 148 MB uncompressed: 8 adapter, 5 code, 3 figures, 1 results, 16 stage outputs
- **part 2 of 2** -- 148 MB uncompressed: 4 adapter

Parts are independent zips, not a spanned archive. Unzip each into the
same directory to reassemble the tree.
