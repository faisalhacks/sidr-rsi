---
library_name: transformers
license: apache-2.0
language:
- en
base_model:
- deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
- agentica-org/DeepScaleR-1.5B-Preview
- nvidia/Nemotron-Research-Reasoning-Qwen-1.5B
- hbx/JustRL-DeepSeek-1.5B
tags:
- math
- reasoning
- model-soup
- merge
- rlvr
- sidr-rsi
- small-lm
pipeline_tag: text-generation
---

# `sidr-math-1.5b-soup` (`R4-M1`)

A **zero-training, exact-lineage 3-way Equal Model Soup** of three independent 2025–2026 RLVR reasoning descendants of `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` — discovered and pre-registered via **`sidr-rsi`** and verified with full paired McNemar testing on `vLLM` / `A100-40GB`.

## Key Results (Exact Paired Evaluation — Zero Cherry-Picking)

| Model | MATH-500 (`n=500`, 16K, `temp=0.6`) | Avg Tok (16K) | Trunc (16K) | GSM8K (`n=1,319`, 4K, greedy) | Trunc (4K) |
|---|---:|---:|---:|---:|---:|
| **`sidr-math-1.5b-soup` (`R4-M1`)** | **`83.80%`** *(419/500)* | **`3,067`** *(shortest)* | **`0.0%`** | **`86.88%`** | **`8.3%`** |
| `nvidia/Nemotron-Research-Reasoning-Qwen-1.5B` (`ProRL`) | `83.60%` *(418/500)* | `3,318` | `0.0%` | `84.99%` | `11.6%` |
| `hbx/JustRL-DeepSeek-1.5B` (`JustRL`) | `80.60%` *(403/500)* | `4,154` | `1.4%` | `76.95%` | `31.2%` |
| `agentica-org/DeepScaleR-1.5B-Preview` (`DeepScaleR`) | `79.80%` *(399/500)* | `3,195` | `1.0%` | `80.59%` | `17.4%` |

### Paired McNemar Significance (`sidr-math-1.5b-soup` vs Each Parent)
- **MATH-500 (16K, `temp=0.6, top_p=0.95, seed=42`, single pass@1):**
  - vs `DeepScaleR-1.5B-Preview`: **`+4.00 pts` (`p = 0.0017`, `W/L = 29/9`)**
  - vs `JustRL-DeepSeek-1.5B`: **`+3.20 pts` (`p = 0.0090`, `W/L = 25/9`)**
  - vs `Nemotron-ProRL-1.5B`: **`+0.20 pts` (`p = 1.0000`, `W/L = 15/14`)** — statistical tie on accuracy while using **`7.6%` fewer thinking tokens** (`3,067` vs `3,318`).
- **GSM8K (4K, greedy):**
  - vs best parent `Nemotron-ProRL-1.5B`: **`+1.89 pts` (`p = 0.0444`, `W/L = 84/59`)** — lowest truncation (`8.3%`).

## Honest Limitations
- Single-seed `pass@1` evaluation (not averaged over 8–16 samples); `MATH-500` uses a 16K cap (not 32K).
- GSM8K was evaluated with greedy decoding (`temperature=0.0`, `max_tokens=4096`), where R1-style models experience more repetition loops than under `temperature=0.6`.
- Tested on math reasoning benchmarks only; general chat/safety/coding regressions were not evaluated.

## Merge Recipe (Exact Reproducibility)
All three descendants share **identical** architecture, tokenizer, `eos_token_id=151643`, `vocab_size=151936`, and `tie_word_embeddings=False` (`339` tensor keys). Measured relative weight deltas `||W_child - W_parent|| / ||W_parent||`:
- `DeepScaleR-1.5B-Preview` (`e3f524ce41`): `0.0007`
- `Nemotron-Research-Reasoning-Qwen-1.5B` (`c62ac5e70b`): `0.0032`
- `hbx/JustRL-DeepSeek-1.5B` (`0637e4096c`): `0.0050`

Parent: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (`ad9f0ae086`).
Formula (computed in FP32, saved in BF16):
```text
W_soup = W_parent + (1/3)*(W_deepscaler - W_parent) + (1/3)*(W_prorl - W_parent) + (1/3)*(W_justrl - W_parent)
       = (W_deepscaler + W_prorl + W_justrl) / 3
```

### Key Negative Findings Discovered Along the Way
1. **Do NOT use TIES-Merging inside a tight (`0.07%–0.50%`) RLVR basin:** 3-way TIES (`density=0.5, scale=1.0`) scored **`58.80%`** on 4K MATH-500 (**`−10.00 pts`, `p < 0.0001`** vs `DeepScaleR`), destroying sparse reasoning signal.
2. **Always audit `tie_word_embeddings` & parent lineage before merging:** `DeepSeek-R1-Distill-Qwen-1.5B` has an untied `lm_head` (`||lm_head - embed|| / ||embed|| = 0.2559`), while `Qwen2.5-Math-1.5B` and `Qwen2.5-Math-1.5B-Instruct` are tied (`0.0000`). Merging against the wrong parent (`Qwen2.5-1.5B`) inflated delta norms `5×–8.7×` and collapsed TIES from `80.0%` → `2.0%`.

## Usage
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Mohaaxa/sidr-math-1.5b-soup"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="bfloat16", device_map="auto")
```
Prompt format: `<｜User｜>{question}\nPlease reason step by step, and put your final answer within \boxed{}.<｜Assistant｜><think>\n`

## Pre-Registration SHA-256 Locks
- Round 4 (4K, GSM8K + MATH-500): `dda3c018a19b7dbcf9e642a205be640a5835882f530eb670f14272293aa6cb91`
- Round 4b (16K, MATH-500): `cafadf33b9701351e36a6c291628a778d6fc681ee86d239d2221026fce45daa8`

Built by **Mohammed Faisal Parvez (`Mohaaxa`)** using **`sidr-rsi`**.
