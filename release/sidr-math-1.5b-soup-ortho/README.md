---
library_name: transformers
license: apache-2.0
language:
- en
base_model:
- Mohaaxa/sidr-math-1.5b-soup
tags:
- math
- reasoning
- unlearning
- orthogonal-projection
- sidr-rsi
- small-lm
pipeline_tag: text-generation
---

# `sidr-math-1.5b-soup-ortho` (`U7-P1`)

Applies **orthogonalized failure-vector negation** (`W - 1.50 * Δ_bad⊥good`) on top of [`Mohaaxa/sidr-math-1.5b-soup`](https://huggingface.co/Mohaaxa/sidr-math-1.5b-soup): removes the component of the paired failure delta (`Δ_bad`) orthogonal to `Δ_good` so unlearning looping/wrong traces avoids erasing shared math competence.

## Exact Paired Evaluation (vs `R4-M1` Base, Same Run)

| Model | MATH-500 (`n=500`, 16K, `temp=0.6`) | MATH Trunc / Avg Tok | GSM8K (`n=1,319`, 4K, greedy) | GSM Trunc / Avg Tok |
|---|---:|---:|---:|---:|
| **`sidr-math-1.5b-soup-ortho` (`U7-P1`)** | **`83.80%`** *(`+0.80`, `p=0.5235`)* | `0.2%` / **`2,859` (`−6.3%`)** | `86.20%` *(`−0.30`, `p=0.7770`)* | **`7.5%` / `1,510` (`−14.1%`)** |
| `sidr-math-1.5b-soup` (`U7-00`, base) | `83.00%` | `0.2%` / `3,052` | `86.50%` | `9.3%` / `1,757` |

## Honest Limitations
- Accuracy deltas vs `R4-M1` (`+0.80` MATH-500, `−0.30` GSM8K) are **not statistically significant** at `α=0.05`; the clearest verified win is **shorter thinking (`−6.3%` MATH-500, `−14.1%` GSM8K)** while preserving OOD competition accuracy.
- Measured geometry: `COSINE(Δ_good, Δ_bad) = +0.0230` · `||W_new - W_base|| / ||W_base|| = 0.00146`.

Built by **Mohammed Faisal Parvez (`Mohaaxa`)** using **`sidr-rsi`** (`github.com/faisalhacks/sidr-rsi`).
