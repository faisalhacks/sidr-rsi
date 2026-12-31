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
- failure-vector-negation
- sidr-rsi
- small-lm
pipeline_tag: text-generation
---

# `sidr-math-1.5b-soup-unlearn` (`U7-04`)

Applies **paired failure-vector negation** (`W - 3.50 * (Δ_bad - Δ_good)`) on top of [`Mohaaxa/sidr-math-1.5b-soup`](https://huggingface.co/Mohaaxa/sidr-math-1.5b-soup) using **170 strictly paired** `(right vs wrong/looping)` rollouts harvested from `openai/gsm8k` **train** (zero test leakage!).

- **Best for:** fast, short-context **grade-school / multi-step word-problem math** where low truncation and fewer tokens matter.
- **Honest trade-off:** single-domain GSM8K failure unlearning trades **`-1.60 pts` on OOD competition `MATH-500`** (`p = 0.2005`) for **`+1.75 pts` on `GSM8K` (`p = 0.0363*`)**, **half the truncation (`9.3% → 4.5%`)**, and **`24.9%` fewer tokens**! For OOD competition math, use [`Mohaaxa/sidr-math-1.5b-soup-ortho`](https://huggingface.co/Mohaaxa/sidr-math-1.5b-soup-ortho) or [`Mohaaxa/sidr-math-1.5b-soup`](https://huggingface.co/Mohaaxa/sidr-math-1.5b-soup).

## Exact Paired Evaluation (vs `R4-M1` Base, Same Run)

| Model | GSM8K (`n=1,319`, 4K, greedy) | GSM Trunc / Avg Tok | MATH-500 (`n=500`, 16K, `temp=0.6`) | MATH Trunc / Avg Tok |
|---|---:|---:|---:|---:|
| **`sidr-math-1.5b-soup-unlearn` (`U7-04`, `λ=3.50`)** | **`88.25%`** *(**`+1.75`, `p=0.0363*`**)* | **`4.5%` / `1,319` (`−24.9%`)** | `81.40%` *(`−1.60`, `p=0.2005`)* | **`0.0%` / `2,648` (`−13.2%`)** |
| `sidr-math-1.5b-soup` (`U7-00`, base) | `86.50%` | `9.3%` / `1,757` | `83.00%` | `0.2%` / `3,052` |

*Measured geometry:* `COSINE(Δ_good, Δ_bad) = +0.0230` (88.7° nearly orthogonal) · `||W_new - W_base|| / ||W_base|| = 0.00479`.
*Synergy proof (Round 6 controls @ 2K):* Bad-only (`U-C1`) **`−0.76 pts`** · Good-only SFT (`U-G1`) **`−0.46 pts`** · Paired (`U-03`) **`+0.68 pts`** · Paired (`U-04`) **`+1.14 pts`**.

Built by **Mohammed Faisal Parvez (`Mohaaxa`)** using **`sidr-rsi`** (`github.com/faisalhacks/sidr-rsi`).
