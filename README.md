# sidr-rsi

**Pre-registered Hypothesis-Tree Research Engine, Weight-Edit Audit Toolkit & MCP Guard** for discovering Pareto-optimal small open-source LLMs — **without burning long LLM context iterations or wasted GPU compute.**

- **Live Hugging Face Model:** [`Mohaaxa/sidr-math-1.5b-soup`](https://huggingface.co/Mohaaxa/sidr-math-1.5b-soup) (`1.5B` zero-training RLVR soup — **#1 on 16K MATH-500 `83.80%` with `0.0%` trunc & shortest tokens**, **#1 on GSM8K `86.88%`, `p=0.0444*`**)
- **MCP Server (6 zero-dep stdio tools):** [`sidr_mcp.py`](sidr_mcp.py)
- **Reusable Agent Skill:** [`skills/sidr-rsi/SKILL.md`](skills/sidr-rsi/SKILL.md)
- **Live Prior-Art & HF Scout:** [`sidr/research_scout.py`](sidr/research_scout.py)
- **Full Launch & Paper Plan:** [`docs/LAUNCH_PLAN_2027.md`](docs/LAUNCH_PLAN_2027.md)

---

## Verified Real Modal GPU Results (Rounds 1–6, Zero Cherry-Picking)

Every GPU run below used a **SHA-256 pre-registered lock** written before loading weights, exact deterministic checkers (zero LLM judge), and paired McNemar `p`-values.

| Round | Setup | Headline Real Result | Key Scientific Discovery |
|---|---|---|---|
| **R1** | `L4`, GSM8K `n=100`, 512 tok | Base `76%`, SLERP `45%`, TIES `2%`, DARE `1%`, Pruned `0%` / `0%` | 0 false prunes (`26.5%` GPU saved), caught **untied `lm_head` (`25.59%` drift)** on `R1-Distill` + wrong parent anchor! |
| **R2** | `L4`, GSM8K `n=100`, 512 tok | Wrong-parent TIES **`2.0%`** → True-parent Gentle TIES **`80.0%`** (`7%` trunc!) | Measured exact **`5.1×–8.7×`** wrong-parent delta blow-up (`1.01/1.09` vs `0.20/0.13`). |
| **R3** | `L4`, full `GSM8K 1,319` + `MATH-500 500` (2K tok) | `R3-S2` Convex TA: **MATH-500 `71.80%`** (+2.80, `p=0.087`, **652 tok**!) | Beat `Qwen2.5-Math-1.5B-Instruct` (`69.0%`) & `R1-Distill` (`46.4%` @ 2K). |
| **R4** | `7× A100`, full `GSM8K 1,319` + `MATH-500 500` (4K tok) | **`R4-M1` Equal Soup:** GSM8K **`86.88%`** (`p=0.0444*`, trunc **`8.3%`**) · TIES `58.8%` (**`−10.0 pts`, `p<0.0001`**) | Inside a tight **`0.07%–0.50%`** RLVR basin, **50% TIES trim destroys reasoning** while Equal Soup wins! |
| **R4b** | `4× A100`, full `MATH-500 500` (**16K tok**, `temp=0.6`) | **`R4-M1` Equal Soup:** **`83.80%`** (`0.0%` trunc, **`3,067` avg tok**) vs `ProRL 83.60%` (`3,318`), `JustRL 80.60%` (`p=0.0090**`), `DeepScaleR 79.80%` (`p=0.0017**`) | **#1 accuracy, #1 shortest tokens, #1 GSM8K** — published live to [`Mohaaxa/sidr-math-1.5b-soup`](https://huggingface.co/Mohaaxa/sidr-math-1.5b-soup)! |
| **R5** | `7× A100`, **Text-to-SQL `3B`**, real Spider dev SQLite `n=1,034` | **Negative result:** `XiYanSQL 79.69%` > Soups `73.79–74.85%` (`−4.84..−5.90`, `p<0.0001`) | **Equal Soup Boundary Law:** only soup peers within **`≤4 pts`**! Also `SQL-R1-3B`: **`98.8%` valid SQL** vs **`69.34%` EX** (syntax ≠ semantics). |
| **R6** | `A100`, **Failure-Unlearning** on `R4-M1` (170 paired GSM8K **train** traces → 1,319 **test**) | **`U-04` (`−0.60·(bad−good)`):** **`80.52%`** (`+1.14`, **`trunc 27.6% → 21.4%`**, `−90 tok`) vs Bad-Only `78.62%` (`−0.76`) & Good-Only `78.92%` (`−0.46`) | **Synergistic win:** subtracting the *paired* failure delta beat BOTH single halves. |
| **R7** | `7× A100`, **Peak Failure-Unlearning + `ResRL` Ortho-Proj** (`cos(good, bad) = +0.0230`) | **`U7-04` (`λ=3.50`):** GSM8K **`88.25%`** (`+1.75`, **`p=0.0363*`**, trunc **`9.3%→4.5%`**, **`−24.9%` tok**) · **`U7-P1` (`bad⊥good`):** OOD MATH-500 **`83.80%`** (`+0.80`, `−6.3%` tok) | Correct & failing LoRA deltas are **88.7° orthogonal**! Single-domain unlearning trades OOD depth; ortho-proj fixes it. |
| **R8** | `5× A100`, **Family B** (`OpenMath-Nemotron-1.5B ↔ JustRL-Nemotron-1.5B`, **16K MATH-500**) | **All 3 blends beat BOTH parents:** `α=0.0` `82.4%` · `0.25` `83.2%` · **`0.50` `83.6%` (`−11.1%` tok)** · `0.75` `83.4%` · `1.0` `83.0%` | **3rd replication of Equal Soup Boundary Law**! `R4-M1` stays #1 overall (`83.80%`, `3,067 tok` — **36% shorter!**). |

---

## Quickstart

```powershell
# Run automated tests (25/25 passing)
python -m pytest -q

# Live prior-art & Hugging Face config scout ($0)
python sidr/research_scout.py "negative reinforcement reasoning LLM" --n 5

# 2021-2026 causal lineage chain backtest (offline smoke or --provider auto)
python run_backtest.py --chain-backtest --domain all --chain-depth 3 --selector hybrid --seed 42 --provider offline

# Launch local zero-CDN dashboard (5 tabs incl. Lineage Timeline 2021-2026)
python run_backtest.py --serve --port 8765
```

## Use as an MCP Server (Claude Code / Antigravity / Cursor / Codex)

```json
{
  "mcpServers": {
    "sidr-rsi": {
      "command": "python",
      "args": ["C:\\Users\\intel\\Downloads\\OU\\projects\\sidr-rsi\\sidr_mcp.py"]
    }
  }
}
```
Exposes 6 zero-dependency tools: `sidr_detect_antipatterns`, `sidr_preflight_merge`, `sidr_rank_hypotheses`, `sidr_dead_ends`, `sidr_freeze_experiment`, `sidr_scout_prior_art`.

## Honesty Rules
- All `control_dead_end` / `documented_failure` rows carry `null` scores (zero fabricated numbers).
- Every negative result (`R1`, `R4 TIES`, `R5 SQL soups`, `R6 U-C1/U-G1`) is published alongside wins.
- Secrets are read strictly from environment / `.env` / `SIDR_ENV_FILE` and never committed.
