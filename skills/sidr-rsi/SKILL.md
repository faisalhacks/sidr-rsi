---
name: sidr-rsi
description: Pre-flight LLM research, hypothesis-tree pruning, and weight-merge design guard. Use BEFORE spending long context tokens or GPU compute when designing small LLMs, weight merges (Soup/SLERP/TIES/DARE), fine-tuning/RLVR pipelines, Text-to-SQL/Math specialists, or failure-unlearning experiments.
---

# sidr-rsi — Research Hypothesis & Weight-Merge Pre-Flight Skill

Instead of burning long LLM context iterations and wasted GPU runs guessing recipes, run a **30-second deterministic pre-flight** grounded in `sidr-rsi`'s empirically measured laws.

## Empirical Laws (Measured on Real Modal A100/L4 Runs, Dec 2026)

1. **Always check `tie_word_embeddings` & `eos_token_id` BEFORE merging.**
   - `DeepSeek-R1-Distill-Qwen-1.5B` has an **untied `lm_head`** (`||lm_head - embed|| / ||embed|| = 0.2559`), while `Qwen2.5-Math-1.5B` and `Qwen2.5-Math-1.5B-Instruct` are tied (`0.0000`). Ignoring this silently crushes output projections.
2. **Always merge from the *true* parent (`||ΔW||/||W||`).**
   - Wrong-parent deltas (`Qwen2.5-1.5B` → `Math-Instruct`/`R1-Distill`) measured **`1.01–1.09`** (5×–8.7× too big) and collapsed TIES to **`2.0%`**. Fixing parent lineage + `lm_head` alignment + scale rescued TIES to **`80.0%` (`+78.0 pp`)**.
3. **Never use TIES-Merging inside a tight (`<0.01`) RLVR basin.**
   - Across `DeepScaleR`, `ProRL`, and `JustRL-DeepSeek-1.5B` (`||ΔW||/||W|| = 0.0007–0.0050`), **Equal Model Soup (`R4-M1`)** hit **`83.80%` 16K MATH-500** (`0.0%` trunc, **shortest tokens**) and **`86.88%` GSM8K (`p=0.0444*`)**, whereas **3-way TIES (`d=0.5`)** dropped 4K MATH-500 by **`−10.0 pts` (`p<0.0001`)**.
4. **Equal Soup Boundary Law: only soup peers within `≤4 pts`.**
   - When Math `1.5B` parents were within `3.8 pts` (`83.6 / 80.6 / 79.8%`), Equal Soup beat all 3.
   - When SQL `3B` had one dominant parent **`+9–10 pts` ahead** (`XiYanSQL 79.69%` vs `70.89% / 69.34%`), souping dragged it **down `−4.84 to −5.90 pts` (`p<0.0001`)**.
5. **Reject buzzword-dressed dead ends deterministically.**
   - LLM councils can give `"GRPO-based SQL Syntax Verification"` high scores (`V=6.60` in Wave 1). Always check `detect_anti_patterns()` (`syntax_only_sql_rl`, `cross_tokenizer_weight_avg`, `unverified_self_play`, `answer_only_no_scratchpad`, `raw_ddl_no_linking`, `tiny_lora_weak_base`).
   - Empirical proof: `SQL-R1-3B` hit **`98.8%` valid SQL** yet only **`69.34%` EX** — syntax ≠ semantics.
6. **SHA-256 pre-register BEFORE launching real GPU runs.**
   - Always freeze ranked recipes (including ≥1 pruned dead-end control!) before touching real evals, and report exact paired McNemar `p`-values + truncation rates + negative results.

## Workflow (If `sidr-rsi` MCP Is Connected)

1. Call `sidr_dead_ends` for the target domain (`math` | `sql` | `all`).
2. Call `sidr_detect_antipatterns` on every proposed hypothesis (blocks disguised dead ends immediately).
3. If merging weights, call `sidr_preflight_merge` with Hugging Face `repo_ids`, optional `parent_scores`, and `delta_norms`.
4. Call `sidr_rank_hypotheses` (`method="hybrid"`, fixed `seed`) to pick top survivors using fuzzy + game-theory + NSGA-II diversity.
5. Call `sidr_freeze_experiment` to lock SHA-256 before executing real benchmarks on Kaggle/Modal.

## Workflow (Without MCP — Local CLI)

```powershell
cd C:\Users\intel\Downloads\OU\projects\sidr-rsi
python run_backtest.py --explore "<goal>" --max-depth 2 --branch-factor 3 --seed-top 2 --selector hybrid --seed 42 --provider auto
```

## MCP Registration Snippet (`mcp_config.json` / `.mcp.json`)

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
