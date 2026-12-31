"""Round 4b: FULL 16,384-token MATH-500 Confirmatory Eval (official R1 protocol: temp=0.6, top_p=0.95).

Compares our winning 3-Way Equal Soup `R4-M1` (already saved on `/cache/r4_merged/R4-M1`)
against ALL THREE single parents on FULL `HuggingFaceH4/MATH-500` (n=500) at
`max_tokens=16384`, `temperature=0.6`, `top_p=0.95`, `seed=42` — eliminating the
greedy `<think>` repetition loops that capped Round 4 at 4096 tokens!

Runs across 4 PARALLEL A100-40GB GPUs via Modal `.map()`.
Checkpoints every model to `/cache/r4b_results/` so restarts lose nothing.

Usage:
  python showcase/modal_round4_full_16k.py --execute --cap-approved 6.00
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent

MODELS_R4B: List[Dict[str, Any]] = [
    {"id": "R4-P1", "title": "Parent: DeepScaleR-1.5B-Preview", "path": "agentica-org/DeepScaleR-1.5B-Preview", "rev": "e3f524ce41", "is_ours": False},
    {"id": "R4-P2", "title": "Parent: Nemotron-Research-Reasoning-1.5B (ProRL)", "path": "nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", "rev": "c62ac5e70b", "is_ours": False},
    {"id": "R4-P3", "title": "Parent: JustRL-DeepSeek-1.5B", "path": "hbx/JustRL-DeepSeek-1.5B", "rev": "0637e4096c", "is_ours": False},
    {"id": "R4-M1", "title": "OURS: 3-Way Equal Soup (DeepScaleR + ProRL + JustRL)", "path": "/cache/r4_merged/R4-M1", "rev": None, "is_ours": True},
]

try:
    import modal
except ImportError:
    modal = None

A100_HOURLY_USD = 2.10

if modal is not None:
    app = modal.App("sidr-rsi-round4b-16k")
    hf_cache = modal.Volume.from_name("sidr-rsi-hf-cache", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_pip_install(
            "vllm>=0.6.4",
            "transformers>=4.46",
            "datasets>=3.0",
            "scipy>=1.11",
            "numpy>=1.26",
            "sympy>=1.13",
        )
    )

    @app.function(
        image=image,
        gpu="A100-40GB",
        timeout=3600,
        volumes={"/cache": hf_cache},
        env={"HF_HOME": "/cache/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    )
    def eval_math500_16k(args_tuple: tuple) -> Dict[str, Any]:
        spec, max_tokens, temperature, top_p, seed = args_tuple
        from datasets import load_dataset
        from vllm import LLM, SamplingParams

        mid = spec["id"]
        res_dir = Path("/cache/r4b_results")
        res_dir.mkdir(parents=True, exist_ok=True)
        ckpt = res_dir / f"{mid}_t{max_tokens}_tmp{temperature}_s{seed}.json"
        if ckpt.is_file():
            data = json.loads(ckpt.read_text(encoding="utf-8"))
            print(f"[R4B] Cached {mid}: MATH-500={data['acc_pct']:.2f}%", flush=True)
            return data

        hf_cache.reload()
        t0 = time.time()

        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        items = [{"idx": i, "q": row["problem"], "gold": str(row["answer"]).strip(), "level": row.get("level")} for i, row in enumerate(ds)]

        def _fmt(q: str) -> str:
            return f"<｜User｜>{q}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<｜Assistant｜><think>\n"

        def _extract_boxed(text: str) -> Optional[str]:
            idx = text.rfind("\\boxed{")
            if idx == -1:
                return None
            i, depth, out = idx + 7, 1, []
            while i < len(text) and depth > 0:
                ch = text[i]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        break
                out.append(ch)
                i += 1
            return "".join(out).strip() if depth == 0 else None

        def _norm(s: Optional[str]) -> str:
            if not s:
                return ""
            x = s.strip().replace("$", "").replace(",", "").replace(" ", "")
            x = x.replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
            x = x.replace("\\text{", "").replace("\\mathrm{", "")
            if x.endswith("}") and x.count("{") < x.count("}"):
                x = x[:-1]
            return x.rstrip(".")

        def _eq(pred: Optional[str], gold: str) -> bool:
            if pred is None:
                return False
            a, b = _norm(pred), _norm(gold)
            if a == b:
                return True
            try:
                return abs(float(a) - float(b)) < 1e-4
            except ValueError:
                pass
            # Light sympy equivalence fallback for fractions/radicals (e.g. \frac{1}{2} == 0.5)
            try:
                import sympy as sp
                from sympy.parsing.latex import parse_latex
                pa = parse_latex(pred.strip())
                pb = parse_latex(gold.strip())
                if sp.simplify(pa - pb) == 0:
                    return True
            except Exception:
                pass
            return False

        llm = LLM(
            model=spec["path"],
            revision=spec["rev"],
            dtype="bfloat16",
            max_model_len=max_tokens + 1024,
            gpu_memory_utilization=0.92,
        )
        sp = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)

        outs = llm.generate([_fmt(it["q"]) for it in items], sp)
        hits, trunc, total_tok = [], 0, 0
        for it, o in zip(items, outs):
            txt = o.outputs[0].text
            nt = len(o.outputs[0].token_ids)
            total_tok += nt
            if nt >= max_tokens - 1:
                trunc += 1
            pred = _extract_boxed(txt)
            hits.append(1 if _eq(pred, it["gold"]) else 0)

        elapsed_s = round(time.time() - t0, 1)
        out = {
            "id": mid,
            "title": spec["title"],
            "is_ours": spec["is_ours"],
            "n": len(hits),
            "correct": sum(hits),
            "acc_pct": round(100.0 * sum(hits) / len(hits), 2),
            "trunc_pct": round(100.0 * trunc / len(hits), 1),
            "avg_tokens": round(total_tok / len(hits), 1),
            "elapsed_s": elapsed_s,
            "hits": hits,
        }
        ckpt.write_text(json.dumps(out), encoding="utf-8")
        hf_cache.commit()
        print(f"[R4B] {mid} | MATH-500={out['acc_pct']:.2f}% ({out['correct']}/500) | trunc={out['trunc_pct']}% | avg_tok={out['avg_tokens']:.0f} | {elapsed_s}s", flush=True)
        return out


def _mcnemar(ha: List[int], hb: List[int]) -> Dict[str, Any]:
    from scipy.stats import binomtest
    wa = sum(1 for a, b in zip(ha, hb) if a == 1 and b == 0)
    wb = sum(1 for a, b in zip(ha, hb) if a == 0 and b == 1)
    nd = wa + wb
    return {"wins_ours": wa, "wins_parent": wb, "p_value": round(float(binomtest(wa, nd, 0.5).pvalue), 6) if nd else 1.0}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cap-approved", type=float, default=0.0)
    args = parser.parse_args()

    sha = hashlib.sha256(json.dumps(MODELS_R4B, sort_keys=True).encode()).hexdigest()
    print(f"=== sidr-rsi Round 4b: FULL 16K MATH-500 (official R1 protocol: temp={args.temperature}, top_p={args.top_p}, seed={args.seed}) ===", flush=True)
    print(f"SHA-256 lock: {sha}", flush=True)
    if not args.execute:
        print("DRY-RUN complete ($0 spent).", flush=True)
        return 0
    if args.cap_approved <= 0 or args.cap_approved > 8.00:
        print("ERROR: --cap-approved must be in (0, 8.00].", file=sys.stderr)
        return 2

    t0 = time.time()
    with modal.enable_output():
        with app.run():
            results = list(
                eval_math500_16k.map(
                    [(m, args.max_tokens, args.temperature, args.top_p, args.seed) for m in MODELS_R4B]
                )
            )

    wall_s = round(time.time() - t0, 1)
    gpu_s = sum(r["elapsed_s"] for r in results)
    est_usd = round((gpu_s / 3600.0) * A100_HOURLY_USD, 3)

    ours = next(r for r in results if r["is_ours"])
    parents = [r for r in results if not r["is_ours"]]
    comps = {
        p["id"]: {"delta_pts": round(ours["acc_pct"] - p["acc_pct"], 2), **_mcnemar(ours["hits"], p["hits"])}
        for p in parents
    }
    best_p = max(parents, key=lambda x: x["acc_pct"])

    run_id = f"mws4b_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{sha[:6]}"
    out_path = ROOT / "runs" / f"modal_round4b_16k_{run_id}.json"
    out_path.write_text(json.dumps({
        "run_id": run_id, "run_type": "modal_round4b_16k", "timestamp": datetime.now(timezone.utc).isoformat(),
        "protocol": {"max_tokens": args.max_tokens, "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed},
        "wall_s": wall_s, "total_gpu_s": gpu_s, "est_cost_usd": est_usd,
        "frozen_sha256": sha, "comparisons_ours_vs_parents": comps, "results": results,
    }, indent=2), encoding="utf-8")

    print(f"\n=== ROUND 4B FULL 16K MATH-500 ({out_path.name}) ===", flush=True)
    print(f"Wall: {wall_s:.1f}s | GPU sum: {gpu_s:.1f}s | Est. cost: ~${est_usd:.3f}", flush=True)
    for r in sorted(results, key=lambda x: -x["acc_pct"]):
        print(f"  {r['id']} | MATH-500={r['acc_pct']:6.2f}% ({r['correct']}/500) | trunc={r['trunc_pct']:4.1f}% | avg_tok={r['avg_tokens']:6.0f} | {r['elapsed_s']:5.1f}s | {r['title']}", flush=True)
    print(f"\n=== R4-M1 (OURS) vs EACH PARENT (Paired McNemar) ===", flush=True)
    for pid, c in comps.items():
        print(f"  vs {pid}: {c['delta_pts']:+.2f} pts (p={c['p_value']:.4f}, W/L={c['wins_ours']}/{c['wins_parent']})", flush=True)
    print(f"BEATS BEST PARENT ({best_p['id']} {best_p['acc_pct']}%)? {'YES' if ours['acc_pct'] > best_p['acc_pct'] else 'NO'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
