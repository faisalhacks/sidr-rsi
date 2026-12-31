"""Round 3 Confirmatory Full-Benchmark Eval (GSM8K n=1,319 + MATH-500 n=500) via vLLM on Modal L4.

Tests whether Round 2's top merged candidates ACTUALLY beat BOTH single parents
with statistical significance (paired McNemar exact test) at fair `max_tokens=2048`:
  - R3-M1: Qwen2.5-Math-1.5B-Instruct (standalone ceiling #1)
  - R3-M2: DeepSeek-R1-Distill-Qwen-1.5B (standalone ceiling #2, untied native)
  - R3-S1: Aligned SLERP (Math-Instruct <-> R1-Distill, t=0.25)
  - R3-S2: True-Parent Convex TA (0.7*Math + 0.3*R1)
  - R3-S3: True-Parent Gentle TIES (d=0.5, s=0.35 — Round 2's 7% trunc sleeper!)

Saves winning merged safetensors checkpoints on Modal Volume `/cache/r3_merged/<id>`
so publishing to Hugging Face `Mohaaxa/` is one clean manual step ONLY IF confirmed.

Usage:
  python showcase/modal_weight_round3_vllm.py --execute --cap-approved 3.00
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent

PINNED_MODELS_R3: Dict[str, Dict[str, Any]] = {
    "true_parent": {
        "repo_id": "Qwen/Qwen2.5-Math-1.5B",
        "revision": "4a83ca6e45",
        "tie_word_embeddings": True,
    },
    "math_instruct": {
        "repo_id": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "revision": "aafeb0fc6f",
        "tie_word_embeddings": True,
    },
    "r1_distill": {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "revision": "ad9f0ae086",
        "tie_word_embeddings": False,
    },
}

RECIPES_R3: List[Dict[str, Any]] = [
    {
        "recipe_id": "R3-M1",
        "title": "Parent #1: Qwen2.5-Math-1.5B-Instruct",
        "kind": "direct",
        "source_key": "math_instruct",
        "tok_key": "math_instruct",
        "save_merged": False,
    },
    {
        "recipe_id": "R3-M2",
        "title": "Parent #2: DeepSeek-R1-Distill-Qwen-1.5B (untied native)",
        "kind": "direct",
        "source_key": "r1_distill",
        "tok_key": "r1_distill",
        "save_merged": False,
    },
    {
        "recipe_id": "R3-S1",
        "title": "Aligned SLERP (Math-Instruct <-> R1-Distill, t=0.25)",
        "kind": "slerp",
        "t": 0.25,
        "tok_key": "math_instruct",
        "save_merged": True,
    },
    {
        "recipe_id": "R3-S2",
        "title": "True-Parent Convex TA (0.7*Math + 0.3*R1)",
        "kind": "task_arithmetic",
        "scales": [0.7, 0.3],
        "tok_key": "math_instruct",
        "save_merged": True,
    },
    {
        "recipe_id": "R3-S3",
        "title": "True-Parent Gentle TIES (d=0.5, s=0.35)",
        "kind": "ties",
        "density": 0.5,
        "scale": 0.35,
        "tok_key": "math_instruct",
        "save_merged": True,
    },
]

try:
    import modal
except ImportError:
    modal = None

GPU_HOURLY_USD = {"L4": 0.80, "A10G": 1.10}

if modal is not None:
    app = modal.App("sidr-rsi-weight-round3")
    hf_cache = modal.Volume.from_name("sidr-rsi-hf-cache", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_pip_install(
            "vllm>=0.6.4",
            "transformers>=4.46",
            "datasets>=3.0",
            "safetensors>=0.4",
            "scipy>=1.11",
            "numpy>=1.26",
        )
    )

    @app.function(
        image=image,
        gpu="L4",
        timeout=3600,
        volumes={"/cache": hf_cache},
        env={"HF_HOME": "/cache/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    )
    def prepare_merges_and_eval_remote(
        recipes: List[Dict[str, Any]],
        pinned_models: Dict[str, Dict[str, Any]],
        max_tokens: int = 2048,
        gsm8k_limit: int = 0,
        math500_limit: int = 0,
    ) -> Dict[str, Any]:
        import gc
        import torch
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from vllm import LLM, SamplingParams

        t0 = time.time()
        merge_root = Path("/cache/r3_merged")
        merge_root.mkdir(parents=True, exist_ok=True)

        # ── Step 1: Load benchmarks cleanly ──────────────────────────────────
        gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
        gsm_items = []
        for i, row in enumerate(gsm_ds):
            if gsm8k_limit and len(gsm_items) >= gsm8k_limit:
                break
            m = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", row["answer"])
            if m:
                gsm_items.append({"idx": i, "q": row["question"], "gold": m.group(1).replace(",", "")})

        m500_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        m500_items = []
        for i, row in enumerate(m500_ds):
            if math500_limit and len(m500_items) >= math500_limit:
                break
            m500_items.append({"idx": i, "q": row["problem"], "gold": str(row["answer"]).strip()})

        print(f"[R3] Loaded GSM8K={len(gsm_items)}, MATH-500={len(m500_items)}", flush=True)

        # ── Step 2: Materialize merged checkpoints cleanly on CPU ────────────
        def _load_cpu(repo_id: str, revision: str):
            try:
                return AutoModelForCausalLM.from_pretrained(repo_id, revision=revision, dtype=torch.bfloat16)
            except TypeError:
                return AutoModelForCausalLM.from_pretrained(repo_id, revision=revision, torch_dtype=torch.bfloat16)

        need_merge = any(r["kind"] != "direct" for r in recipes)
        model_paths: Dict[str, str] = {}

        if need_merge:
            sds: Dict[str, Dict[str, torch.Tensor]] = {}
            base_model_obj = None
            for key, spec in pinned_models.items():
                print(f"[R3] Loading CPU weights {key}: {spec['repo_id']}@{spec['revision']}", flush=True)
                m = _load_cpu(spec["repo_id"], spec["revision"])
                sds[key] = {k: v.clone() for k, v in m.state_dict().items()}
                if key == "true_parent":
                    base_model_obj = m
                else:
                    del m
            tok_math = AutoTokenizer.from_pretrained(
                pinned_models["math_instruct"]["repo_id"],
                revision=pinned_models["math_instruct"]["revision"],
            )

            def _aligned(sk: str, name: str, shape):
                sd = sds[sk]
                if name in sd and sd[name].shape == shape:
                    return sd[name]
                if name == "lm_head.weight" and "model.embed_tokens.weight" in sd and sd["model.embed_tokens.weight"].shape == shape:
                    return sd["model.embed_tokens.weight"]
                return None

            base_sd = sds["true_parent"]
            for r in recipes:
                if r["kind"] == "direct":
                    continue
                out_dir = merge_root / r["recipe_id"]
                if (out_dir / "config.json").is_file() and (out_dir / "model.safetensors").is_file():
                    print(f"[R3] Reusing cached merge {out_dir}", flush=True)
                    model_paths[r["recipe_id"]] = str(out_dir)
                    continue
                print(f"[R3] Building merge {r['recipe_id']}: {r['title']}", flush=True)
                new_sd = {}
                sq_d, sq_b = 0.0, 0.0
                for name, bw in base_sd.items():
                    if not bw.is_floating_point():
                        new_sd[name] = bw
                        continue
                    bf = bw.float()
                    if r["kind"] == "task_arithmetic":
                        s0, s1 = r["scales"]
                        out = bf.clone()
                        t0w = _aligned("math_instruct", name, bw.shape)
                        t1w = _aligned("r1_distill", name, bw.shape)
                        if t0w is not None:
                            out.add_(t0w.float() - bf, alpha=float(s0))
                        if t1w is not None:
                            out.add_(t1w.float() - bf, alpha=float(s1))
                    elif r["kind"] == "ties":
                        density, scale = float(r["density"]), float(r["scale"])
                        trimmed = []
                        for sk in ("math_instruct", "r1_distill"):
                            tw = _aligned(sk, name, bw.shape)
                            if tw is None:
                                continue
                            tv = tw.float() - bf
                            if tv.numel() > 1 and density < 1.0:
                                k = max(1, int(round((1.0 - density) * tv.numel())))
                                th = tv.abs().flatten().kthvalue(k).values
                                tv = torch.where(tv.abs() >= th, tv, torch.zeros_like(tv))
                            trimmed.append(tv)
                        stack = torch.stack(trimmed, dim=0)
                        es = torch.sign(stack.sum(dim=0))
                        agree = (torch.sign(stack) == es) & (stack != 0)
                        dm = (stack * agree).sum(dim=0) / agree.sum(dim=0).clamp(min=1)
                        out = bf + scale * dm
                    elif r["kind"] == "slerp":
                        t = float(r["t"])
                        w0 = _aligned("math_instruct", name, bw.shape).float()
                        w1 = _aligned("r1_distill", name, bw.shape).float()
                        a, b = w0.flatten(), w1.flatten()
                        na, nb = a.norm(), b.norm()
                        if na < 1e-8 or nb < 1e-8:
                            out = (1.0 - t) * w0 + t * w1
                        else:
                            dot = torch.clamp(torch.dot(a / na, b / nb), -1.0, 1.0)
                            if dot.abs() > 0.9995:
                                out = (1.0 - t) * w0 + t * w1
                            else:
                                th = torch.acos(dot)
                                st = torch.sin(th)
                                out = (torch.sin((1.0 - t) * th) / st) * w0 + (torch.sin(t * th) / st) * w1
                    else:
                        out = bf
                    diff = out - bf
                    sq_d += float((diff * diff).sum().item())
                    sq_b += float((bf * bf).sum().item())
                    new_sd[name] = out.to(torch.bfloat16)

                if out_dir.exists():
                    shutil.rmtree(out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                base_model_obj.load_state_dict(new_sd, strict=False)
                base_model_obj.save_pretrained(str(out_dir), safe_serialization=True)
                tok_math.save_pretrained(str(out_dir))
                rel = round(math.sqrt(sq_d / max(sq_b, 1e-12)), 4)
                (out_dir / "sidr_meta.json").write_text(json.dumps({"recipe": r, "real_norm_shift": rel, "parents": pinned_models}, indent=2))
                print(f"[R3] Saved {r['recipe_id']} -> {out_dir} (shift={rel})", flush=True)
                model_paths[r["recipe_id"]] = str(out_dir)
                del new_sd
            del sds, base_model_obj, tok_math
            gc.collect()
            hf_cache.commit()

        # ── Step 3: Exact deterministic answer checkers ──────────────────────
        def _extract_boxed(text: str) -> Optional[str]:
            idx = text.rfind("\\boxed{")
            if idx == -1:
                return None
            i = idx + 7
            depth = 1
            out = []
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

        def _extract_gsm8k(text: str) -> Optional[str]:
            bx = _extract_boxed(text)
            if bx:
                ms = re.findall(r"-?\d[\d,]*(?:\.\d+)?", bx)
                if ms:
                    return ms[-1].replace(",", "")
            for pat in (
                r"####\s*(-?\d[\d,]*(?:\.\d+)?)",
                r"(?:final answer|answer is)[:\s\$]*(-?\d[\d,]*(?:\.\d+)?)",
            ):
                ms = re.findall(pat, text, flags=re.IGNORECASE)
                if ms:
                    return ms[-1].replace(",", "")
            ms = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
            return ms[-1].replace(",", "") if ms else None

        def _norm_math_str(s: Optional[str]) -> str:
            if not s:
                return ""
            x = s.strip().replace("$", "").replace(",", "").replace(" ", "")
            x = x.replace("\\left", "").replace("\\right", "").replace("\\text{", "").replace("\\mathrm{", "")
            x = x.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
            x = x.rstrip(".")
            if x.endswith("}") and "{" not in x:
                x = x[:-1]
            return x

        def _math_eq(pred: Optional[str], gold: str) -> bool:
            if pred is None:
                return False
            np_, ng_ = _norm_math_str(pred), _norm_math_str(gold)
            if np_ == ng_:
                return True
            try:
                return abs(float(np_) - float(ng_)) < 1e-4
            except ValueError:
                return False

        def _extract_math500(text: str) -> Optional[str]:
            bx = _extract_boxed(text)
            if bx:
                return bx
            m = re.findall(r"(?:final answer|answer is)[:\s\$]*([^\n\.]+)", text, flags=re.IGNORECASE)
            if m:
                return m[-1].strip()
            return None

        # ── Step 4: Evaluate ALL 5 models via vLLM at max_tokens=2048 ────────
        res_dir = Path("/cache/r3_results")
        res_dir.mkdir(parents=True, exist_ok=True)
        sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        eval_results = []
        for r in recipes:
            ckpt_file = res_dir / f"{r['recipe_id']}_t{max_tokens}_g{gsm8k_limit}_m{math500_limit}.json"
            if ckpt_file.is_file():
                cached_res = json.loads(ckpt_file.read_text(encoding="utf-8"))
                print(f"[R3] Reusing checkpointed result {ckpt_file.name}: GSM8K={cached_res['gsm8k']['acc_pct']}% MATH-500={cached_res['math500']['acc_pct']}%", flush=True)
                eval_results.append(cached_res)
                continue
            rt0 = time.time()
            if r["kind"] == "direct":
                spec = pinned_models[r["source_key"]]
                mpath = spec["repo_id"]
                mrev = spec["revision"]
            else:
                mpath = model_paths[r["recipe_id"]]
                mrev = None

            print(f"\n[R3] vLLM evaluating {r['recipe_id']}: {r['title']} ({mpath})", flush=True)
            llm = LLM(
                model=mpath,
                revision=mrev,
                dtype="bfloat16",
                max_model_len=max_tokens + 1024,
                gpu_memory_utilization=0.90,
                trust_remote_code=False,
            )
            tok = AutoTokenizer.from_pretrained(mpath, revision=mrev)

            def _fmt(q: str, style: str) -> str:
                if style == "r1":
                    return f"<｜User｜>{q}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<｜Assistant｜><think>\n"
                return f"<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"

            pstyle = "r1" if r["tok_key"] == "r1_distill" else "qwen"
            gsm_prompts = [_fmt(it["q"], pstyle) for it in gsm_items]
            m500_prompts = [_fmt(it["q"], pstyle) for it in m500_items]

            gsm_outs = llm.generate(gsm_prompts, sampling)
            gsm_hits = []
            gsm_trunc = 0
            gsm_toks = 0
            for it, o in zip(gsm_items, gsm_outs):
                txt = o.outputs[0].text
                n_tok = len(o.outputs[0].token_ids)
                gsm_toks += n_tok
                if n_tok >= max_tokens - 1:
                    gsm_trunc += 1
                pred = _extract_gsm8k(txt)
                ok = _math_eq(pred, it["gold"])
                gsm_hits.append(1 if ok else 0)

            m500_outs = llm.generate(m500_prompts, sampling)
            m500_hits = []
            m500_trunc = 0
            m500_toks = 0
            for it, o in zip(m500_items, m500_outs):
                txt = o.outputs[0].text
                n_tok = len(o.outputs[0].token_ids)
                m500_toks += n_tok
                if n_tok >= max_tokens - 1:
                    m500_trunc += 1
                pred = _extract_math500(txt)
                ok = _math_eq(pred, it["gold"])
                m500_hits.append(1 if ok else 0)

            gsm_acc = round(100.0 * sum(gsm_hits) / max(1, len(gsm_hits)), 2)
            m500_acc = round(100.0 * sum(m500_hits) / max(1, len(m500_hits)), 2)
            elapsed_s = round(time.time() - rt0, 1)
            print(
                f"[R3] {r['recipe_id']} | GSM8K={gsm_acc:.2f}% (trunc={100*gsm_trunc/max(1,len(gsm_hits)):.1f}%, avg_tok={gsm_toks/max(1,len(gsm_hits)):.0f}) "
                f"| MATH-500={m500_acc:.2f}% (trunc={100*m500_trunc/max(1,len(m500_hits)):.1f}%, avg_tok={m500_toks/max(1,len(m500_hits)):.0f}) | {elapsed_s}s",
                flush=True,
            )
            rec_out = {
                "recipe_id": r["recipe_id"],
                "title": r["title"],
                "kind": r["kind"],
                "saved_path": model_paths.get(r["recipe_id"]),
                "gsm8k": {
                    "n": len(gsm_hits),
                    "correct": sum(gsm_hits),
                    "acc_pct": gsm_acc,
                    "trunc_pct": round(100.0 * gsm_trunc / max(1, len(gsm_hits)), 1),
                    "avg_tokens": round(gsm_toks / max(1, len(gsm_hits)), 1),
                    "hits": gsm_hits,
                },
                "math500": {
                    "n": len(m500_hits),
                    "correct": sum(m500_hits),
                    "acc_pct": m500_acc,
                    "trunc_pct": round(100.0 * m500_trunc / max(1, len(m500_hits)), 1),
                    "avg_tokens": round(m500_toks / max(1, len(m500_hits)), 1),
                    "hits": m500_hits,
                },
                "elapsed_s": elapsed_s,
            }
            eval_results.append(rec_out)
            ckpt_file.write_text(json.dumps(rec_out), encoding="utf-8")
            hf_cache.commit()

            del llm, tok
            gc.collect()
            torch.cuda.empty_cache()

        hf_cache.commit()
        return {"results": eval_results, "total_elapsed_s": round(time.time() - t0, 1)}


def _mcnemar_exact(hits_a: List[int], hits_b: List[int]) -> Dict[str, Any]:
    from scipy.stats import binomtest
    wins_a = sum(1 for a, b in zip(hits_a, hits_b) if a == 1 and b == 0)
    wins_b = sum(1 for a, b in zip(hits_a, hits_b) if a == 0 and b == 1)
    n_disc = wins_a + wins_b
    p = float(binomtest(wins_a, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"wins_cand": wins_a, "wins_parent": wins_b, "n_discordant": n_disc, "p_value": round(p, 6)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Round 3 Full Confirmatory vLLM Showcase")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--gsm8k-limit", type=int, default=0, help="0 = full 1,319")
    parser.add_argument("--math500-limit", type=int, default=0, help="0 = full 500")
    parser.add_argument("--cap-approved", type=float, default=0.0)
    args = parser.parse_args()

    canonical = json.dumps(RECIPES_R3, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sha = hashlib.sha256(canonical).hexdigest()
    print(f"=== sidr-rsi Round 3 FULL Confirmatory vLLM Eval (GSM8K 1,319 + MATH-500 500) ===", flush=True)
    print(f"SHA-256 Frozen Pre-Registration: {sha}", flush=True)

    if not args.execute:
        print("DRY-RUN complete ($0 spent).", flush=True)
        return 0
    if args.cap_approved <= 0 or args.cap_approved > 5.00:
        print("ERROR: --cap-approved must be in (0, 5.00].", file=sys.stderr)
        return 2

    with modal.enable_output():
        with app.run():
            remote = prepare_merges_and_eval_remote.remote(
                RECIPES_R3,
                PINNED_MODELS_R3,
                max_tokens=args.max_tokens,
                gsm8k_limit=args.gsm8k_limit,
                math500_limit=args.math500_limit,
            )

    results = remote["results"]
    parents = [r for r in results if r["kind"] == "direct"]
    best_gsm_parent = max(parents, key=lambda x: x["gsm8k"]["acc_pct"])
    best_m500_parent = max(parents, key=lambda x: x["math500"]["acc_pct"])

    comparisons = {}
    for r in results:
        if r["kind"] == "direct":
            continue
        comparisons[r["recipe_id"]] = {
            "vs_best_gsm_parent": {
                "parent_id": best_gsm_parent["recipe_id"],
                "delta_pts": round(r["gsm8k"]["acc_pct"] - best_gsm_parent["gsm8k"]["acc_pct"], 2),
                **_mcnemar_exact(r["gsm8k"]["hits"], best_gsm_parent["gsm8k"]["hits"]),
            },
            "vs_best_math500_parent": {
                "parent_id": best_m500_parent["recipe_id"],
                "delta_pts": round(r["math500"]["acc_pct"] - best_m500_parent["math500"]["acc_pct"], 2),
                **_mcnemar_exact(r["math500"]["hits"], best_m500_parent["math500"]["hits"]),
            },
        }

    # Strip per-item arrays in compact summary? Keep full for auditability!
    est_usd = round((remote["total_elapsed_s"] / 3600.0) * GPU_HOURLY_USD["L4"], 3)
    run_id = f"mws3_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{sha[:6]}"
    report = {
        "run_id": run_id,
        "run_type": "modal_weight_showcase_r3_vllm",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gpu": "L4",
        "max_tokens": args.max_tokens,
        "est_cost_usd": est_usd,
        "frozen_sha256": sha,
        "models_pinned": PINNED_MODELS_R3,
        "total_elapsed_s": remote["total_elapsed_s"],
        "comparisons_vs_best_parent": comparisons,
        "results": results,
    }
    out_path = ROOT / "runs" / f"modal_weight_round3_{run_id}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== ROUND 3 FULL RESULTS ({out_path.name}) ===", flush=True)
    print(f"Elapsed: {remote['total_elapsed_s']:.1f}s | Est. GPU bill: ~${est_usd:.3f}", flush=True)
    for r in results:
        print(f"  {r['recipe_id']} | GSM8K={r['gsm8k']['acc_pct']:6.2f}% (trunc={r['gsm8k']['trunc_pct']:4.1f}%, tok={r['gsm8k']['avg_tokens']:5.0f}) | MATH-500={r['math500']['acc_pct']:6.2f}% (trunc={r['math500']['trunc_pct']:4.1f}%, tok={r['math500']['avg_tokens']:5.0f}) | {r['title']}", flush=True)
    print("\n=== PAIRED McNEMAR vs BEST SINGLE PARENT ===", flush=True)
    for rid, comp in comparisons.items():
        g, m = comp["vs_best_gsm_parent"], comp["vs_best_math500_parent"]
        print(f"  {rid} | GSM8K {g['delta_pts']:+.2f} pts vs {g['parent_id']} (p={g['p_value']:.4f}, W/L={g['wins_cand']}/{g['wins_parent']}) | MATH-500 {m['delta_pts']:+.2f} pts vs {m['parent_id']} (p={m['p_value']:.4f}, W/L={m['wins_cand']}/{m['wins_parent']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
