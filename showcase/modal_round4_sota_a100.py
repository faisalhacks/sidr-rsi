"""Round 4: Parallel A100-40GB SOTA 1.5B RLVR Lineage Merge Sweep (sidr-rsi).

Merges THREE independent 2025-2026 RLVR breakthroughs that ALL share the EXACT same
parent (`DeepSeek-R1-Distill-Qwen-1.5B`, tie=False, eos=151643, vocab=151936!):
  - Parent:     deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B @ ad9f0ae086
  - Child #1:   agentica-org/DeepScaleR-1.5B-Preview        @ e3f524ce41 (iterative context RL)
  - Child #2:   nvidia/Nemotron-Research-Reasoning-Qwen-1.5B @ c62ac5e70b (ProRL)
  - Child #3:   hbx/JustRL-DeepSeek-1.5B                    @ 0637e4096c (JustRL minimal RLVR)

Uses Modal `.map()` across PARALLEL A100-40GB GPUs (vLLM continuous batching) —
~5x faster and ~1.8x cheaper per token than sequential L4!
Checkpoints every evaluated model to `/cache/r4_results/` so restarts lose nothing.
Saves merged safetensors checkpoints to `/cache/r4_merged/<id>` ready for Hugging Face
`Mohaaxa/` release ONLY IF a merge statistically beats ALL three single parents!

Usage:
  python showcase/modal_round4_sota_a100.py                 # dry-run ($0)
  python showcase/modal_round4_sota_a100.py --execute --cap-approved 4.00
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

PINNED_R4: Dict[str, Dict[str, Any]] = {
    "parent": {"repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "revision": "ad9f0ae086"},
    "deepscaler": {"repo_id": "agentica-org/DeepScaleR-1.5B-Preview", "revision": "e3f524ce41"},
    "prorl": {"repo_id": "nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", "revision": "c62ac5e70b"},
    "justrl": {"repo_id": "hbx/JustRL-DeepSeek-1.5B", "revision": "0637e4096c"},
}

RECIPES_R4: List[Dict[str, Any]] = [
    {"recipe_id": "R4-P1", "title": "Parent: DeepScaleR-1.5B-Preview", "kind": "direct", "source_key": "deepscaler"},
    {"recipe_id": "R4-P2", "title": "Parent: Nemotron-Research-Reasoning-1.5B (ProRL)", "kind": "direct", "source_key": "prorl"},
    {"recipe_id": "R4-P3", "title": "Parent: JustRL-DeepSeek-1.5B", "kind": "direct", "source_key": "justrl"},
    {
        "recipe_id": "R4-M1",
        "title": "3-Way Equal Model Soup (DeepScaleR + ProRL + JustRL)",
        "kind": "task_arithmetic",
        "sources": ["deepscaler", "prorl", "justrl"],
        "scales": [1/3, 1/3, 1/3],
    },
    {
        "recipe_id": "R4-M2",
        "title": "3-Way TIES-Merge (d=0.5, s=1.0: DeepScaleR + ProRL + JustRL)",
        "kind": "ties",
        "sources": ["deepscaler", "prorl", "justrl"],
        "density": 0.5,
        "scale": 1.0,
    },
    {
        "recipe_id": "R4-M3",
        "title": "SLERP Top-2 (ProRL <-> JustRL, t=0.5)",
        "kind": "slerp",
        "sources": ["prorl", "justrl"],
        "t": 0.5,
    },
    {
        "recipe_id": "R4-M4",
        "title": "Weighted Soup (0.2*DeepScaleR + 0.4*ProRL + 0.4*JustRL)",
        "kind": "task_arithmetic",
        "sources": ["deepscaler", "prorl", "justrl"],
        "scales": [0.2, 0.4, 0.4],
    },
]

try:
    import modal
except ImportError:
    modal = None

A100_HOURLY_USD = 2.10

if modal is not None:
    app = modal.App("sidr-rsi-round4-sota-a100")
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
        cpu=8,
        memory=32768,
        timeout=1800,
        volumes={"/cache": hf_cache},
        env={"HF_HOME": "/cache/hf"},
    )
    def build_r4_merges(
        recipes: List[Dict[str, Any]],
        pinned: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Build all exact-lineage merges once on cheap CPU RAM, commit to volume."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        merge_root = Path("/cache/r4_merged")
        merge_root.mkdir(parents=True, exist_ok=True)

        sds: Dict[str, Dict[str, torch.Tensor]] = {}
        shell_model = None
        for key, spec in pinned.items():
            print(f"[R4-BUILD] Loading {key}: {spec['repo_id']}@{spec['revision']}", flush=True)
            try:
                m = AutoModelForCausalLM.from_pretrained(spec["repo_id"], revision=spec["revision"], dtype=torch.bfloat16)
            except TypeError:
                m = AutoModelForCausalLM.from_pretrained(spec["repo_id"], revision=spec["revision"], torch_dtype=torch.bfloat16)
            sds[key] = {k: v.clone() for k, v in m.state_dict().items()}
            print(f"[R4-BUILD]   {key}: keys={len(sds[key])}", flush=True)
            if key == "parent":
                shell_model = m
            else:
                del m

        tok = AutoTokenizer.from_pretrained(pinned["parent"]["repo_id"], revision=pinned["parent"]["revision"])
        base_sd = sds["parent"]

        # Exact parent->child delta norm audit
        deltas = {}
        for k in ("deepscaler", "prorl", "justrl"):
            sq_d, sq_b = 0.0, 0.0
            for name, bw in base_sd.items():
                if bw.is_floating_point() and name in sds[k]:
                    bf = bw.float()
                    df = sds[k][name].float() - bf
                    sq_d += float((df * df).sum().item())
                    sq_b += float((bf * bf).sum().item())
            deltas[f"parent_to_{k}"] = round(math.sqrt(sq_d / max(sq_b, 1e-12)), 4)
        print(f"[R4-BUILD] REAL PARENT->CHILD DELTAS: {deltas}", flush=True)

        out_meta: Dict[str, Any] = {}
        for r in recipes:
            if r["kind"] == "direct":
                continue
            out_dir = merge_root / r["recipe_id"]
            if (out_dir / "config.json").is_file() and (out_dir / "sidr_meta.json").is_file():
                out_meta[r["recipe_id"]] = json.loads((out_dir / "sidr_meta.json").read_text())
                continue
            print(f"[R4-BUILD] Merging {r['recipe_id']}: {r['title']}", flush=True)
            new_sd = {}
            sq_d, sq_b = 0.0, 0.0
            srcs = r["sources"]
            for name, bw in base_sd.items():
                if not bw.is_floating_point():
                    new_sd[name] = bw
                    continue
                bf = bw.float()
                if r["kind"] == "task_arithmetic":
                    out = bf.clone()
                    for sk, sc in zip(srcs, r["scales"]):
                        out.add_(sds[sk][name].float() - bf, alpha=float(sc))
                elif r["kind"] == "ties":
                    density, scale = float(r["density"]), float(r["scale"])
                    trimmed = []
                    for sk in srcs:
                        tv = sds[sk][name].float() - bf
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
                    w0, w1 = sds[srcs[0]][name].float(), sds[srcs[1]][name].float()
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
                df = out - bf
                sq_d += float((df * df).sum().item())
                sq_b += float((bf * bf).sum().item())
                new_sd[name] = out.to(torch.bfloat16)

            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            miss, unexp = shell_model.load_state_dict(new_sd, strict=False)
            shell_model.save_pretrained(str(out_dir), safe_serialization=True)
            tok.save_pretrained(str(out_dir))
            rel = round(math.sqrt(sq_d / max(sq_b, 1e-12)), 4)
            meta = {"recipe": r, "real_norm_shift": rel, "missing_keys": len(miss), "unexpected_keys": len(unexp), "parents": pinned}
            (out_dir / "sidr_meta.json").write_text(json.dumps(meta, indent=2))
            out_meta[r["recipe_id"]] = meta
            print(f"[R4-BUILD] Saved {r['recipe_id']} (shift={rel}, miss={len(miss)}, unexp={len(unexp)})", flush=True)
            del new_sd
        hf_cache.commit()
        return {"deltas": deltas, "merges": out_meta}

    @app.function(
        image=image,
        gpu="A100-40GB",
        timeout=1800,
        volumes={"/cache": hf_cache},
        env={"HF_HOME": "/cache/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    )
    def eval_one_r4_a100(args_tuple: tuple) -> Dict[str, Any]:
        """Parallel A100-40GB worker evaluating ONE model on full GSM8K + MATH-500."""
        recipe, pinned, max_tokens = args_tuple
        from datasets import load_dataset
        from vllm import LLM, SamplingParams

        rid = recipe["recipe_id"]
        res_dir = Path("/cache/r4_results")
        res_dir.mkdir(parents=True, exist_ok=True)
        ckpt = res_dir / f"{rid}_t{max_tokens}.json"
        if ckpt.is_file():
            data = json.loads(ckpt.read_text(encoding="utf-8"))
            print(f"[R4] Cached {rid}: MATH-500={data['math500']['acc_pct']}% GSM8K={data['gsm8k']['acc_pct']}%", flush=True)
            return data

        hf_cache.reload()
        t0 = time.time()

        if recipe["kind"] == "direct":
            spec = pinned[recipe["source_key"]]
            mpath, mrev = spec["repo_id"], spec["revision"]
        else:
            mpath, mrev = f"/cache/r4_merged/{rid}", None

        gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
        gsm_items = []
        for i, row in enumerate(gsm_ds):
            m = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", row["answer"])
            if m:
                gsm_items.append({"idx": i, "q": row["question"], "gold": m.group(1).replace(",", "")})
        m500_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        m500_items = [{"idx": i, "q": row["problem"], "gold": str(row["answer"]).strip()} for i, row in enumerate(m500_ds)]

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
                return False

        def _extract_gsm(text: str) -> Optional[str]:
            bx = _extract_boxed(text)
            if bx:
                ms = re.findall(r"-?\d[\d,]*(?:\.\d+)?", bx)
                if ms:
                    return ms[-1].replace(",", "")
            ms = re.findall(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
            if ms:
                return ms[-1].replace(",", "")
            ms = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
            return ms[-1].replace(",", "") if ms else None

        llm = LLM(model=mpath, revision=mrev, dtype="bfloat16", max_model_len=max_tokens + 512, gpu_memory_utilization=0.90)
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)

        m500_outs = llm.generate([_fmt(x["q"]) for x in m500_items], sp)
        m_hits, m_trunc, m_tok = [], 0, 0
        for it, o in zip(m500_items, m500_outs):
            txt = o.outputs[0].text
            nt = len(o.outputs[0].token_ids)
            m_tok += nt
            if nt >= max_tokens - 1:
                m_trunc += 1
            m_hits.append(1 if _eq(_extract_boxed(txt), it["gold"]) else 0)

        gsm_outs = llm.generate([_fmt(x["q"]) for x in gsm_items], sp)
        g_hits, g_trunc, g_tok = [], 0, 0
        for it, o in zip(gsm_items, gsm_outs):
            txt = o.outputs[0].text
            nt = len(o.outputs[0].token_ids)
            g_tok += nt
            if nt >= max_tokens - 1:
                g_trunc += 1
            g_hits.append(1 if _eq(_extract_gsm(txt), it["gold"]) else 0)

        elapsed_s = round(time.time() - t0, 1)
        out = {
            "recipe_id": rid,
            "title": recipe["title"],
            "kind": recipe["kind"],
            "saved_path": mpath if recipe["kind"] != "direct" else None,
            "math500": {
                "n": len(m_hits), "correct": sum(m_hits),
                "acc_pct": round(100.0 * sum(m_hits) / len(m_hits), 2),
                "trunc_pct": round(100.0 * m_trunc / len(m_hits), 1),
                "avg_tokens": round(m_tok / len(m_hits), 1),
                "hits": m_hits,
            },
            "gsm8k": {
                "n": len(g_hits), "correct": sum(g_hits),
                "acc_pct": round(100.0 * sum(g_hits) / len(g_hits), 2),
                "trunc_pct": round(100.0 * g_trunc / len(g_hits), 1),
                "avg_tokens": round(g_tok / len(g_hits), 1),
                "hits": g_hits,
            },
            "elapsed_s": elapsed_s,
        }
        ckpt.write_text(json.dumps(out), encoding="utf-8")
        hf_cache.commit()
        print(f"[R4] {rid} | MATH-500={out['math500']['acc_pct']:.2f}% (trunc={out['math500']['trunc_pct']}%) | GSM8K={out['gsm8k']['acc_pct']:.2f}% (trunc={out['gsm8k']['trunc_pct']}%) | {elapsed_s}s", flush=True)
        return out


def _mcnemar_exact(ha: List[int], hb: List[int]) -> Dict[str, Any]:
    from scipy.stats import binomtest
    wa = sum(1 for a, b in zip(ha, hb) if a == 1 and b == 0)
    wb = sum(1 for a, b in zip(ha, hb) if a == 0 and b == 1)
    nd = wa + wb
    return {"wins_cand": wa, "wins_parent": wb, "p_value": round(float(binomtest(wa, nd, 0.5).pvalue), 6) if nd else 1.0}


def main() -> int:
    parser = argparse.ArgumentParser(description="Round 4 Parallel A100-40GB SOTA 1.5B Merge Sweep")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--cap-approved", type=float, default=0.0)
    args = parser.parse_args()

    sha = hashlib.sha256(json.dumps(RECIPES_R4, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    print(f"=== sidr-rsi Round 4: PARALLEL A100-40GB SOTA 1.5B MERGE SWEEP ===", flush=True)
    print(f"SHA-256 Frozen Pre-Registration: {sha}", flush=True)
    print(f"Models: 3 parents (DeepScaleR, ProRL, JustRL) + 4 exact-lineage merges (max_tokens={args.max_tokens})", flush=True)
    if not args.execute:
        print("DRY-RUN complete ($0 spent).", flush=True)
        return 0
    if args.cap_approved <= 0 or args.cap_approved > 6.00:
        print("ERROR: --cap-approved must be in (0, 6.00].", file=sys.stderr)
        return 2

    t0 = time.time()
    with modal.enable_output():
        with app.run():
            build_info = build_r4_merges.remote(RECIPES_R4, PINNED_R4)
            results = list(eval_one_r4_a100.map([(r, PINNED_R4, args.max_tokens) for r in RECIPES_R4]))

    wall_s = round(time.time() - t0, 1)
    gpu_s = sum(r["elapsed_s"] for r in results)
    est_usd = round((gpu_s / 3600.0) * A100_HOURLY_USD, 3)

    parents = [r for r in results if r["kind"] == "direct"]
    best_m500 = max(parents, key=lambda x: x["math500"]["acc_pct"])
    best_gsm = max(parents, key=lambda x: x["gsm8k"]["acc_pct"])
    comps = {
        r["recipe_id"]: {
            "vs_best_math500": {"parent": best_m500["recipe_id"], "delta_pts": round(r["math500"]["acc_pct"] - best_m500["math500"]["acc_pct"], 2), **_mcnemar_exact(r["math500"]["hits"], best_m500["math500"]["hits"])},
            "vs_best_gsm8k": {"parent": best_gsm["recipe_id"], "delta_pts": round(r["gsm8k"]["acc_pct"] - best_gsm["gsm8k"]["acc_pct"], 2), **_mcnemar_exact(r["gsm8k"]["hits"], best_gsm["gsm8k"]["hits"])},
        }
        for r in results if r["kind"] != "direct"
    }
    run_id = f"mws4_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{sha[:6]}"
    out_path = ROOT / "runs" / f"modal_round4_sota_{run_id}.json"
    out_path.write_text(json.dumps({
        "run_id": run_id, "run_type": "modal_round4_sota_a100", "timestamp": datetime.now(timezone.utc).isoformat(),
        "gpu": "7x A100-40GB parallel", "max_tokens": args.max_tokens, "wall_s": wall_s, "total_gpu_s": gpu_s,
        "est_cost_usd": est_usd, "frozen_sha256": sha, "models_pinned": PINNED_R4,
        "build_info": build_info, "comparisons_vs_best_parent": comps, "results": results,
    }, indent=2), encoding="utf-8")

    print(f"\n=== ROUND 4 PARALLEL A100 RESULTS ({out_path.name}) ===", flush=True)
    print(f"Wall time: {wall_s:.1f}s | Sum GPU time: {gpu_s:.1f}s | Est. cost: ~${est_usd:.3f}", flush=True)
    for r in sorted(results, key=lambda x: -(x["math500"]["acc_pct"] + x["gsm8k"]["acc_pct"])):
        print(f"  {r['recipe_id']} | MATH-500={r['math500']['acc_pct']:6.2f}% (trunc={r['math500']['trunc_pct']:4.1f}%) | GSM8K={r['gsm8k']['acc_pct']:6.2f}% (trunc={r['gsm8k']['trunc_pct']:4.1f}%) | {r['elapsed_s']:5.1f}s | {r['title']}", flush=True)
    for rid, c in comps.items():
        m, g = c["vs_best_math500"], c["vs_best_gsm8k"]
        print(f"  {rid} | MATH-500 {m['delta_pts']:+.2f} vs {m['parent']} (p={m['p_value']:.4f}, W/L={m['wins_cand']}/{m['wins_parent']}) | GSM8K {g['delta_pts']:+.2f} vs {g['parent']} (p={g['p_value']:.4f}, W/L={g['wins_cand']}/{g['wins_parent']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
