"""Round 8: Family B SOTA 1.5B Interpolation Sweep (OpenMath-Nemotron-1.5B <-> JustRL-Nemotron-1.5B).

Completely independent 1.5B family (tie=True, eos=151645, vocab=151936!):
  - Parent: nvidia/OpenMath-Nemotron-1.5B @ 59280da0e5
  - Child:  hbx/JustRL-Nemotron-1.5B      @ 9c904d05e6 (published 94.15% MATH-500 @ 32K!)

Sweeps alpha in {0.0, 0.25, 0.50, 0.75, 1.0} (W = (1-a)*OpenMath + a*JustRL)
across 5 PARALLEL A100-40GB GPUs on FULL `MATH-500` (n=500, 16K, temp=0.6, top_p=0.95, seed=42)
— mapping the accuracy vs thinking-token Pareto curve!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent

PINNED_R8 = {
    "openmath": {"repo_id": "nvidia/OpenMath-Nemotron-1.5B", "revision": "59280da0e5"},
    "justrl_nem": {"repo_id": "hbx/JustRL-Nemotron-1.5B", "revision": "9c904d05e6"},
}
ALPHAS = [0.0, 0.25, 0.50, 0.75, 1.0]

try:
    import modal
except ImportError:
    modal = None

A100_HOURLY_USD = 2.10

if modal is not None:
    app = modal.App("sidr-rsi-round8-familyB-a100")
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
            "sympy>=1.13",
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
    def build_r8_blends(pinned: Dict[str, Dict[str, str]], alphas: List[float]) -> Dict[str, Any]:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hf_cache.reload()
        sds = {}
        shell = None
        for k, spec in pinned.items():
            print(f"[R8-BUILD] Loading {k}: {spec['repo_id']}@{spec['revision']}", flush=True)
            try:
                m = AutoModelForCausalLM.from_pretrained(spec["repo_id"], revision=spec["revision"], dtype=torch.bfloat16)
            except TypeError:
                m = AutoModelForCausalLM.from_pretrained(spec["repo_id"], revision=spec["revision"], torch_dtype=torch.bfloat16)
            sds[k] = {n: t.clone() for n, t in m.state_dict().items()}
            print(f"[R8-BUILD]   {k}: keys={len(sds[k])}", flush=True)
            if k == "openmath":
                shell = m
            else:
                del m
        tok = AutoTokenizer.from_pretrained(pinned["openmath"]["repo_id"], revision=pinned["openmath"]["revision"])

        sq_d, sq_b = 0.0, 0.0
        for n, wa in sds["openmath"].items():
            if wa.is_floating_point() and n in sds["justrl_nem"]:
                af = wa.float()
                df = sds["justrl_nem"][n].float() - af
                sq_d += float((df * df).sum().item())
                sq_b += float((af * af).sum().item())
        parent_delta = round(math.sqrt(sq_d / max(sq_b, 1e-12)), 4)
        print(f"[R8-BUILD] REAL DELTA (OpenMath -> JustRL-Nemotron): {parent_delta}", flush=True)

        root = Path("/cache/r8_merged")
        root.mkdir(parents=True, exist_ok=True)
        for a in alphas:
            if a in (0.0, 1.0):
                continue
            tag = f"a{int(round(a*100)):03d}"
            od = root / tag
            if (od / "config.json").is_file():
                continue
            if od.exists():
                shutil.rmtree(od)
            od.mkdir(parents=True, exist_ok=True)
            new_sd = {}
            for n, wa in sds["openmath"].items():
                if not wa.is_floating_point():
                    new_sd[n] = wa
                    continue
                new_sd[n] = ((1.0 - a) * wa.float() + a * sds["justrl_nem"][n].float()).to(torch.bfloat16)
            shell.load_state_dict(new_sd, strict=False)
            shell.save_pretrained(str(od), safe_serialization=True)
            tok.save_pretrained(str(od))
            print(f"[R8-BUILD] Saved {tag} (alpha={a})", flush=True)
            del new_sd
        hf_cache.commit()
        return {"parent_delta": parent_delta}

    @app.function(
        image=image,
        gpu="A100-40GB",
        timeout=2400,
        volumes={"/cache": hf_cache},
        env={"HF_HOME": "/cache/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    )
    def eval_r8_a100(args_tuple: tuple) -> Dict[str, Any]:
        alpha, pinned = args_tuple
        from datasets import load_dataset
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tag = f"a{int(round(alpha*100)):03d}"
        res_dir = Path("/cache/r8_results")
        res_dir.mkdir(parents=True, exist_ok=True)
        ckpt = res_dir / f"{tag}.json"
        if ckpt.is_file():
            return json.loads(ckpt.read_text(encoding="utf-8"))

        hf_cache.reload()
        t0 = time.time()
        if alpha == 0.0:
            mpath, mrev = pinned["openmath"]["repo_id"], pinned["openmath"]["revision"]
        elif alpha == 1.0:
            mpath, mrev = pinned["justrl_nem"]["repo_id"], pinned["justrl_nem"]["revision"]
        else:
            mpath, mrev = f"/cache/r8_merged/{tag}", None

        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        items = [{"idx": i, "q": r["problem"], "gold": str(r["answer"]).strip()} for i, r in enumerate(ds)]
        tok = AutoTokenizer.from_pretrained(mpath, revision=mrev)

        def _fmt(q: str) -> str:
            msgs = [{"role": "user", "content": f"{q}\nPlease reason step by step, and put your final answer within \\boxed{{}}."}]
            try:
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                return f"<|im_start|>user\n{q}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n<|im_start|>assistant\n"

        def _extract_boxed(text: str) -> Optional[str]:
            idx = text.rfind("\\boxed{")
            if idx == -1: return None
            i, depth, out = idx + 7, 1, []
            while i < len(text) and depth > 0:
                ch = text[i]
                if ch == "{": depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0: break
                out.append(ch); i += 1
            return "".join(out).strip() if depth == 0 else None

        def _norm(s: Optional[str]) -> str:
            if not s: return ""
            return s.strip().replace("$","").replace(",","").replace(" ","").replace("\\left","").replace("\\right","").replace("\\dfrac","\\frac").replace("\\tfrac","\\frac").rstrip(".")

        def _eq(pred: Optional[str], gold: str) -> bool:
            if pred is None: return False
            a, b = _norm(pred), _norm(gold)
            if a == b: return True
            try: return abs(float(a) - float(b)) < 1e-4
            except ValueError: pass
            try:
                import sympy as sp
                from sympy.parsing.latex import parse_latex
                return bool(sp.simplify(parse_latex(pred.strip()) - parse_latex(gold.strip())) == 0)
            except Exception:
                return False

        llm = LLM(model=mpath, revision=mrev, dtype="bfloat16", max_model_len=17408, gpu_memory_utilization=0.92)
        sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=16384, seed=42)
        outs = llm.generate([_fmt(x["q"]) for x in items], sp)

        hits, trunc, toks = [], 0, 0
        for it, o in zip(items, outs):
            nt = len(o.outputs[0].token_ids); toks += nt
            if nt >= 16383: trunc += 1
            hits.append(1 if _eq(_extract_boxed(o.outputs[0].text), it["gold"]) else 0)

        el = round(time.time() - t0, 1)
        out = {
            "tag": tag, "alpha": alpha, "n": len(hits), "correct": sum(hits),
            "acc_pct": round(100.0 * sum(hits) / len(hits), 2),
            "trunc_pct": round(100.0 * trunc / len(hits), 1),
            "avg_tokens": round(toks / len(hits), 1),
            "elapsed_s": el, "hits": hits,
            "saved_path": mpath if alpha not in (0.0, 1.0) else None,
        }
        ckpt.write_text(json.dumps(out), encoding="utf-8")
        hf_cache.commit()
        print(f"[R8] alpha={alpha:.2f} | MATH-500={out['acc_pct']:.2f}% ({out['correct']}/500) | trunc={out['trunc_pct']}% | tok={out['avg_tokens']:.0f} | {el}s", flush=True)
        return out


def _mcnemar(ha: List[int], hb: List[int]) -> Dict[str, Any]:
    from scipy.stats import binomtest
    w = sum(1 for a, b in zip(ha, hb) if a == 1 and b == 0)
    l = sum(1 for a, b in zip(ha, hb) if a == 0 and b == 1)
    nd = w + l
    return {"wins": w, "losses": l, "p_value": round(float(binomtest(w, nd, 0.5).pvalue), 6) if nd else 1.0}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--cap-approved", type=float, default=0.0)
    args = parser.parse_args()
    if not args.execute:
        print("DRY-RUN complete ($0 spent).")
        return 0
    if args.cap_approved <= 0 or args.cap_approved > 6.00:
        print("ERROR: --cap-approved must be in (0, 6.00].", file=sys.stderr)
        return 2

    t0 = time.time()
    with modal.enable_output():
        with app.run():
            binfo = build_r8_blends.remote(PINNED_R8, ALPHAS)
            results = list(eval_r8_a100.map([(a, PINNED_R8) for a in ALPHAS]))

    wall_s = round(time.time() - t0, 1)
    gpu_s = sum(r["elapsed_s"] for r in results)
    est_usd = round((gpu_s / 3600.0) * A100_HOURLY_USD, 3)
    parents = [r for r in results if r["alpha"] in (0.0, 1.0)]
    best_p = max(parents, key=lambda x: x["acc_pct"])
    comps = {
        r["tag"]: {"delta_pts": round(r["acc_pct"] - best_p["acc_pct"], 2), **_mcnemar(r["hits"], best_p["hits"])}
        for r in results if r["alpha"] not in (0.0, 1.0)
    }
    rid = f"r8fb_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    out_path = ROOT / "runs" / f"modal_round8_familyB_{rid}.json"
    out_path.write_text(json.dumps({
        "run_id": rid, "run_type": "modal_round8_familyB", "timestamp": datetime.now(timezone.utc).isoformat(),
        "models_pinned": PINNED_R8, "build_info": binfo, "wall_s": wall_s, "total_gpu_s": gpu_s,
        "est_cost_usd": est_usd, "best_parent": best_p["tag"], "comparisons_vs_best_parent": comps, "results": results,
    }, indent=2), encoding="utf-8")

    print(f"\n=== ROUND 8 FAMILY B (OpenMath <-> JustRL-Nemotron 1.5B, 16K MATH-500) ({out_path.name}) ===", flush=True)
    print(f"Parent delta: {binfo['parent_delta']} | Wall: {wall_s}s | Est. cost: ~${est_usd:.3f}", flush=True)
    for r in sorted(results, key=lambda x: -x["acc_pct"]):
        c = comps.get(r["tag"])
        ex = f" | {c['delta_pts']:+.2f} vs {best_p['tag']} (p={c['p_value']:.4f}, W/L={c['wins']}/{c['losses']})" if c else " | PARENT"
        print(f"  alpha={r['alpha']:.2f} | MATH-500={r['acc_pct']:6.2f}% ({r['correct']}/500) | trunc={r['trunc_pct']:4.1f}% | tok={r['avg_tokens']:5.0f} | {r['elapsed_s']:5.1f}s{ex}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
