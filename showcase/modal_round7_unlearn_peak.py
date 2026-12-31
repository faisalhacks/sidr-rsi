"""Round 7: Pushing Paired Failure-Unlearning to Peak Lambda + ResRL-Inspired Orthogonal Projection!

Reuses Round 6's cached `170` strictly paired GSM8K TRAIN traces (zero test leak!).
Tests the peak of the curve discovered in Round 6 (U-04 lambda=0.60 was STILL climbing!):
  - U7-00: Base `R4-M1` (`sidr-math-1.5b-soup`)
  - U7-01: Paired `W - 0.60*(bad - good)` (repro check!)
  - U7-02: Paired `W - 1.20*(bad - good)`
  - U7-03: Paired `W - 2.00*(bad - good)`
  - U7-04: Paired `W - 3.50*(bad - good)`
  - U7-P1: ResRL-inspired Orthogonal Projection: `W - 1.50 * bad_perp_good`
           (removes ONLY the component of Delta_bad orthogonal to Delta_good — zero shared math erased!)
  - U7-P2: ResRL-inspired `W + 0.60*good - 1.50 * bad_perp_good`

Evaluates ALL 7 in PARALLEL across A100-40GB GPUs on:
  1. FULL `openai/gsm8k` test (n=1,319, max_tokens=4096, greedy)
  2. FULL `HuggingFaceH4/MATH-500` test (n=500, max_tokens=16384, temp=0.6, top_p=0.95, seed=42)
     -> Checks whether math unlearning generalizes OOD from GSM8K train to competition MATH-500!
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

VARIANTS_R7: List[Dict[str, Any]] = [
    {"id": "U7-00", "title": "Base: R4-M1 (sidr-math-1.5b-soup)", "mode": "base", "lg": 0.0, "lb": 0.0},
    {"id": "U7-01", "title": "Paired Unlearn (lambda=0.60)", "mode": "paired", "lg": 0.60, "lb": -0.60},
    {"id": "U7-02", "title": "Paired Unlearn (lambda=1.20)", "mode": "paired", "lg": 1.20, "lb": -1.20},
    {"id": "U7-03", "title": "Paired Unlearn (lambda=2.00)", "mode": "paired", "lg": 2.00, "lb": -2.00},
    {"id": "U7-04", "title": "Paired Unlearn (lambda=3.50)", "mode": "paired", "lg": 3.50, "lb": -3.50},
    {"id": "U7-P1", "title": "Ortho-Proj Only (W - 1.50*bad_perp_good)", "mode": "ortho", "lg": 0.0, "lb": -1.50},
    {"id": "U7-P2", "title": "Ortho-Proj + Good (W + 0.60*good - 1.50*bad_perp_good)", "mode": "ortho", "lg": 0.60, "lb": -1.50},
]

try:
    import modal
except ImportError:
    modal = None

A100_HOURLY_USD = 2.10

if modal is not None:
    app = modal.App("sidr-rsi-round7-unlearn-peak")
    hf_cache = modal.Volume.from_name("sidr-rsi-hf-cache", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_pip_install(
            "vllm>=0.6.4",
            "transformers>=4.46",
            "peft>=0.13",
            "datasets>=3.0",
            "safetensors>=0.4",
            "scipy>=1.11",
            "numpy>=1.26",
            "sympy>=1.13",
        )
    )

    @app.function(
        image=image,
        gpu="A100-40GB",
        timeout=1800,
        volumes={"/cache": hf_cache},
        env={"HF_HOME": "/cache/hf"},
    )
    def build_r7_variants(variants: List[Dict[str, Any]], lora_steps: int = 40, lr: float = 1e-4) -> Dict[str, Any]:
        import gc
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hf_cache.reload()
        base_dir = "/cache/r4_merged/R4-M1"
        pairs_path = Path("/cache/r6_unlearn/harvest_pairs_n500.json")
        if not pairs_path.is_file():
            raise FileNotFoundError(f"Missing cached Round 6 pairs at {pairs_path}")
        harvest = json.loads(pairs_path.read_text(encoding="utf-8"))
        tok = AutoTokenizer.from_pretrained(base_dir)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        def _fit(examples, label):
            print(f"[R7-BUILD] Fitting rank-8 LoRA {label} ({len(examples)} pairs, {lora_steps} steps)", flush=True)
            m = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16).to("cuda")
            pm = get_peft_model(
                m,
                LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                           task_type="CAUSAL_LM"),
            )
            pm.train()
            opt = torch.optim.AdamW(pm.parameters(), lr=lr, weight_decay=0.01)
            for step in range(lora_steps):
                ex = examples[step % len(examples)]
                p_ids = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
                c_ids = tok(ex["completion"], add_special_tokens=False)["input_ids"][: 1280 - len(p_ids) - 1]
                if len(c_ids) < 5:
                    continue
                inp = torch.tensor([p_ids + c_ids + [tok.eos_token_id]], dtype=torch.long, device="cuda")
                lbl = torch.tensor(([-100] * len(p_ids)) + c_ids + [tok.eos_token_id], dtype=torch.long, device="cuda")
                opt.zero_grad()
                pm(input_ids=inp, labels=lbl).loss.backward()
                torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
                opt.step()
            merged = pm.merge_and_unload().cpu().state_dict()
            base_cpu = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16).state_dict()
            d = {}
            for k, bw in base_cpu.items():
                if bw.is_floating_point():
                    df = merged[k].float() - bw.float()
                    if df.abs().max().item() > 0:
                        d[k] = df.to(torch.float32)
            del pm, merged, m, base_cpu, opt
            gc.collect()
            torch.cuda.empty_cache()
            return d

        dg = _fit(harvest["good"], "delta_good")
        db = _fit(harvest["bad"], "delta_bad")

        # Measure cosine similarity between delta_good and delta_bad!
        dot_gb, ng2, nb2 = 0.0, 0.0, 0.0
        bad_perp: Dict[str, torch.Tensor] = {}
        for k in db:
            if k in dg:
                g, b = dg[k], db[k]
                dot_gb += float((g * b).sum().item())
                ng2 += float((g * g).sum().item())
                nb2 += float((b * b).sum().item())
        cos_gb = dot_gb / max(math.sqrt(ng2 * nb2), 1e-12)
        proj_coeff = dot_gb / max(ng2, 1e-12)
        for k, b in db.items():
            bad_perp[k] = b - (proj_coeff * dg[k] if k in dg else 0.0)
        print(f"[R7-BUILD] REAL COSINE(delta_good, delta_bad) = {cos_gb:.4f} | proj_coeff = {proj_coeff:.4f}", flush=True)

        out_root = Path("/cache/r7_merged")
        out_root.mkdir(parents=True, exist_ok=True)
        base_cpu = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16)
        base_sd = {k: v.clone() for k, v in base_cpu.state_dict().items()}
        norms = {"U7-00": 0.0}
        for v in variants:
            if v["mode"] == "base":
                continue
            od = out_root / v["id"]
            if od.exists():
                shutil.rmtree(od)
            od.mkdir(parents=True, exist_ok=True)
            new_sd = {}
            sq_d, sq_b = 0.0, 0.0
            for k, bw in base_sd.items():
                if not bw.is_floating_point():
                    new_sd[k] = bw
                    continue
                bf = bw.float()
                out = bf
                if v["lg"] != 0.0 and k in dg:
                    out = out + v["lg"] * dg[k]
                if v["lb"] != 0.0:
                    vec = bad_perp.get(k) if v["mode"] == "ortho" else db.get(k)
                    if vec is not None:
                        out = out + v["lb"] * vec
                df = out - bf
                sq_d += float((df * df).sum().item())
                sq_b += float((bf * bf).sum().item())
                new_sd[k] = out.to(torch.bfloat16)
            base_cpu.load_state_dict(new_sd, strict=False)
            base_cpu.save_pretrained(str(od), safe_serialization=True)
            tok.save_pretrained(str(od))
            norms[v["id"]] = round(math.sqrt(sq_d / max(sq_b, 1e-12)), 5)
            print(f"[R7-BUILD] Saved {v['id']} | norm_shift={norms[v['id']]:.5f}", flush=True)
            del new_sd
        hf_cache.commit()
        return {"cosine_good_bad": round(cos_gb, 4), "proj_coeff": round(proj_coeff, 4), "norms": norms}

    @app.function(
        image=image,
        gpu="A100-40GB",
        timeout=2400,
        volumes={"/cache": hf_cache},
        env={"HF_HOME": "/cache/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    )
    def eval_r7_a100(args_tuple: tuple) -> Dict[str, Any]:
        v, norm_shift = args_tuple
        from datasets import load_dataset
        from vllm import LLM, SamplingParams

        vid = v["id"]
        res_dir = Path("/cache/r7_results")
        res_dir.mkdir(parents=True, exist_ok=True)
        ckpt = res_dir / f"{vid}.json"
        if ckpt.is_file():
            return json.loads(ckpt.read_text(encoding="utf-8"))

        hf_cache.reload()
        t0 = time.time()
        mpath = "/cache/r4_merged/R4-M1" if v["mode"] == "base" else f"/cache/r7_merged/{vid}"

        gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
        gsm_items = [{"idx": i, "q": r["question"], "gold": re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", r["answer"]).group(1).replace(",", "")}
                     for i, r in enumerate(gsm_ds) if re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", r["answer"])]
        m500_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        m500_items = [{"idx": i, "q": r["problem"], "gold": str(r["answer"]).strip()} for i, r in enumerate(m500_ds)]

        def _fmt(q: str) -> str:
            return f"<｜User｜>{q}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<｜Assistant｜><think>\n"

        def _extract_boxed(text: str) -> Optional[str]:
            idx = text.rfind("\\boxed{")
            if idx == -1:
                return None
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

        def _extract_gsm(text: str) -> Optional[str]:
            bx = _extract_boxed(text)
            if bx:
                ms = re.findall(r"-?\d[\d,]*(?:\.\d+)?", bx)
                if ms: return ms[-1].replace(",", "")
            ms = re.findall(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
            if ms: return ms[-1].replace(",", "")
            ms = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
            return ms[-1].replace(",", "") if ms else None

        llm = LLM(model=mpath, dtype="bfloat16", max_model_len=17408, gpu_memory_utilization=0.92)

        gsm_outs = llm.generate([_fmt(x["q"]) for x in gsm_items], SamplingParams(temperature=0.0, max_tokens=4096))
        g_hits, g_tr, g_tok = [], 0, 0
        for it, o in zip(gsm_items, gsm_outs):
            nt = len(o.outputs[0].token_ids); g_tok += nt
            if nt >= 4095: g_tr += 1
            g_hits.append(1 if _eq(_extract_gsm(o.outputs[0].text), it["gold"]) else 0)

        m_outs = llm.generate([_fmt(x["q"]) for x in m500_items], SamplingParams(temperature=0.6, top_p=0.95, max_tokens=16384, seed=42))
        m_hits, m_tr, m_tok = [], 0, 0
        for it, o in zip(m500_items, m_outs):
            nt = len(o.outputs[0].token_ids); m_tok += nt
            if nt >= 16383: m_tr += 1
            m_hits.append(1 if _eq(_extract_boxed(o.outputs[0].text), it["gold"]) else 0)

        el = round(time.time() - t0, 1)
        out = {
            "id": vid, "title": v["title"], "mode": v["mode"], "norm_shift": norm_shift,
            "gsm8k": {"n": len(g_hits), "correct": sum(g_hits), "acc_pct": round(100*sum(g_hits)/len(g_hits), 2), "trunc_pct": round(100*g_tr/len(g_hits), 1), "avg_tokens": round(g_tok/len(g_hits), 1), "hits": g_hits},
            "math500": {"n": len(m_hits), "correct": sum(m_hits), "acc_pct": round(100*sum(m_hits)/len(m_hits), 2), "trunc_pct": round(100*m_tr/len(m_hits), 1), "avg_tokens": round(m_tok/len(m_hits), 1), "hits": m_hits},
            "elapsed_s": el,
        }
        ckpt.write_text(json.dumps(out), encoding="utf-8")
        hf_cache.commit()
        print(f"[R7] {vid} | GSM8K={out['gsm8k']['acc_pct']:.2f}% (tr={out['gsm8k']['trunc_pct']}%, tok={out['gsm8k']['avg_tokens']:.0f}) | MATH-500={out['math500']['acc_pct']:.2f}% (tr={out['math500']['trunc_pct']}%, tok={out['math500']['avg_tokens']:.0f}) | {el}s", flush=True)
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
    if args.cap_approved <= 0 or args.cap_approved > 8.00:
        print("ERROR: --cap-approved must be in (0, 8.00].", file=sys.stderr)
        return 2

    t0 = time.time()
    with modal.enable_output():
        with app.run():
            binfo = build_r7_variants.remote(VARIANTS_R7)
            results = list(eval_r7_a100.map([(v, binfo["norms"][v["id"]]) for v in VARIANTS_R7]))

    wall_s = round(time.time() - t0, 1)
    gpu_s = sum(r["elapsed_s"] for r in results)
    est_usd = round((gpu_s / 3600.0) * A100_HOURLY_USD, 3)
    base = next(r for r in results if r["id"] == "U7-00")
    comps = {
        r["id"]: {
            "gsm8k": {"delta": round(r["gsm8k"]["acc_pct"] - base["gsm8k"]["acc_pct"], 2), **_mcnemar(r["gsm8k"]["hits"], base["gsm8k"]["hits"])},
            "math500": {"delta": round(r["math500"]["acc_pct"] - base["math500"]["acc_pct"], 2), **_mcnemar(r["math500"]["hits"], base["math500"]["hits"])},
        }
        for r in results if r["id"] != "U7-00"
    }
    rid = f"r7up_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    out_path = ROOT / "runs" / f"modal_round7_unlearn_peak_{rid}.json"
    out_path.write_text(json.dumps({
        "run_id": rid, "run_type": "modal_round7_unlearn_peak", "timestamp": datetime.now(timezone.utc).isoformat(),
        "build_info": binfo, "wall_s": wall_s, "total_gpu_s": gpu_s, "est_cost_usd": est_usd,
        "comparisons_vs_r4m1": comps, "results": results,
    }, indent=2), encoding="utf-8")

    print(f"\n=== ROUND 7 PEAK UNLEARNING + ORTHO PROJECTION ({out_path.name}) ===", flush=True)
    print(f"COSINE(delta_good, delta_bad) = {binfo['cosine_good_bad']} | Wall: {wall_s}s | Est. cost: ~${est_usd:.3f}", flush=True)
    for r in sorted(results, key=lambda x: -(x["gsm8k"]["acc_pct"] + x["math500"]["acc_pct"])):
        c = comps.get(r["id"])
        ex = f" | G {c['gsm8k']['delta']:+.2f} (p={c['gsm8k']['p_value']:.4f}) | M {c['math500']['delta']:+.2f} (p={c['math500']['p_value']:.4f})" if c else " | BASE"
        print(f"  {r['id']} | GSM8K={r['gsm8k']['acc_pct']:6.2f}% (tr={r['gsm8k']['trunc_pct']:4.1f}%, tok={r['gsm8k']['avg_tokens']:4.0f}) | MATH-500={r['math500']['acc_pct']:6.2f}% (tr={r['math500']['trunc_pct']:4.1f}%, tok={r['math500']['avg_tokens']:5.0f}) | shift={r['norm_shift']:.5f}{ex} | {r['title']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
