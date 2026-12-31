"""Round 2 Real Modal L4 Weight-Edit Showcase for sidr-rsi.

Fixes ALL 3 real bugs discovered in Round 1 (modal_weight_showcase_mws_20261230_175333_4b12f4.json):
  1. True parent lineage: anchors on `Qwen/Qwen2.5-Math-1.5B` (4a83ca6e45), NOT `Qwen2.5-1.5B`.
  2. Explicit `tie_word_embeddings` / `lm_head.weight` alignment (`tie=True` 338 keys vs
     `R1-Distill` `tie=False` 339 keys!) + per-recipe real tensor-norm reporting.
  3. Standalone ceilings (`math_instruct`, `r1_distill`) + truncation tracking (`hit_max_tokens_pct`)
     + gentle norm-controlled merges (`s=0.3`, `t=0.25`, convex `[0.7, 0.3]`) + Round 1's broken
     wrong-parent TIES reproduced as pruned dead-end control (`R2-D1`).

Usage:
  python showcase/modal_weight_round2.py                # dry-run ($0)
  python showcase/modal_weight_round2.py --execute --cap-approved 2.00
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
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent

PINNED_MODELS_R2: Dict[str, Dict[str, Any]] = {
    "wrong_base": {
        "repo_id": "Qwen/Qwen2.5-1.5B",
        "revision": "8faed761d4",
        "tie_word_embeddings": True,
        "eos_token_id": 151643,
    },
    "true_parent": {
        "repo_id": "Qwen/Qwen2.5-Math-1.5B",
        "revision": "4a83ca6e45",
        "tie_word_embeddings": True,
        "eos_token_id": 151643,
    },
    "math_instruct": {
        "repo_id": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "revision": "aafeb0fc6f",
        "tie_word_embeddings": True,
        "eos_token_id": 151645,
    },
    "r1_distill": {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "revision": "ad9f0ae086",
        "tie_word_embeddings": False,
        "eos_token_id": 151643,
    },
}

RECIPES_R2: List[Dict[str, Any]] = [
    {
        "recipe_id": "R2-01",
        "title": "Ceiling: Qwen2.5-Math-1.5B-Instruct (standalone)",
        "operator": "direct",
        "base_key": "true_parent",
        "source_keys": ["math_instruct"],
        "params": {},
        "sidr_status": "ceiling",
        "sidr_predicted_rank": 1,
        "sidr_predicted_score": 8.60,
        "use_tok_key": "math_instruct",
    },
    {
        "recipe_id": "R2-02",
        "title": "Ceiling: DeepSeek-R1-Distill-Qwen-1.5B (standalone, tie=False native)",
        "operator": "direct",
        "base_key": "true_parent",
        "source_keys": ["r1_distill"],
        "params": {"native_untied": True},
        "sidr_status": "ceiling",
        "sidr_predicted_rank": 2,
        "sidr_predicted_score": 8.20,
        "use_tok_key": "r1_distill",
    },
    {
        "recipe_id": "R2-03",
        "title": "True Parent Baseline: Qwen2.5-Math-1.5B",
        "operator": "baseline",
        "base_key": "true_parent",
        "source_keys": [],
        "params": {},
        "sidr_status": "baseline",
        "sidr_predicted_rank": 6,
        "sidr_predicted_score": 5.00,
        "use_tok_key": "true_parent",
    },
    {
        "recipe_id": "R2-04",
        "title": "Survivor #1: Aligned SLERP (Math-Instruct <-> R1-Distill, t=0.25)",
        "operator": "slerp",
        "base_key": "true_parent",
        "source_keys": ["math_instruct", "r1_distill"],
        "params": {"t": 0.25, "align_lm_head": True},
        "sidr_status": "survivor",
        "sidr_predicted_rank": 3,
        "sidr_predicted_score": 7.90,
        "use_tok_key": "math_instruct",
    },
    {
        "recipe_id": "R2-05",
        "title": "Survivor #2: True-Parent Convex Task Arithmetic (0.7*Math + 0.3*R1)",
        "operator": "task_arithmetic",
        "base_key": "true_parent",
        "source_keys": ["math_instruct", "r1_distill"],
        "params": {"scales": [0.7, 0.3], "align_lm_head": True},
        "sidr_status": "survivor",
        "sidr_predicted_rank": 4,
        "sidr_predicted_score": 7.70,
        "use_tok_key": "math_instruct",
    },
    {
        "recipe_id": "R2-06",
        "title": "Survivor #3: True-Parent Gentle TIES (d=0.5, s=0.35)",
        "operator": "ties",
        "base_key": "true_parent",
        "source_keys": ["math_instruct", "r1_distill"],
        "params": {"density": 0.5, "scale": 0.35, "align_lm_head": True},
        "sidr_status": "survivor",
        "sidr_predicted_rank": 5,
        "sidr_predicted_score": 7.30,
        "use_tok_key": "math_instruct",
    },
    {
        "recipe_id": "R2-D1",
        "title": "[PRUNED CONTROL] Wrong-Parent TIES (Qwen2.5-1.5B, d=0.5, s=0.6, unaligned)",
        "operator": "ties",
        "base_key": "wrong_base",
        "source_keys": ["math_instruct", "r1_distill"],
        "params": {"density": 0.5, "scale": 0.6, "align_lm_head": False},
        "sidr_status": "pruned_dead_end",
        "sidr_predicted_rank": 7,
        "sidr_predicted_score": 1.50,
        "use_tok_key": "math_instruct",
    },
]

try:
    import modal
except ImportError:
    modal = None

GPU_HOURLY_USD = {"L4": 0.80, "A10G": 1.10}
MAX_ALLOWED_CAP_USD = 5.00

if modal is not None:
    app = modal.App("sidr-rsi-weight-round2")
    hf_cache = modal.Volume.from_name("sidr-rsi-hf-cache", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_pip_install(
            "torch>=2.4",
            "transformers>=4.46",
            "accelerate>=1.0",
            "datasets>=3.0",
            "safetensors>=0.4",
            "scipy>=1.11",
            "numpy>=1.26",
        )
    )

    @app.function(
        image=image,
        gpu="L4",
        timeout=2400,
        volumes={"/cache": hf_cache},
        env={"HF_HOME": "/cache/hf"},
    )
    def run_round2_remote(
        recipes_payload: List[Dict[str, Any]],
        pinned_models: Dict[str, Dict[str, Any]],
        n_items: int = 100,
        max_new_tokens: int = 512,
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        import torch
        from datasets import load_dataset
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        t0 = time.time()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[R2] device={device} cuda={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)

        def _load_model(repo_id: str, revision: str, device_map: str):
            try:
                return AutoModelForCausalLM.from_pretrained(repo_id, revision=revision, dtype=torch.bfloat16, device_map=device_map)
            except TypeError:
                return AutoModelForCausalLM.from_pretrained(repo_id, revision=revision, torch_dtype=torch.bfloat16, device_map=device_map)

        # 1. Config + tie_word_embeddings audit
        configs = {}
        for key, spec in pinned_models.items():
            cfg = AutoConfig.from_pretrained(spec["repo_id"], revision=spec["revision"])
            configs[key] = {
                "hidden_size": getattr(cfg, "hidden_size", None),
                "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
                "vocab_size": getattr(cfg, "vocab_size", None),
                "tie_word_embeddings": getattr(cfg, "tie_word_embeddings", None),
                "eos_token_id": getattr(cfg, "eos_token_id", None),
                "bos_token_id": getattr(cfg, "bos_token_id", None),
            }
            print(f"[R2] config {key}: {configs[key]}", flush=True)

        # 2. Load real GSM8K test subset
        ds = load_dataset("openai/gsm8k", "main", split="test")
        items = []
        for idx in range(min(n_items, len(ds))):
            row = ds[idx]
            gm = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", row["answer"])
            if gm:
                items.append({"idx": idx, "question": row["question"], "gold": gm.group(1).replace(",", "")})

        # 3. Load tokenizers & state dicts cleanly
        tokenizers = {}
        state_dicts: Dict[str, Dict[str, torch.Tensor]] = {}
        key_counts: Dict[str, int] = {}
        for key, spec in pinned_models.items():
            tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"], padding_side="left")
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            tokenizers[key] = tok
            print(f"[R2] Loading HF {key}: {spec['repo_id']}@{spec['revision']}", flush=True)
            m = _load_model(spec["repo_id"], spec["revision"], "cpu")
            sd = {k: v.clone() for k, v in m.state_dict().items()}
            key_counts[key] = len(sd)
            # Check tied embedding delta on untied models
            has_lm_head = "lm_head.weight" in sd
            if has_lm_head and "model.embed_tokens.weight" in sd:
                diff = (sd["lm_head.weight"].float() - sd["model.embed_tokens.weight"].float()).norm().item()
                enorm = max(sd["model.embed_tokens.weight"].float().norm().item(), 1e-12)
                print(f"[R2]   {key}: keys={len(sd)} has_lm_head={has_lm_head} ||lm_head-embed||/||embed||={diff/enorm:.4f}", flush=True)
            else:
                print(f"[R2]   {key}: keys={len(sd)} has_lm_head={has_lm_head} (tied)", flush=True)
            state_dicts[key] = sd
            del m

        def _rel_norm_pair(k_a: str, k_b: str) -> float:
            sd_a, sd_b = state_dicts[k_a], state_dicts[k_b]
            sq_d, sq_b = 0.0, 0.0
            for name, wa in sd_a.items():
                if name in sd_b and wa.is_floating_point() and sd_b[name].shape == wa.shape:
                    af = wa.float()
                    bf = sd_b[name].float()
                    diff = bf - af
                    sq_d += float((diff * diff).sum().item())
                    sq_b += float((af * af).sum().item())
            return round(math.sqrt(sq_d / max(sq_b, 1e-12)), 4)

        real_delta_norms = {
            "wrong_base_to_math_instruct": _rel_norm_pair("wrong_base", "math_instruct"),
            "wrong_base_to_r1_distill": _rel_norm_pair("wrong_base", "r1_distill"),
            "true_parent_to_math_instruct": _rel_norm_pair("true_parent", "math_instruct"),
            "true_parent_to_r1_distill": _rel_norm_pair("true_parent", "r1_distill"),
            "math_instruct_to_r1_distill": _rel_norm_pair("math_instruct", "r1_distill"),
        }
        print(f"[R2] REAL WEIGHT-DELTA NORMS: {real_delta_norms}", flush=True)

        def _extract_answer(text: str) -> Optional[str]:
            for pat in (
                r"\\boxed\{\s*(-?\d[\d,]*(?:\.\d+)?)\s*\}",
                r"####\s*(-?\d[\d,]*(?:\.\d+)?)",
                r"(?:final answer|answer is)[:\s\$]*(-?\d[\d,]*(?:\.\d+)?)",
            ):
                ms = re.findall(pat, text, flags=re.IGNORECASE)
                if ms:
                    return ms[-1].replace(",", "")
            nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
            return nums[-1].replace(",", "") if nums else None

        def _num_eq(pred: Optional[str], gold: str) -> bool:
            if pred is None:
                return False
            try:
                return abs(float(pred) - float(gold)) < 1e-4
            except ValueError:
                return pred.strip() == gold.strip()

        def _aligned_tensor(src_key: str, name: str, ref_shape) -> Optional[torch.Tensor]:
            sd = state_dicts[src_key]
            if name in sd and sd[name].shape == ref_shape:
                return sd[name]
            # Explicit lm_head alignment when merging tie=True with tie=False
            if name == "lm_head.weight" and "model.embed_tokens.weight" in sd and sd["model.embed_tokens.weight"].shape == ref_shape:
                return sd["model.embed_tokens.weight"]
            return None

        def _build_edited_state(recipe: Dict[str, Any]) -> Tuple[Dict[str, torch.Tensor], float, str]:
            op = recipe["operator"]
            params = recipe.get("params", {})
            base_key = recipe["base_key"]
            src_keys = recipe.get("source_keys", [])
            align_lm = bool(params.get("align_lm_head", False))

            if op == "direct":
                sk = src_keys[0]
                return state_dicts[sk], real_delta_norms.get(f"true_parent_to_{sk}", 0.0), ("r1_distill" if params.get("native_untied") else "true_parent")
            if op == "baseline":
                return state_dicts[base_key], 0.0, "true_parent"

            # Choose target architecture template: when aligning lm_head, build FULL 339-key untied state dict!
            base_sd = state_dicts[base_key]
            all_names = list(base_sd.keys())
            if align_lm and "lm_head.weight" not in all_names:
                all_names.append("lm_head.weight")
                template_key = "r1_distill"
            else:
                template_key = "true_parent"

            new_sd: Dict[str, torch.Tensor] = {}
            sq_delta, sq_base = 0.0, 0.0
            for name in all_names:
                bw = _aligned_tensor(base_key, name, state_dicts["r1_distill"][name].shape if (name == "lm_head.weight" and "lm_head.weight" in state_dicts["r1_distill"]) else base_sd[name].shape)
                if bw is None or not bw.is_floating_point():
                    if name in base_sd:
                        new_sd[name] = base_sd[name]
                    continue
                bf = bw.float()
                if op == "task_arithmetic":
                    scales = params.get("scales", [0.5] * len(src_keys))
                    out = bf.clone()
                    for sk, sc in zip(src_keys, scales):
                        tw = _aligned_tensor(sk, name, bw.shape)
                        if tw is not None:
                            out.add_(tw.float() - bf, alpha=float(sc))
                elif op == "ties":
                    density = float(params.get("density", 0.5))
                    scale = float(params.get("scale", 0.35))
                    trimmed = []
                    for sk in src_keys:
                        tw = _aligned_tensor(sk, name, bw.shape)
                        if tw is None:
                            continue
                        tv = tw.float() - bf
                        if tv.numel() > 1 and density < 1.0:
                            k = max(1, int(round((1.0 - density) * tv.numel())))
                            thresh = tv.abs().flatten().kthvalue(k).values
                            tv = torch.where(tv.abs() >= thresh, tv, torch.zeros_like(tv))
                        trimmed.append(tv)
                    if not trimmed:
                        out = bf
                    else:
                        stack = torch.stack(trimmed, dim=0)
                        es = torch.sign(stack.sum(dim=0))
                        agree = (torch.sign(stack) == es) & (stack != 0)
                        cnt = agree.sum(dim=0).clamp(min=1)
                        dm = (stack * agree).sum(dim=0) / cnt
                        out = bf + scale * dm
                elif op == "slerp" and len(src_keys) >= 2:
                    t = float(params.get("t", 0.25))
                    w0 = _aligned_tensor(src_keys[0], name, bw.shape)
                    w1 = _aligned_tensor(src_keys[1], name, bw.shape)
                    if w0 is None or w1 is None:
                        out = bf
                    else:
                        w0f, w1f = w0.float(), w1.float()
                        a, b = w0f.flatten(), w1f.flatten()
                        na, nb = a.norm(), b.norm()
                        if na < 1e-8 or nb < 1e-8:
                            out = (1.0 - t) * w0f + t * w1f
                        else:
                            dot = torch.clamp(torch.dot(a / na, b / nb), -1.0, 1.0)
                            if dot.abs() > 0.9995:
                                out = (1.0 - t) * w0f + t * w1f
                            else:
                                th = torch.acos(dot)
                                st = torch.sin(th)
                                out = (torch.sin((1.0 - t) * th) / st) * w0f + (torch.sin(t * th) / st) * w1f
                else:
                    out = bf

                diff = out - bf
                sq_delta += float((diff * diff).sum().item())
                sq_base += float((bf * bf).sum().item())
                new_sd[name] = out.to(torch.bfloat16)

            return new_sd, round(math.sqrt(sq_delta / max(sq_base, 1e-12)), 4), template_key

        # Keep two lightweight GPU shells (tie=True and tie=False) so zero lm_head dropping ever happens!
        shells: Dict[str, Any] = {}
        def _get_shell(template_key: str):
            if template_key not in shells:
                spec = pinned_models[template_key]
                m = _load_model(spec["repo_id"], spec["revision"], device)
                m.eval()
                shells[template_key] = m
            return shells[template_key]

        results = []
        for recipe in recipes_payload:
            rt0 = time.time()
            sd, rel_shift, tmpl_key = _build_edited_state(recipe)
            eval_model = _get_shell(tmpl_key)
            missing, unexpected = eval_model.load_state_dict(sd, strict=False)
            tok = tokenizers[recipe.get("use_tok_key", "math_instruct")]

            prompts = [
                f"Solve the math problem step by step. Put your final numeric answer after ####.\n\nProblem: {it['question']}\nSolution:"
                for it in items
            ]

            correct = 0
            parsed = 0
            truncated = 0
            total_gen_tokens = 0
            samples = []
            with torch.no_grad():
                for start in range(0, len(prompts), batch_size):
                    bp = prompts[start : start + batch_size]
                    bg = items[start : start + batch_size]
                    enc = tok(bp, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                    in_len = enc["input_ids"].shape[1]
                    gen = eval_model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                    )
                    for i, row in enumerate(bg):
                        out_ids = gen[i, in_len:]
                        # Check non-pad length to measure truncation cleanly
                        eff_len = int((out_ids != tok.pad_token_id).sum().item())
                        if eff_len >= max_new_tokens - 1:
                            truncated += 1
                        total_gen_tokens += eff_len
                        txt = tok.decode(out_ids, skip_special_tokens=True)
                        pred = _extract_answer(txt)
                        if pred is not None:
                            parsed += 1
                        ok = _num_eq(pred, row["gold"])
                        if ok:
                            correct += 1
                        if len(samples) < 2:
                            samples.append({"idx": row["idx"], "gold": row["gold"], "pred": pred, "ok": ok, "excerpt": txt[:160]})

            elapsed_s = round(time.time() - rt0, 2)
            n_eval = max(1, len(items))
            ex = round(100.0 * correct / n_eval, 2)
            tr = round(100.0 * truncated / n_eval, 1)
            pa = round(100.0 * parsed / n_eval, 1)
            print(f"[R2] {recipe['recipe_id']} [{recipe['sidr_status']}] tmpl={tmpl_key} miss={len(missing)} unexp={len(unexpected)} EX={ex}% trunc={tr}% parse={pa}% shift={rel_shift} {elapsed_s}s", flush=True)
            results.append({
                "recipe_id": recipe["recipe_id"],
                "title": recipe["title"],
                "operator": recipe["operator"],
                "sidr_status": recipe["sidr_status"],
                "sidr_predicted_rank": recipe["sidr_predicted_rank"],
                "sidr_predicted_score": recipe["sidr_predicted_score"],
                "template_key": tmpl_key,
                "missing_keys": len(missing),
                "unexpected_keys": len(unexpected),
                "real_norm_shift": rel_shift,
                "correct": correct,
                "n_items": len(items),
                "exact_match_pct": ex,
                "answer_parse_pct": pa,
                "hit_max_tokens_pct": tr,
                "total_gen_tokens": total_gen_tokens,
                "elapsed_s": elapsed_s,
                "samples": samples,
            })
            if recipe["operator"] not in ("direct", "baseline"):
                del sd
            torch.cuda.empty_cache()

        hf_cache.commit()
        return {
            "device": device,
            "configs": configs,
            "key_counts": key_counts,
            "real_delta_norms": real_delta_norms,
            "n_items": len(items),
            "results": results,
            "total_elapsed_s": round(time.time() - t0, 2),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Round 2 Modal L4 Weight-Edit Showcase")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--n-items", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cap-approved", type=float, default=0.0)
    args = parser.parse_args()

    canonical = json.dumps(RECIPES_R2, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sha = hashlib.sha256(canonical).hexdigest()

    lock_path = ROOT / "showcase" / "predictions_frozen_r2.json"
    lock_path.write_text(json.dumps({"sha256": sha, "models": PINNED_MODELS_R2, "recipes": RECIPES_R2}, indent=2), encoding="utf-8")
    print(f"=== sidr-rsi Round 2 Modal Weight-Edit Showcase ===", flush=True)
    print(f"SHA-256 Frozen Pre-Registration: {sha}", flush=True)
    print(f"Lock saved: {lock_path}", flush=True)

    if not args.execute:
        print("DRY-RUN complete ($0 spent).", flush=True)
        return 0
    if modal is None:
        print("ERROR: modal not installed.", file=sys.stderr)
        return 2
    if args.cap_approved <= 0 or args.cap_approved > MAX_ALLOWED_CAP_USD:
        print("ERROR: --cap-approved must be in (0, 5.00].", file=sys.stderr)
        return 2

    with modal.enable_output():
        with app.run():
            remote = run_round2_remote.remote(
                RECIPES_R2,
                PINNED_MODELS_R2,
                n_items=args.n_items,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
            )

    from scipy.stats import spearmanr
    preds = [float(r["sidr_predicted_score"]) for r in remote["results"]]
    acts = [float(r["exact_match_pct"]) for r in remote["results"]]
    rho, pval = spearmanr(preds, acts)
    if math.isnan(rho):
        rho = 0.0
    if math.isnan(pval):
        pval = 1.0

    est_usd = round((remote["total_elapsed_s"] / 3600.0) * GPU_HOURLY_USD["L4"], 3)
    run_id = f"mws2_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{sha[:6]}"
    report = {
        "run_id": run_id,
        "run_type": "modal_weight_showcase_r2",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gpu": "L4",
        "cap_approved_usd": args.cap_approved,
        "est_cost_usd": est_usd,
        "frozen_sha256": sha,
        "models_pinned": PINNED_MODELS_R2,
        "configs": remote["configs"],
        "key_counts": remote["key_counts"],
        "real_delta_norms": remote["real_delta_norms"],
        "n_items": remote["n_items"],
        "total_elapsed_s": remote["total_elapsed_s"],
        "validation_metrics": {
            "spearman_rho": round(float(rho), 4),
            "spearman_p": round(float(pval), 6),
        },
        "results": remote["results"],
    }
    out_path = ROOT / "runs" / f"modal_weight_round2_{run_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== ROUND 2 REAL MODAL RESULTS ({out_path.name}) ===", flush=True)
    print(f"Elapsed: {remote['total_elapsed_s']:.1f}s | Est. GPU bill: ~${est_usd:.3f}", flush=True)
    print(f"REAL WEIGHT DELTAS: {remote['real_delta_norms']}", flush=True)
    print(f"Spearman rho: {rho:.4f} (p={pval:.6f})", flush=True)
    for r in sorted(remote["results"], key=lambda x: -x["exact_match_pct"]):
        print(f"  {r['recipe_id']} [{r['sidr_status']:15s}] EX={r['exact_match_pct']:6.2f}% | trunc={r['hit_max_tokens_pct']:5.1f}% | parse={r['answer_parse_pct']:5.1f}% | shift={r['real_norm_shift']:.4f} | miss={r['missing_keys']} | {r['elapsed_s']:5.1f}s | {r['title']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
