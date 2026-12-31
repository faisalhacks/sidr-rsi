"""Real Modal GPU Weight-Edit Showcase for sidr-rsi (GSM8K Exact Match, zero LLM judge).

Pre-registers sidr-rsi's ranked weight-edit hypotheses with a SHA-256 lock BEFORE
loading any weights on GPU, executes ALL 6 recipes (including 2 pruned dead ends!)
on the real `openai/gsm8k` test split using pinned Hugging Face Qwen2.5-1.5B siblings,
and measures:
  - Exact numeric GSM8K accuracy (deterministic regex + exact float/int match)
  - Spearman rank correlation (rho) between sidr-rsi predicted score and REAL accuracy
  - False-prune check (did any pruned recipe beat a survivor?)
  - Compute saved if pruned branches had been skipped

SAFETY / BUDGET GUARD:
  - Default mode is DRY-RUN ($0 spent, exits cleanly without launching Modal).
  - Real Modal execution REQUIRES explicit `--cap-approved <USD>` (max 5.00).
  - Runs on 1x L4 GPU (~$0.80/hr) or A10G (~$1.10/hr) with strict timeout.
  - Zero secret values printed or saved anywhere.

Usage:
  # 1. Dry-run (default, $0, verifies Tier-1 gates + writes SHA-256 frozen lock)
  python showcase/modal_weight_showcase.py

  # 2. Real GPU run on Modal (ONLY after approving exact budget cap!)
  python showcase/modal_weight_showcase.py --execute --n-items 100 --gpu L4 --cap-approved 2.50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from sidr.weight_ops import (
        PINNED_QWEN15_FAMILY,
        WeightEditRecipe,
        build_default_qwen15_showcase_recipes,
        freeze_predictions,
        tier1_simulate_recipe_np,
    )
except ImportError:
    PINNED_QWEN15_FAMILY = {}

try:
    import modal
except ImportError:
    modal = None


# ── Modal app definition (no GPU launched on import or dry-run!) ──────────────
GPU_HOURLY_USD = {"L4": 0.80, "A10G": 1.10, "L40S": 1.95}
MAX_ALLOWED_CAP_USD = 5.00

if modal is not None:
    app = modal.App("sidr-rsi-weight-showcase")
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
        timeout=1800,
        volumes={"/cache": hf_cache},
        env={"HF_HOME": "/cache/hf"},
    )
    def run_weight_showcase_remote(
        recipes_payload: List[Dict[str, Any]],
        pinned_models: Dict[str, Dict[str, str]],
        n_items: int = 100,
        max_new_tokens: int = 256,
        batch_size: int = 16,
    ) -> Dict[str, Any]:
        """Execute all pre-registered weight-edit recipes on real GSM8K test items."""
        import torch
        from datasets import load_dataset
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        t0 = time.time()
        device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"[REMOTE] device={device} cuda={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)

        # 1. Config compatibility check (catches MD-03 cross-tokenizer/shape traps)
        configs = {}
        for key, spec in pinned_models.items():
            cfg = AutoConfig.from_pretrained(spec["repo_id"], revision=spec["revision"])
            configs[key] = {
                "hidden_size": getattr(cfg, "hidden_size", None),
                "intermediate_size": getattr(cfg, "intermediate_size", None),
                "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
                "num_attention_heads": getattr(cfg, "num_attention_heads", None),
                "vocab_size": getattr(cfg, "vocab_size", None),
                "architectures": getattr(cfg, "architectures", None),
                "eos_token_id": getattr(cfg, "eos_token_id", None),
                "bos_token_id": getattr(cfg, "bos_token_id", None),
            }

        # 2. Load real GSM8K test subset (deterministic first n_items)
        ds = load_dataset("openai/gsm8k", "main", split="test")
        items = []
        for idx in range(min(n_items, len(ds))):
            row = ds[idx]
            gold_match = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", row["answer"])
            if not gold_match:
                continue
            gold_num = gold_match.group(1).replace(",", "")
            items.append({"idx": idx, "question": row["question"], "gold": gold_num})

        # 3. Load tokenizer & base + source state dicts on CPU RAM to keep GPU fast
        tok = AutoTokenizer.from_pretrained(
            pinned_models["math_instruct"]["repo_id"],
            revision=pinned_models["math_instruct"]["revision"],
            padding_side="left",
        )
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        needed_keys = {"base"}
        for r in recipes_payload:
            needed_keys.update(r.get("source_keys", []))

        def _load_model(repo_id: str, revision: str, device_map: str):
            try:
                return AutoModelForCausalLM.from_pretrained(
                    repo_id, revision=revision, dtype=torch.bfloat16, device_map=device_map,
                )
            except TypeError:
                return AutoModelForCausalLM.from_pretrained(
                    repo_id, revision=revision, torch_dtype=torch.bfloat16, device_map=device_map,
                )

        state_dicts: Dict[str, Dict[str, torch.Tensor]] = {}
        for key in sorted(needed_keys):
            spec = pinned_models[key]
            print(f"[REMOTE] Loading HF model {key}: {spec['repo_id']}@{spec['revision']}", flush=True)
            m = _load_model(spec["repo_id"], spec["revision"], "cpu")
            state_dicts[key] = {k: v.clone() for k, v in m.state_dict().items()}
            del m
        print(f"[REMOTE] Loaded {len(state_dicts)} models and {len(items)} GSM8K items", flush=True)

        def _extract_answer(text: str) -> Optional[str]:
            # Check boxed / #### / "final answer" / last number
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

        def _build_edited_state(recipe: Dict[str, Any]) -> Tuple[Dict[str, torch.Tensor], float]:
            base_sd = state_dicts[recipe["base_key"]]
            op = recipe["operator"]
            src_keys = recipe.get("source_keys", [])
            params = recipe.get("params", {})
            if op == "baseline" or not src_keys:
                return base_sd, 0.0

            new_sd: Dict[str, torch.Tensor] = {}
            sq_delta = 0.0
            sq_base = 0.0
            torch.manual_seed(int(params.get("seed", 42)))

            for name, bw in base_sd.items():
                if not bw.is_floating_point():
                    new_sd[name] = bw
                    continue
                bf = bw.float()
                if op == "task_arithmetic":
                    scales = params.get("scales", [0.5] * len(src_keys))
                    out = bf.clone()
                    for sk, sc in zip(src_keys, scales):
                        if name in state_dicts[sk] and state_dicts[sk][name].shape == bw.shape:
                            out.add_(state_dicts[sk][name].float() - bf, alpha=float(sc))
                elif op == "ties":
                    density = float(params.get("density", 0.5))
                    scale = float(params.get("scale", 0.6))
                    trimmed = []
                    for sk in src_keys:
                        if name not in state_dicts[sk] or state_dicts[sk][name].shape != bw.shape:
                            continue
                        tv = state_dicts[sk][name].float() - bf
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
                elif op == "dare":
                    drop = float(params.get("drop_rate", 0.4))
                    keep = 1.0 - drop
                    scales = params.get("scales", [1.0 / len(src_keys)] * len(src_keys))
                    out = bf.clone()
                    for sk, sc in zip(src_keys, scales):
                        if name not in state_dicts[sk] or state_dicts[sk][name].shape != bw.shape:
                            continue
                        tv = state_dicts[sk][name].float() - bf
                        mask = (torch.rand_like(tv) < keep).float()
                        out.add_(tv * mask / keep, alpha=float(sc))
                elif op == "slerp" and len(src_keys) >= 2:
                    t = float(params.get("t", 0.5))
                    w0 = state_dicts[src_keys[0]][name].float()
                    w1 = state_dicts[src_keys[1]][name].float()
                    if w0.shape != w1.shape:
                        out = bf
                    else:
                        a, b = w0.flatten(), w1.flatten()
                        na, nb = a.norm(), b.norm()
                        if na < 1e-8 or nb < 1e-8:
                            out = ((1.0 - t) * w0 + t * w1)
                        else:
                            dot = torch.clamp(torch.dot(a / na, b / nb), -1.0, 1.0)
                            if dot.abs() > 0.9995:
                                out = (1.0 - t) * w0 + t * w1
                            else:
                                th = torch.acos(dot)
                                st = torch.sin(th)
                                out = ((torch.sin((1.0 - t) * th) / st) * w0
                                       + (torch.sin(t * th) / st) * w1)
                else:
                    out = bf

                diff = out - bf
                sq_delta += float((diff * diff).sum().item())
                sq_base += float((bf * bf).sum().item())
                new_sd[name] = out.to(torch.bfloat16)

            rel_shift = math.sqrt(sq_delta / max(sq_base, 1e-12))
            return new_sd, round(rel_shift, 4)

        # Build template model on GPU once and swap weights per recipe
        eval_model = _load_model(
            pinned_models["base"]["repo_id"],
            pinned_models["base"]["revision"],
            device,
        )
        eval_model.eval()

        prompts = [
            f"Solve the math problem step by step. Put your final numeric answer after ####.\n\nProblem: {it['question']}\nSolution:"
            for it in items
        ]

        results = []
        for recipe in recipes_payload:
            rt0 = time.time()
            sd, rel_shift = _build_edited_state(recipe)
            eval_model.load_state_dict(sd, strict=False)

            correct = 0
            parsed = 0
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
                        total_gen_tokens += int(out_ids.numel())
                        txt = tok.decode(out_ids, skip_special_tokens=True)
                        pred = _extract_answer(txt)
                        if pred is not None:
                            parsed += 1
                        ok = _num_eq(pred, row["gold"])
                        if ok:
                            correct += 1
                        if len(samples) < 3:
                            samples.append({"idx": row["idx"], "gold": row["gold"], "pred": pred, "ok": ok, "excerpt": txt[:180]})

            elapsed_s = round(time.time() - rt0, 2)
            n_eval = max(1, len(items))
            results.append({
                "recipe_id": recipe["recipe_id"],
                "title": recipe["title"],
                "operator": recipe["operator"],
                "sidr_status": recipe["sidr_status"],
                "sidr_predicted_rank": recipe["sidr_predicted_rank"],
                "sidr_predicted_score": recipe["sidr_predicted_score"],
                "real_norm_shift": rel_shift,
                "correct": correct,
                "n_items": len(items),
                "exact_match_pct": round(100.0 * correct / n_eval, 2),
                "answer_parse_pct": round(100.0 * parsed / n_eval, 2),
                "total_gen_tokens": total_gen_tokens,
                "elapsed_s": elapsed_s,
                "samples": samples,
            })
            print(f"[REMOTE] {recipe['recipe_id']} [{recipe['sidr_status']}] EX={round(100.0 * correct / n_eval, 2)}% parse={round(100.0 * parsed / n_eval, 1)}% shift={rel_shift:.4f} elapsed={elapsed_s}s", flush=True)
            del sd
            torch.cuda.empty_cache()

        hf_cache.commit()
        return {
            "device": device,
            "configs": configs,
            "n_items": len(items),
            "results": results,
            "total_elapsed_s": round(time.time() - t0, 2),
        }


def _compute_validation_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    from scipy.stats import spearmanr

    preds = [float(r["sidr_predicted_score"]) for r in results]
    actuals = [float(r["exact_match_pct"]) for r in results]
    rho, pval = spearmanr(preds, actuals)
    if math.isnan(rho):
        rho = 0.0
    if math.isnan(pval):
        pval = 1.0

    survivors = [r for r in results if r["sidr_status"] == "survivor"]
    pruned = [r for r in results if r["sidr_status"] == "pruned_dead_end"]
    baseline = next((r for r in results if r["sidr_status"] == "baseline"), None)

    best_survivor = max(survivors, key=lambda x: x["exact_match_pct"]) if survivors else None
    best_pruned = max(pruned, key=lambda x: x["exact_match_pct"]) if pruned else None
    false_prune = bool(
        best_pruned is not None and best_survivor is not None and best_pruned["exact_match_pct"] >= best_survivor["exact_match_pct"]
    )
    pruned_time_s = sum(float(r["elapsed_s"]) for r in pruned)
    total_time_s = sum(float(r["elapsed_s"]) for r in results)

    return {
        "spearman_rho": round(float(rho), 4),
        "spearman_p": round(float(pval), 6),
        "best_survivor_id": best_survivor["recipe_id"] if best_survivor else None,
        "best_survivor_em_pct": best_survivor["exact_match_pct"] if best_survivor else None,
        "baseline_em_pct": baseline["exact_match_pct"] if baseline else None,
        "gain_vs_baseline_pts": round(best_survivor["exact_match_pct"] - baseline["exact_match_pct"], 2) if (best_survivor and baseline) else None,
        "best_pruned_em_pct": best_pruned["exact_match_pct"] if best_pruned else None,
        "false_prune_occurred": false_prune,
        "pruned_compute_share_pct": round(100.0 * pruned_time_s / max(total_time_s, 1e-6), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Real Modal Weight-Edit Showcase for sidr-rsi")
    parser.add_argument("--execute", action="store_true", help="Launch real GPU job on Modal (requires --cap-approved)")
    parser.add_argument("--n-items", type=int, default=100)
    parser.add_argument("--gpu", choices=list(GPU_HOURLY_USD.keys()), default="L4")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cap-approved", type=float, default=0.0, help="Hard USD approval cap (must be > 0 and <= 5.00)")
    args = parser.parse_args()

    recipes = build_default_qwen15_showcase_recipes()
    frozen = freeze_predictions(recipes)
    tier1 = [tier1_simulate_recipe_np(r) for r in recipes]

    est_minutes = 12.0 if args.n_items <= 100 else 20.0
    est_usd = round((est_minutes / 60.0) * GPU_HOURLY_USD[args.gpu], 2)

    print("=== sidr-rsi Real Modal Weight-Edit Showcase ===")
    print(f"SHA-256 Frozen Pre-Registration: {frozen['sha256']}")
    print(f"GPU: {args.gpu} (~${GPU_HOURLY_USD[args.gpu]:.2f}/hr) | Items: {args.n_items} GSM8K test | Est: ~{est_minutes:.0f} min (~${est_usd:.2f})")
    print("Tier-1 CPU Pre-Check:")
    for r, t in zip(recipes, tier1):
        print(f"  [{r.sidr_status:15s}] {r.recipe_id} rank={r.sidr_predicted_rank} score={r.sidr_predicted_score:.2f} | rel_shift={t['relative_norm_shift']:.4f} ({t['verdict']}) | {r.title}")

    lock_path = ROOT / "showcase" / "predictions_frozen_qwen15.json"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps({"frozen": frozen, "tier1": tier1}, indent=2), encoding="utf-8")
    print(f"Saved frozen lock: {lock_path}")

    if not args.execute:
        print("\nDRY-RUN complete ($0 spent, zero Modal GPU launched).")
        print("To execute on Modal after confirming budget cap:")
        print(f"  python showcase/modal_weight_showcase.py --execute --n-items {args.n_items} --gpu {args.gpu} --cap-approved {max(est_usd + 1.0, 2.0):.2f}")
        return 0

    if modal is None:
        print("ERROR: modal Python package not installed.", file=sys.stderr)
        return 2
    if args.cap_approved <= 0 or args.cap_approved > MAX_ALLOWED_CAP_USD:
        print(f"ERROR: --cap-approved must be in (0, {MAX_ALLOWED_CAP_USD:.2f}] USD.", file=sys.stderr)
        return 2
    if est_usd > args.cap_approved:
        print(f"ERROR: Estimated cost ${est_usd:.2f} exceeds approved cap ${args.cap_approved:.2f}.", file=sys.stderr)
        return 2

    print(f"\nLaunching Modal GPU run (cap approved: ${args.cap_approved:.2f})...", flush=True)
    with modal.enable_output():
        with app.run():
            remote = run_weight_showcase_remote.remote(
                frozen["recipes"],
                PINNED_QWEN15_FAMILY,
                n_items=args.n_items,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
            )

    metrics = _compute_validation_metrics(remote["results"])
    run_id = f"mws_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{frozen['sha256'][:6]}"
    est_actual_usd = round((remote["total_elapsed_s"] / 3600.0) * GPU_HOURLY_USD[args.gpu], 3)

    report = {
        "run_id": run_id,
        "run_type": "modal_weight_showcase",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gpu": args.gpu,
        "cap_approved_usd": args.cap_approved,
        "est_cost_usd": est_actual_usd,
        "frozen_sha256": frozen["sha256"],
        "models_pinned": PINNED_QWEN15_FAMILY,
        "configs": remote["configs"],
        "n_items": remote["n_items"],
        "total_elapsed_s": remote["total_elapsed_s"],
        "validation_metrics": metrics,
        "results": remote["results"],
    }
    out_path = ROOT / "runs" / f"modal_weight_showcase_{run_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== REAL MODAL RESULTS ({out_path.name}) ===")
    print(f"Elapsed: {remote['total_elapsed_s']:.1f}s | Est. GPU bill: ~${est_actual_usd:.3f}")
    print(f"Spearman rho: {metrics['spearman_rho']} (p={metrics['spearman_p']})")
    print(f"Best Survivor: {metrics['best_survivor_id']} = {metrics['best_survivor_em_pct']}% | Baseline: {metrics['baseline_em_pct']}% (gain: {metrics['gain_vs_baseline_pts']:+.2f} pts)")
    print(f"Best Pruned:   {metrics['best_pruned_em_pct']}% | False Prune? {metrics['false_prune_occurred']} | Compute Saved: {metrics['pruned_compute_share_pct']}%")
    for r in sorted(remote["results"], key=lambda x: -x["exact_match_pct"]):
        print(f"  {r['recipe_id']} [{r['sidr_status']:15s}] EX={r['exact_match_pct']:6.2f}% | parse={r['answer_parse_pct']:5.1f}% | norm_shift={r['real_norm_shift']:.4f} | pred_rank={r['sidr_predicted_rank']} | {r['elapsed_s']:5.1f}s | {r['title']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
