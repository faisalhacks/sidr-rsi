"""Round 6: Targeted Failure-Unlearning Pilot on `R4-M1` (`sidr-math-1.5b-soup`).

Tests whether *paired failure-vector negation* (`W - lambda * (Delta_bad - Delta_good)`)
improves math accuracy AND cuts `<think>` loops — measured honestly via:
  - Zero test leakage: harvests paired wrong/right traces strictly from `openai/gsm8k` TRAIN split!
  - Full test audit: evaluates all variants on FULL `openai/gsm8k` test (n=1,319, max_tokens=2048, temp=0.0)
  - Collateral forgetting: exact paired McNemar `Wins` (errors fixed) vs `Losses` (previously solved broken!)
  - Real `||lambda * Delta|| / ||W||` norm shifts reported per variant!

Variants evaluated:
  - U-00: Baseline `R4-M1` (`sidr-math-1.5b-soup`, lambda=0.0)
  - U-01: Paired Failure-Vector Negation, lambda=0.05
  - U-02: Paired Failure-Vector Negation, lambda=0.10
  - U-03: Paired Failure-Vector Negation, lambda=0.20
  - U-04: Paired Failure-Vector Negation, lambda=0.40
  - U-C1: Unpaired Bad-Only Negation Control (`-0.20 * Delta_bad`) — tests collateral forgetting!
  - U-G1: Positive-Only SFT Control (`+0.20 * Delta_good`) — fair baseline vs unlearning!

Runs on Modal A100-40GB; checkpoints every step to `/cache/r6_unlearn/`.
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

try:
    import modal
except ImportError:
    modal = None

A100_HOURLY_USD = 2.10

if modal is not None:
    app = modal.App("sidr-rsi-round6-unlearn")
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
        )
    )

    @app.function(
        image=image,
        gpu="A100-40GB",
        timeout=3600,
        volumes={"/cache": hf_cache},
        env={"HF_HOME": "/cache/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    )
    def run_unlearn_experiment(
        n_train_harvest: int = 500,
        max_tokens_harvest: int = 1536,
        max_tokens_eval: int = 2048,
        lora_steps: int = 40,
        lr: float = 1e-4,
    ) -> Dict[str, Any]:
        import gc
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from vllm import LLM, SamplingParams

        t0 = time.time()
        hf_cache.reload()
        base_dir = "/cache/r4_merged/R4-M1"
        if not (Path(base_dir) / "config.json").is_file():
            raise FileNotFoundError(f"Base winner R4-M1 not found at {base_dir}")

        work_dir = Path("/cache/r6_unlearn")
        work_dir.mkdir(parents=True, exist_ok=True)
        pairs_path = work_dir / f"harvest_pairs_n{n_train_harvest}.json"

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

        def _num_eq(pred: Optional[str], gold: str) -> bool:
            if pred is None:
                return False
            try:
                return abs(float(pred.replace(",", "")) - float(gold.replace(",", ""))) < 1e-4
            except ValueError:
                return False

        # ── Step 1: Harvest REAL wrong/looping vs right traces from GSM8K TRAIN (zero test leak!) ──
        if pairs_path.is_file():
            harvest = json.loads(pairs_path.read_text(encoding="utf-8"))
            print(f"[R6] Reusing harvested train pairs: bad={len(harvest['bad'])}, good={len(harvest['good'])}", flush=True)
        else:
            train_ds = load_dataset("openai/gsm8k", "main", split="train")
            train_items = []
            for i in range(min(n_train_harvest, len(train_ds))):
                row = train_ds[i]
                m = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", row["answer"])
                if m:
                    train_items.append({"idx": i, "q": row["question"], "gold": m.group(1).replace(",", "")})
            print(f"[R6] Harvesting n=4 rollouts on {len(train_items)} GSM8K TRAIN problems (zero test leak)...", flush=True)
            llm = LLM(model=base_dir, dtype="bfloat16", max_model_len=max_tokens_harvest + 512, gpu_memory_utilization=0.90)
            sp = SamplingParams(temperature=0.7, top_p=0.95, n=4, max_tokens=max_tokens_harvest, seed=42)
            outs = llm.generate([_fmt(x["q"]) for x in train_items], sp)
            bad_examples, good_examples = [], []
            for it, req in zip(train_items, outs):
                rights, wrongs = [], []
                for o in req.outputs:
                    txt = o.text
                    nt = len(o.token_ids)
                    ok = _num_eq(_extract_gsm(txt), it["gold"])
                    if ok:
                        rights.append((nt, txt))
                    else:
                        wrongs.append((nt, txt))
                # Strictly PAIRED problems (where model gets BOTH right & wrong!) -> sharpest failure delta!
                if rights and wrongs:
                    rights.sort(key=lambda x: x[0])  # shortest right
                    wrongs.sort(key=lambda x: -x[0]) # longest/looping wrong
                    p_str = _fmt(it["q"])
                    good_examples.append({"idx": it["idx"], "prompt": p_str, "completion": rights[0][1], "toks": rights[0][0]})
                    bad_examples.append({"idx": it["idx"], "prompt": p_str, "completion": wrongs[0][1], "toks": wrongs[0][0]})
            del llm
            gc.collect()
            torch.cuda.empty_cache()
            harvest = {"n_train_items": len(train_items), "good": good_examples, "bad": bad_examples}
            pairs_path.write_text(json.dumps(harvest), encoding="utf-8")
            hf_cache.commit()
            print(f"[R6] Harvested {len(good_examples)} strictly PAIRED (right vs wrong/loop) train examples!", flush=True)

        if len(harvest["good"]) < 10:
            raise RuntimeError(f"Too few paired failure examples ({len(harvest['good'])}) to fit reliable deltas.")

        # ── Step 2: Fit tiny rank-8 LoRA delta_good and delta_bad on R4-M1 ──
        tok = AutoTokenizer.from_pretrained(base_dir)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        def _fit_lora_delta(examples: List[Dict[str, Any]], label: str) -> Dict[str, torch.Tensor]:
            print(f"[R6] Fitting rank-8 LoRA {label} ({len(examples)} paired traces, {lora_steps} steps)...", flush=True)
            m = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16).to("cuda")
            lcfg = LoraConfig(
                r=8, lora_alpha=16, lora_dropout=0.0,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                task_type="CAUSAL_LM",
            )
            pm = get_peft_model(m, lcfg)
            pm.train()
            opt = torch.optim.AdamW(pm.parameters(), lr=lr, weight_decay=0.01)

            max_seq = 1280
            for step in range(lora_steps):
                ex = examples[step % len(examples)]
                p_ids = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
                c_ids = tok(ex["completion"], add_special_tokens=False)["input_ids"][: max_seq - len(p_ids) - 1]
                if len(c_ids) < 5:
                    continue
                ids = p_ids + c_ids + [tok.eos_token_id]
                inp = torch.tensor([ids], dtype=torch.long, device="cuda")
                labels = torch.tensor(([-100] * len(p_ids)) + c_ids + [tok.eos_token_id], dtype=torch.long, device="cuda")
                opt.zero_grad()
                loss = pm(input_ids=inp, labels=labels).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
                opt.step()

            merged = pm.merge_and_unload()
            base_cpu = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16)
            base_sd = base_cpu.state_dict()
            merged_sd = merged.cpu().state_dict()
            delta = {}
            sq_d, sq_b = 0.0, 0.0
            for k, bw in base_sd.items():
                if not bw.is_floating_point():
                    continue
                diff = merged_sd[k].float() - bw.float()
                if diff.abs().max().item() > 0:
                    delta[k] = diff.to(torch.float16)
                    sq_d += float((diff * diff).sum().item())
                sq_b += float((bw.float() * bw.float()).sum().item())
            rel = round(math.sqrt(sq_d / max(sq_b, 1e-12)), 5)
            print(f"[R6]   {label} fitted: {len(delta)} tensors changed, ||Delta||/||W||={rel:.5f}", flush=True)
            del pm, merged, m, base_cpu, base_sd, merged_sd, opt
            gc.collect()
            torch.cuda.empty_cache()
            return delta

        delta_good = _fit_lora_delta(harvest["good"], "delta_good")
        delta_bad = _fit_lora_delta(harvest["bad"], "delta_bad")

        # ── Step 3: Build & save all 6 edited checkpoints (plus U-00 baseline = R4-M1) ──
        variants = [
            {"id": "U-00", "title": "Baseline: R4-M1 (lambda=0.0)", "lg": 0.0, "lb": 0.0},
            {"id": "U-01", "title": "Paired Unlearn (W - 0.05*(bad-good))", "lg": 0.05, "lb": -0.05},
            {"id": "U-02", "title": "Paired Unlearn (W - 0.15*(bad-good))", "lg": 0.15, "lb": -0.15},
            {"id": "U-03", "title": "Paired Unlearn (W - 0.30*(bad-good))", "lg": 0.30, "lb": -0.30},
            {"id": "U-04", "title": "Paired Unlearn (W - 0.60*(bad-good))", "lg": 0.60, "lb": -0.60},
            {"id": "U-C1", "title": "Control: Bad-Only Unlearn (-0.30*bad)", "lg": 0.0, "lb": -0.30},
            {"id": "U-G1", "title": "Control: Good-Only SFT (+0.30*good)", "lg": 0.30, "lb": 0.0},
        ]

        base_cpu = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16)
        base_sd = {k: v.clone() for k, v in base_cpu.state_dict().items()}
        var_paths = {"U-00": base_dir}
        var_norms = {"U-00": 0.0}

        for v in variants:
            if v["id"] == "U-00":
                continue
            out_dir = work_dir / f"ckpt_{v['id']}"
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            new_sd = {}
            sq_d, sq_b = 0.0, 0.0
            for k, bw in base_sd.items():
                if not bw.is_floating_point():
                    new_sd[k] = bw
                    continue
                bf = bw.float()
                out = bf
                if v["lg"] != 0.0 and k in delta_good:
                    out = out + v["lg"] * delta_good[k].float()
                if v["lb"] != 0.0 and k in delta_bad:
                    out = out + v["lb"] * delta_bad[k].float()
                diff = out - bf
                sq_d += float((diff * diff).sum().item())
                sq_b += float((bf * bf).sum().item())
                new_sd[k] = out.to(torch.bfloat16)
            base_cpu.load_state_dict(new_sd, strict=False)
            base_cpu.save_pretrained(str(out_dir), safe_serialization=True)
            tok.save_pretrained(str(out_dir))
            var_paths[v["id"]] = str(out_dir)
            var_norms[v["id"]] = round(math.sqrt(sq_d / max(sq_b, 1e-12)), 5)
            del new_sd
            print(f"[R6] Saved {v['id']} | norm_shift={var_norms[v['id']]:.5f}", flush=True)
        del base_cpu, base_sd, delta_good, delta_bad
        gc.collect()

        # ── Step 4: Evaluate ALL 7 on FULL GSM8K TEST (n=1,319, zero test leak!) ──
        test_ds = load_dataset("openai/gsm8k", "main", split="test")
        test_items = []
        for i, row in enumerate(test_ds):
            m = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", row["answer"])
            if m:
                test_items.append({"idx": i, "q": row["question"], "gold": m.group(1).replace(",", "")})
        prompts = [_fmt(x["q"]) for x in test_items]

        eval_results = []
        sp_eval = SamplingParams(temperature=0.0, max_tokens=max_tokens_eval)
        for v in variants:
            vt0 = time.time()
            llm = LLM(model=var_paths[v["id"]], dtype="bfloat16", max_model_len=max_tokens_eval + 512, gpu_memory_utilization=0.90)
            outs = llm.generate(prompts, sp_eval)
            hits, trunc, toks = [], 0, 0
            for it, o in zip(test_items, outs):
                nt = len(o.outputs[0].token_ids)
                toks += nt
                if nt >= max_tokens_eval - 1:
                    trunc += 1
                hits.append(1 if _num_eq(_extract_gsm(o.outputs[0].text), it["gold"]) else 0)
            del llm
            gc.collect()
            torch.cuda.empty_cache()
            acc = round(100.0 * sum(hits) / len(hits), 2)
            tr = round(100.0 * trunc / len(hits), 1)
            at = round(toks / len(hits), 1)
            el = round(time.time() - vt0, 1)
            print(f"[R6] {v['id']} | GSM8K={acc:.2f}% ({sum(hits)}/{len(hits)}) | trunc={tr}% | avg_tok={at:.0f} | shift={var_norms[v['id']]:.5f} | {el}s", flush=True)
            eval_results.append({
                "id": v["id"], "title": v["title"], "lg": v["lg"], "lb": v["lb"],
                "norm_shift": var_norms[v["id"]], "n": len(hits), "correct": sum(hits),
                "acc_pct": acc, "trunc_pct": tr, "avg_tokens": at, "elapsed_s": el, "hits": hits,
            })

        hf_cache.commit()
        return {
            "n_paired_train": len(harvest["good"]),
            "results": eval_results,
            "total_elapsed_s": round(time.time() - t0, 1),
        }


def _mcnemar(ha: List[int], hb: List[int]) -> Dict[str, Any]:
    from scipy.stats import binomtest
    wins = sum(1 for a, b in zip(ha, hb) if a == 1 and b == 0)
    losses = sum(1 for a, b in zip(ha, hb) if a == 0 and b == 1)
    nd = wins + losses
    return {"wins_fixed": wins, "losses_forgot": losses, "net": wins - losses, "p_value": round(float(binomtest(wins, nd, 0.5).pvalue), 6) if nd else 1.0}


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

    with modal.enable_output():
        with app.run():
            remote = run_unlearn_experiment.remote()

    base = next(r for r in remote["results"] if r["id"] == "U-00")
    comps = {
        r["id"]: {"delta_pts": round(r["acc_pct"] - base["acc_pct"], 2), **_mcnemar(r["hits"], base["hits"])}
        for r in remote["results"] if r["id"] != "U-00"
    }
    est_usd = round((remote["total_elapsed_s"] / 3600.0) * A100_HOURLY_USD, 3)
    run_id = f"r6u_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    out_path = ROOT / "runs" / f"modal_round6_unlearn_{run_id}.json"
    out_path.write_text(json.dumps({
        "run_id": run_id, "run_type": "modal_round6_unlearn", "timestamp": datetime.now(timezone.utc).isoformat(),
        "base_model": "R4-M1 (sidr-math-1.5b-soup)", "n_paired_train": remote["n_paired_train"],
        "total_elapsed_s": remote["total_elapsed_s"], "est_cost_usd": est_usd,
        "comparisons_vs_base": comps, "results": remote["results"],
    }, indent=2), encoding="utf-8")

    print(f"\n=== ROUND 6 TARGETED FAILURE-UNLEARNING RESULTS ({out_path.name}) ===", flush=True)
    print(f"Paired train examples: {remote['n_paired_train']} | Elapsed: {remote['total_elapsed_s']}s | Est. cost: ~${est_usd:.3f}", flush=True)
    for r in remote["results"]:
        c = comps.get(r["id"])
        extra = f" | {c['delta_pts']:+.2f} pts (W={c['wins_fixed']} L={c['losses_forgot']} p={c['p_value']:.4f})" if c else " | BASE"
        print(f"  {r['id']} | GSM8K={r['acc_pct']:6.2f}% | trunc={r['trunc_pct']:4.1f}% | tok={r['avg_tokens']:5.0f} | shift={r['norm_shift']:.5f}{extra} | {r['title']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
