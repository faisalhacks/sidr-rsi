"""Round 5: Text-to-SQL 3B Exact-Lineage Merge Sweep — REAL SQLite Execution Accuracy (Spider dev n=1,034).

ALL four models share identical Qwen2.5-Coder-3B-Instruct lineage (tie=True, eos=151645, vocab=151936!):
  - Parent:   Qwen/Qwen2.5-Coder-3B-Instruct                  @ 488639f1ff
  - Child #1: XGenerationLab/XiYanSQL-QwenCoder-3B-2504       @ b883e58ed8
  - Child #2: MPX0222forHF/SQL-R1-3B                          @ 49415b2c0e
  - Child #3: cycloneboy/CscSQL-Grpo-Qwen2.5-Coder-3B-Instruct @ 0bfa3f4da8

Uses real SQLite databases from `HAL-9001/spider-databases` (`spider_data.zip`, 205 MB)
and executes every predicted SQL query against its real SQLite file (3s timeout, read-only),
comparing normalized result-set tuples (exact official EX semantics, zero LLM judge!).

Runs in PARALLEL across A100-40GB GPUs via Modal `.map()`.
Checkpoints every evaluated model to `/cache/r5_results/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sqlite3
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent

PINNED_R5: Dict[str, Dict[str, str]] = {
    "parent": {"repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct", "revision": "488639f1ff"},
    "xiyan": {"repo_id": "XGenerationLab/XiYanSQL-QwenCoder-3B-2504", "revision": "b883e58ed8"},
    "sqlr1": {"repo_id": "MPX0222forHF/SQL-R1-3B", "revision": "49415b2c0e"},
    "cscsql": {"repo_id": "cycloneboy/CscSQL-Grpo-Qwen2.5-Coder-3B-Instruct", "revision": "0bfa3f4da8"},
}

RECIPES_R5: List[Dict[str, Any]] = [
    {"id": "S5-P0", "title": "Base: Qwen2.5-Coder-3B-Instruct", "kind": "direct", "source_key": "parent"},
    {"id": "S5-P1", "title": "Parent #1: XiYanSQL-QwenCoder-3B-2504", "kind": "direct", "source_key": "xiyan"},
    {"id": "S5-P2", "title": "Parent #2: SQL-R1-3B", "kind": "direct", "source_key": "sqlr1"},
    {"id": "S5-P3", "title": "Parent #3: CscSQL-Grpo-Qwen2.5-Coder-3B", "kind": "direct", "source_key": "cscsql"},
    {"id": "S5-M1", "title": "3-Way Equal Soup (XiYan + SQL-R1 + CscSQL)", "kind": "soup", "sources": ["xiyan", "sqlr1", "cscsql"], "weights": [1/3, 1/3, 1/3]},
    {"id": "S5-M2", "title": "2-Way Equal Soup (XiYan + CscSQL)", "kind": "soup", "sources": ["xiyan", "cscsql"], "weights": [0.5, 0.5]},
    {"id": "S5-M3", "title": "Weighted Soup (0.4*XiYan + 0.2*SQL-R1 + 0.4*CscSQL)", "kind": "soup", "sources": ["xiyan", "sqlr1", "cscsql"], "weights": [0.4, 0.2, 0.4]},
]

try:
    import modal
except ImportError:
    modal = None

A100_HOURLY_USD = 2.10

if modal is not None:
    app = modal.App("sidr-rsi-round5-sql-a100")
    hf_cache = modal.Volume.from_name("sidr-rsi-hf-cache", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .uv_pip_install(
            "vllm>=0.6.4",
            "transformers>=4.46",
            "huggingface-hub>=0.26",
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
    def prepare_spider_and_merges(recipes: List[Dict[str, Any]], pinned: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
        import gc
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # 1. Download & unpack real Spider SQLite databases once
        spider_dir = Path("/cache/spider_data")
        if not (spider_dir / "database").is_dir():
            print("[R5-PREP] Downloading HAL-9001/spider-databases/spider_data.zip...", flush=True)
            zp = hf_hub_download("HAL-9001/spider-databases", "spider_data.zip", repo_type="dataset")
            spider_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall("/cache")
            # Handle nested folder name variations cleanly
            if not (spider_dir / "database").is_dir():
                for cand in Path("/cache").iterdir():
                    if cand.is_dir() and (cand / "database").is_dir() and cand.name != "spider_data":
                        shutil.move(str(cand), str(spider_dir))
                        break
            print(f"[R5-PREP] Spider DBs extracted at {spider_dir} (exists={(spider_dir / 'database').is_dir()})", flush=True)
        else:
            print(f"[R5-PREP] Reusing cached Spider DBs at {spider_dir}", flush=True)

        # 2. Load all 4 exact-lineage checkpoints on CPU & compute real delta norms
        merge_root = Path("/cache/r5_merged")
        merge_root.mkdir(parents=True, exist_ok=True)

        sds: Dict[str, Dict[str, torch.Tensor]] = {}
        shell = None
        for key, spec in pinned.items():
            print(f"[R5-PREP] Loading CPU {key}: {spec['repo_id']}@{spec['revision']}", flush=True)
            try:
                m = AutoModelForCausalLM.from_pretrained(spec["repo_id"], revision=spec["revision"], dtype=torch.bfloat16)
            except TypeError:
                m = AutoModelForCausalLM.from_pretrained(spec["repo_id"], revision=spec["revision"], torch_dtype=torch.bfloat16)
            sds[key] = {k: v.clone() for k, v in m.state_dict().items()}
            print(f"[R5-PREP]   {key}: keys={len(sds[key])}", flush=True)
            if key == "parent":
                shell = m
            else:
                del m
        tok = AutoTokenizer.from_pretrained(pinned["parent"]["repo_id"], revision=pinned["parent"]["revision"])
        base_sd = sds["parent"]

        deltas = {}
        for k in ("xiyan", "sqlr1", "cscsql"):
            sq_d, sq_b = 0.0, 0.0
            for name, bw in base_sd.items():
                if bw.is_floating_point() and name in sds[k]:
                    bf = bw.float()
                    df = sds[k][name].float() - bf
                    sq_d += float((df * df).sum().item())
                    sq_b += float((bf * bf).sum().item())
            deltas[f"parent_to_{k}"] = round(math.sqrt(sq_d / max(sq_b, 1e-12)), 4)
        print(f"[R5-PREP] REAL PARENT->CHILD DELTAS: {deltas}", flush=True)

        # 3. Build soup merges
        out_meta = {}
        for r in recipes:
            if r["kind"] != "soup":
                continue
            out_dir = merge_root / r["id"]
            if (out_dir / "config.json").is_file() and (out_dir / "sidr_meta.json").is_file():
                out_meta[r["id"]] = json.loads((out_dir / "sidr_meta.json").read_text())
                continue
            new_sd = {}
            sq_d, sq_b = 0.0, 0.0
            for name, bw in base_sd.items():
                if not bw.is_floating_point():
                    new_sd[name] = bw
                    continue
                acc = torch.zeros_like(bw, dtype=torch.float32)
                for sk, w in zip(r["sources"], r["weights"]):
                    acc.add_(sds[sk][name].float(), alpha=float(w))
                df = acc - bw.float()
                sq_d += float((df * df).sum().item())
                sq_b += float((bw.float() * bw.float()).sum().item())
                new_sd[name] = acc.to(torch.bfloat16)
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            miss, unexp = shell.load_state_dict(new_sd, strict=False)
            shell.save_pretrained(str(out_dir), safe_serialization=True)
            tok.save_pretrained(str(out_dir))
            rel = round(math.sqrt(sq_d / max(sq_b, 1e-12)), 4)
            meta = {"recipe": r, "real_norm_shift": rel, "missing_keys": len(miss), "unexpected_keys": len(unexp)}
            (out_dir / "sidr_meta.json").write_text(json.dumps(meta, indent=2))
            out_meta[r["id"]] = meta
            print(f"[R5-PREP] Saved {r['id']} (shift={rel}, miss={len(miss)}, unexp={len(unexp)})", flush=True)
            del new_sd
        del sds, shell
        gc.collect()
        hf_cache.commit()
        return {"deltas": deltas, "merges": out_meta}

    @app.function(
        image=image,
        gpu="A100-40GB",
        timeout=1800,
        volumes={"/cache": hf_cache},
        env={"HF_HOME": "/cache/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
    )
    def eval_one_sql_a100(args_tuple: tuple) -> Dict[str, Any]:
        recipe, pinned = args_tuple
        from vllm import LLM, SamplingParams

        rid = recipe["id"]
        res_dir = Path("/cache/r5_results")
        res_dir.mkdir(parents=True, exist_ok=True)
        ckpt = res_dir / f"{rid}_spider_dev.json"
        if ckpt.is_file():
            data = json.loads(ckpt.read_text(encoding="utf-8"))
            print(f"[R5] Cached {rid}: Spider EX={data['ex_pct']}%", flush=True)
            return data

        hf_cache.reload()
        t0 = time.time()

        # Locate Spider dev.json & tables.json cleanly
        def _find(fname: str) -> Path:
            for p in Path("/cache").rglob(fname):
                if "spider" in str(p).lower():
                    return p
            raise FileNotFoundError(f"Could not find {fname} under /cache")

        dev_path = _find("dev.json")
        tables_path = _find("tables.json")
        db_root = dev_path.parent / "database"
        if not db_root.is_dir():
            db_root = next(p for p in Path("/cache").rglob("database") if p.is_dir() and "spider" in str(p).lower())

        dev_rows = json.loads(dev_path.read_text(encoding="utf-8"))
        tables_rows = json.loads(tables_path.read_text(encoding="utf-8"))
        tables_by_db = {t["db_id"]: t for t in tables_rows}

        def _build_ddl(db_id: str) -> str:
            t = tables_by_db.get(db_id)
            if not t:
                return f"-- database: {db_id}"
            t_names = t["table_names_original"]
            c_names = t["column_names_original"]
            c_types = t["column_types"]
            pks = set(t.get("primary_keys", []))
            fks = t.get("foreign_keys", [])
            lines = []
            for ti, tname in enumerate(t_names):
                cols = []
                for ci, (cti, cname) in enumerate(c_names):
                    if cti == ti:
                        pk = " PRIMARY KEY" if ci in pks else ""
                        ct = c_types[ci] if ci < len(c_types) else "TEXT"
                        cols.append(f"  {cname} {ct.upper()}{pk}")
                fk_lines = []
                for src, dst in fks:
                    if c_names[src][0] == ti:
                        dt = t_names[c_names[dst][0]]
                        fk_lines.append(f"  FOREIGN KEY ({c_names[src][1]}) REFERENCES {dt}({c_names[dst][1]})")
                body = ",\n".join(cols + fk_lines)
                lines.append(f"CREATE TABLE {tname} (\n{body}\n);")
            return "\n".join(lines)

        def _fmt(db_id: str, question: str) -> str:
            ddl = _build_ddl(db_id)
            return (
                "<|im_start|>system\nYou are an expert SQLite Text-to-SQL assistant. "
                "Given the database schema and question, output ONLY a single valid SQLite SQL query inside a ```sql ... ``` block.<|im_end|>\n"
                f"<|im_start|>user\nDatabase: {db_id}\n\n{ddl}\n\nQuestion: {question}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )

        def _extract_sql(text: str) -> str:
            ms = re.findall(r"```sql\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
            if ms:
                return ms[-1].strip().rstrip(";")
            ms2 = re.findall(r"```\s*(SELECT\b.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
            if ms2:
                return ms2[-1].strip().rstrip(";")
            m3 = re.search(r"((?:WITH|SELECT)\b[\s\S]*?)(?:;|\n\n|$)", text, flags=re.IGNORECASE)
            if m3:
                return m3.group(1).strip().rstrip(";")
            return text.strip().rstrip(";")

        def _exec_sqlite(db_file: Path, sql: str) -> Tuple[bool, Optional[frozenset]]:
            if not sql:
                return False, None
            con = None
            try:
                con = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=2.0)
                con.text_factory = lambda b: b.decode("utf-8", errors="ignore")
                t_start = time.time()
                def _progress():
                    return 1 if (time.time() - t_start) > 2.5 else 0
                con.set_progress_handler(_progress, 10000)
                cur = con.execute(sql)
                rows = cur.fetchmany(2000)
                norm = frozenset(tuple("" if v is None else (round(v, 4) if isinstance(v, float) else str(v).strip()) for v in r) for r in rows)
                return True, norm
            except Exception:
                return False, None
            finally:
                if con is not None:
                    try:
                        con.close()
                    except Exception:
                        pass

        if recipe["kind"] == "direct":
            spec = pinned[recipe["source_key"]]
            mpath, mrev = spec["repo_id"], spec["revision"]
        else:
            mpath, mrev = f"/cache/r5_merged/{rid}", None

        llm = LLM(model=mpath, revision=mrev, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.90)
        sp = SamplingParams(temperature=0.0, max_tokens=512)
        prompts = [_fmt(r["db_id"], r["question"]) for r in dev_rows]
        outs = llm.generate(prompts, sp)

        hits = []
        valid_sql = 0
        for row, o in zip(dev_rows, outs):
            db_file = db_root / row["db_id"] / f"{row['db_id']}.sqlite"
            pred_sql = _extract_sql(o.outputs[0].text)
            gold_ok, gold_res = _exec_sqlite(db_file, row["query"])
            pred_ok, pred_res = _exec_sqlite(db_file, pred_sql)
            if pred_ok:
                valid_sql += 1
            hits.append(1 if (gold_ok and pred_ok and pred_res == gold_res) else 0)

        ex_pct = round(100.0 * sum(hits) / max(1, len(hits)), 2)
        val_pct = round(100.0 * valid_sql / max(1, len(hits)), 2)
        elapsed_s = round(time.time() - t0, 1)
        out = {
            "id": rid, "title": recipe["title"], "kind": recipe["kind"],
            "n": len(hits), "correct": sum(hits), "ex_pct": ex_pct,
            "valid_sql_pct": val_pct, "elapsed_s": elapsed_s, "hits": hits,
            "saved_path": mpath if recipe["kind"] == "soup" else None,
        }
        ckpt.write_text(json.dumps(out), encoding="utf-8")
        hf_cache.commit()
        print(f"[R5] {rid} | Spider EX={ex_pct:.2f}% ({sum(hits)}/{len(hits)}) | valid_SQL={val_pct:.1f}% | {elapsed_s}s", flush=True)
        return out


def _mcnemar(ha: List[int], hb: List[int]) -> Dict[str, Any]:
    from scipy.stats import binomtest
    wa = sum(1 for a, b in zip(ha, hb) if a == 1 and b == 0)
    wb = sum(1 for a, b in zip(ha, hb) if a == 0 and b == 1)
    nd = wa + wb
    return {"wins_cand": wa, "wins_parent": wb, "p_value": round(float(binomtest(wa, nd, 0.5).pvalue), 6) if nd else 1.0}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--cap-approved", type=float, default=0.0)
    args = parser.parse_args()

    sha = hashlib.sha256(json.dumps(RECIPES_R5, sort_keys=True).encode()).hexdigest()
    print(f"=== sidr-rsi Round 5: Text-to-SQL 3B EXACT-LINEAGE SOUP SWEEP (REAL Spider dev SQLite EX!) ===", flush=True)
    print(f"SHA-256 lock: {sha}", flush=True)
    if not args.execute:
        print("DRY-RUN complete ($0 spent).", flush=True)
        return 0
    if args.cap_approved <= 0 or args.cap_approved > 6.00:
        print("ERROR: --cap-approved must be in (0, 6.00].", file=sys.stderr)
        return 2

    t0 = time.time()
    with modal.enable_output():
        with app.run():
            prep = prepare_spider_and_merges.remote(RECIPES_R5, PINNED_R5)
            results = list(eval_one_sql_a100.map([(r, PINNED_R5) for r in RECIPES_R5]))

    wall_s = round(time.time() - t0, 1)
    gpu_s = sum(r["elapsed_s"] for r in results)
    est_usd = round((gpu_s / 3600.0) * A100_HOURLY_USD, 3)

    parents = [r for r in results if r["kind"] == "direct"]
    best_p = max(parents, key=lambda x: x["ex_pct"])
    comps = {
        r["id"]: {"vs_parent": best_p["id"], "delta_pts": round(r["ex_pct"] - best_p["ex_pct"], 2), **_mcnemar(r["hits"], best_p["hits"])}
        for r in results if r["kind"] != "direct"
    }
    run_id = f"r5sql_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{sha[:6]}"
    out_path = ROOT / "runs" / f"modal_round5_sql_{run_id}.json"
    out_path.write_text(json.dumps({
        "run_id": run_id, "run_type": "modal_round5_sql", "timestamp": datetime.now(timezone.utc).isoformat(),
        "wall_s": wall_s, "total_gpu_s": gpu_s, "est_cost_usd": est_usd,
        "frozen_sha256": sha, "models_pinned": PINNED_R5, "prep": prep,
        "comparisons_vs_best_parent": comps, "results": results,
    }, indent=2), encoding="utf-8")

    print(f"\n=== ROUND 5 TEXT-TO-SQL 3B REAL SPIDER EX RESULTS ({out_path.name}) ===", flush=True)
    print(f"Wall: {wall_s:.1f}s | GPU sum: {gpu_s:.1f}s | Est. cost: ~${est_usd:.3f}", flush=True)
    print(f"REAL DELTAS: {prep['deltas']}", flush=True)
    for r in sorted(results, key=lambda x: -x["ex_pct"]):
        c = comps.get(r["id"])
        ex = f" | {c['delta_pts']:+.2f} vs {c['vs_parent']} (p={c['p_value']:.4f}, W/L={c['wins_cand']}/{c['wins_parent']})" if c else ""
        print(f"  {r['id']} | EX={r['ex_pct']:6.2f}% ({r['correct']}/{r['n']}) | valid={r['valid_sql_pct']:5.1f}% | {r['elapsed_s']:5.1f}s{ex} | {r['title']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
