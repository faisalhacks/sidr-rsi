"""Zero-dependency stdio MCP server exposing sidr-rsi pre-flight guards and hypothesis selection.

Compatible with Claude Code, Antigravity, Cursor, Codex, and any stdio MCP client.
Prevents wasted LLM context tokens and broken GPU runs by letting agents call deterministic
sidr-rsi tools BEFORE writing code or launching experiments.

Tools exposed:
  - sidr_detect_antipatterns: catch buzzword-dressed failure modes (syntax-only SQL RL, cross-tokenizer avg, etc.)
  - sidr_preflight_merge:     audit HF model config compatibility (tie_word_embeddings, eos, vocab, arch, sibling gap rule!)
  - sidr_rank_hypotheses:     run fuzzy / game / genetic / hybrid selection with reproducible seeds
  - sidr_dead_ends:           search pre-seeded 2021-2026 failure ledger (Math & Text-to-SQL)
  - sidr_freeze_experiment:   produce canonical SHA-256 pre-registration lock BEFORE executing evals

Run:
  python sidr_mcp.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sidr.council import ANTI_PATTERN_REASONS, detect_anti_patterns
from sidr.datasets import DATA_DIR
from sidr.research_scout import scout_brief
from sidr.selection import select_survivors
from sidr.weight_ops import check_config_compatibility

PROTOCOL_VERSION = "2024-11-05"


def _fetch_hf_config(repo_id: str) -> Dict[str, Any]:
    url = f"https://huggingface.co/{repo_id}/raw/main/config.json"
    req = urllib.request.Request(url, headers={"User-Agent": "sidr-rsi-mcp"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


TOOLS: List[Dict[str, Any]] = [
    {
        "name": "sidr_detect_antipatterns",
        "description": "Deterministically detect known LLM research dead ends (syntax-only SQL RL, cross-tokenizer weight averaging, unverified self-play, answer-only math SFT, raw DDL dump, tiny LoRA on weak base) even when disguised with buzzwords like GRPO.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Hypothesis title and mechanism text"}},
            "required": ["text"],
        },
    },
    {
        "name": "sidr_preflight_merge",
        "description": "Audit two or more Hugging Face model repos (or raw config dicts) BEFORE merging weights. Checks hidden_size, layers, vocab_size, architecture, tie_word_embeddings (catches R1-Distill 25.59% untied lm_head trap!), eos_token_id, and applies sidr-rsi's empirical soup boundary rule (only soup same-basin peers within <=4 pts!).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_ids": {"type": "array", "items": {"type": "string"}, "description": "Hugging Face repo IDs to check"},
                "parent_scores": {"type": "array", "items": {"type": "number"}, "description": "Optional benchmark scores for each candidate to check the <=4 pt equal-soup boundary rule"},
                "delta_norms": {"type": "array", "items": {"type": "number"}, "description": "Optional real ||W_child-W_parent||/||W_parent|| norms (warns against TIES trim inside <0.01 RLVR basins)"},
            },
            "required": ["repo_ids"],
        },
    },
    {
        "name": "sidr_rank_hypotheses",
        "description": "Rank and prune candidate research hypotheses using sidr-rsi's deterministic selection engine (consensus | fuzzy | game | genetic | hybrid) with reproducible seeds and 4-axis rubric weights.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "nodes": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of hypothesis dicts ({node_id, title, mechanism, params_b, votes:[{role,score,kill,rationale}]})",
                },
                "k": {"type": "integer", "default": 2},
                "method": {"type": "string", "enum": ["consensus", "fuzzy", "game", "genetic", "hybrid"], "default": "hybrid"},
                "seed": {"type": "integer", "default": 42},
                "prune_threshold": {"type": "number", "default": 5.8},
                "max_params_b": {"type": "number", "default": 3.5},
            },
            "required": ["nodes"],
        },
    },
    {
        "name": "sidr_dead_ends",
        "description": "List verified failure modes and control dead ends from sidr-rsi's 2021-2026 Math and Text-to-SQL lineage DAGs so agents avoid repeating known traps.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "domain": {"type": "string", "enum": ["math", "sql", "all"], "default": "all"},
            },
        },
    },
    {
        "name": "sidr_freeze_experiment",
        "description": "Compute a canonical SHA-256 pre-registration lock for ranked hypotheses before executing any real benchmark/GPU run (prevents post-hoc cherry-picking).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "recipes": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["recipes"],
        },
    },
    {
        "name": "sidr_scout_prior_art",
        "description": "Fetch live arXiv papers, OpenAlex citation-ranked papers, and Hugging Face model configs (tie_word_embeddings, eos, vocab, base_model_tag) BEFORE designing or branching hypotheses.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "repo_ids": {"type": "array", "items": {"type": "string"}},
                "max_results": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
]


def _handle_tool_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "sidr_detect_antipatterns":
        text = str(args.get("text", ""))
        hits = detect_anti_patterns(text)
        return {
            "ok": True,
            "veto": len(hits) > 0,
            "anti_patterns": [{"tag": h, "reason": ANTI_PATTERN_REASONS.get(h, h)} for h in hits],
        }

    if name == "sidr_preflight_merge":
        repo_ids = list(args.get("repo_ids", []))
        if len(repo_ids) < 2:
            return {"ok": False, "error": "Provide at least 2 repo_ids."}
        configs: Dict[str, Dict[str, Any]] = {}
        fetch_errors: Dict[str, str] = {}
        for rid in repo_ids:
            try:
                configs[rid] = _fetch_hf_config(rid)
            except Exception as exc:
                fetch_errors[rid] = str(exc)
        compat = check_config_compatibility(configs)
        recommendations: List[str] = []
        scores = args.get("parent_scores")
        if scores and len(scores) >= 2:
            spread = max(scores) - min(scores)
            if spread > 4.0:
                recommendations.append(
                    f"SOUP_BOUNDARY_WARN: parent score spread is {spread:.2f} pts (>4.0). Equal Soup dragged XiYanSQL down -4.84..-5.90 pts in Round 5 when spread was 9-10 pts. Keep the dominant model or narrow to <=4 pt peers."
                )
            else:
                recommendations.append(
                    f"SOUP_BOUNDARY_OK: parent score spread is {spread:.2f} pts (<=4.0). Equal Model Soup succeeded in Round 4b (R4-M1: +4.00 vs DeepScaleR, +3.20 vs JustRL, shortest tokens)."
                )
        deltas = args.get("delta_norms")
        if deltas and max(deltas) < 0.01:
            recommendations.append(
                "TIES_TRIM_WARN: max ||Delta||/||W|| < 0.01 (tight RLVR mode basin). Use Equal Soup — TIES 50% trim dropped 4K MATH-500 by -10.0 pts (p<0.0001) in Round 4."
            )
        if deltas and max(deltas) > 0.35:
            recommendations.append(
                "WRONG_PARENT_WARN: ||Delta||/||W|| > 0.35 indicates wrong base anchor or heavy full-weight divergence (Round 1/2 wrong-parent TIES collapsed 80% -> 2%)."
            )
        return {
            "ok": True,
            "compatible": compat["compatible"] and not fetch_errors,
            "issues": compat["issues"],
            "warnings": compat["warnings"],
            "fetch_errors": fetch_errors,
            "recommendations": recommendations,
        }

    if name == "sidr_rank_hypotheses":
        res = select_survivors(
            args.get("nodes", []),
            k=int(args.get("k", 2)),
            method=str(args.get("method", "hybrid")),
            seed=int(args.get("seed", 42)),
            prune_threshold=float(args.get("prune_threshold", 5.8)),
            max_params_b=float(args.get("max_params_b", 3.5)),
        )
        return {"ok": True, "selection": res}

    if name == "sidr_dead_ends":
        dom = str(args.get("domain", "all")).lower()
        doms = ["math", "sql"] if dom == "all" else [dom]
        out = []
        for d in doms:
            fp = DATA_DIR / f"{d}_lineage_2021_2026.json"
            if fp.is_file():
                data = json.loads(fp.read_text(encoding="utf-8"))
                for n in data.get("nodes", []):
                    if n.get("entry_type") in ("documented_failure", "control_dead_end"):
                        out.append({
                            "domain": d,
                            "id": n.get("id"),
                            "name": n.get("name"),
                            "entry_type": n.get("entry_type"),
                            "anti_patterns": n.get("mechanism_anti_patterns", []),
                            "failure_reason": n.get("failure_reason", ""),
                        })
        return {"ok": True, "count": len(out), "dead_ends": out}

    if name == "sidr_freeze_experiment":
        recipes = args.get("recipes", [])
        canonical = json.dumps(recipes, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return {
            "ok": True,
            "sha256": hashlib.sha256(canonical).hexdigest(),
            "recipe_count": len(recipes),
        }

    if name == "sidr_scout_prior_art":
        data = scout_brief(
            str(args.get("query", "")),
            repo_ids=list(args.get("repo_ids", []) or []),
            max_results=int(args.get("max_results", 5)),
        )
        return {"ok": True, **data}

    return {"ok": False, "error": f"Unknown tool: {name}"}


def _send(obj: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}

        if method == "initialize":
            _send({
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "sidr-rsi", "version": "1.0.0"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            tname = params.get("name", "")
            targs = params.get("arguments") or {}
            try:
                payload = _handle_tool_call(tname, targs)
                _send({
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "isError": not payload.get("ok", True),
                    },
                })
            except Exception as exc:
                _send({
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)})}],
                        "isError": True,
                    },
                })
        elif mid is not None:
            _send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
