"""Dataset loading, exact Pareto frontier computation, anti-leak blinding, and dead-end dedup."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

DOMAIN_FILES = {
    "math": DATA_DIR / "math_lineage.json",
    "sql": DATA_DIR / "sql_lineage.json",
}

FORBIDDEN_LEAK_TOKENS: Tuple[str, ...] = (
    # Model families / names
    "DeepSeekMath",
    "DeepSeek-R1",
    "DeepSeek",
    "Qwen2.5-Math",
    "QwenCoder",
    "Qwen",
    "Llama-3.2",
    "Llama-3.1",
    "Llama-2",
    "Llama",
    "Phi-2",
    "Phi2",
    "GPT-Neo",
    "GPT-J",
    "WizardMath",
    "MetaMathQA",
    "MetaMath",
    "Llemma",
    "SmolLM2",
    "SmolLM",
    "Arctic-Text2SQL",
    "Arctic",
    "OmniSQL",
    "XiYanSQL",
    "SQLCoder",
    "RESDSQL",
    "CodeS",
    "PICARD",
    "T5-3B",
    "NSQL",
    "StarCoder",
    "CodeLlama",
    "Mistral",
    "Gemini",
    "Claude",
    # Labs / orgs / benchmark-era artifacts
    "Snowflake",
    "Alibaba",
    "Microsoft",
    "EleutherAI",
    "Defog",
    "Meta",
    "HuggingFace",
    "OpenAI",
    "Anthropic",
    "Dataherald",
    "SynSQL",
    "Proof-Pile",
    "Evol-Instruct",
    "The Pile",
    "FineWeb",
    # Release years
    "2021",
    "2022",
    "2023",
    "2024",
    "2025",
    "2026",
)

# Pre-compiled word-boundary regex patterns (case-insensitive)
_LEAK_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (tok, re.compile(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", re.IGNORECASE))
    for tok in FORBIDDEN_LEAK_TOKENS
]

_STOPWORDS: Set[str] = {
    "a", "an", "the", "of", "to", "for", "in", "on", "with", "by", "and", "or",
    "is", "are", "be", "as", "at", "it", "this", "that", "from", "into", "via",
    "model", "models", "candidate", "hypothesis", "core", "profile", "compute",
    "trade", "off", "key", "question", "stage", "using", "only", "no", "not",
    "more", "less", "than", "without", "all", "its", "their", "our", "can", "will",
    "per", "gb", "fp16", "bf16", "int4", "b", "m", "k", "params", "parameter",
    "parameters", "dense", "transformer", "decoder", "base", "post", "training",
    "pretraining", "inference", "general", "tiny", "small", "large", "massive",
}


def load_domain(domain: str) -> Dict[str, Any]:
    key = domain.lower().strip()
    if key not in DOMAIN_FILES:
        raise ValueError(f"Unknown domain '{domain}'. Expected one of: {sorted(DOMAIN_FILES)}")
    path = DOMAIN_FILES[key]
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def load_all_domains() -> Dict[str, Dict[str, Any]]:
    return {k: load_domain(k) for k in ("math", "sql")}


def compute_pareto_frontier(
    candidates: List[Dict[str, Any]],
    primary_metric: str,
    params_key: str = "params_b",
) -> List[Dict[str, Any]]:
    """Compute exact Pareto frontier (maximize primary_metric, minimize params_b) over real milestones."""
    valid: List[Dict[str, Any]] = []
    for c in candidates:
        if c.get("entry_type") != "real_model_milestone":
            continue
        score = c.get(primary_metric)
        params = c.get(params_key)
        if score is None or params is None:
            continue
        valid.append(c)

    frontier: List[Dict[str, Any]] = []
    for c in valid:
        c_score = float(c[primary_metric])
        c_params = float(c[params_key])
        dominated = False
        for o in valid:
            if o.get("id") == c.get("id"):
                continue
            o_score = float(o[primary_metric])
            o_params = float(o[params_key])
            if (o_params <= c_params and o_score >= c_score) and (
                o_params < c_params or o_score > c_score
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(
                {
                    "id": c.get("id"),
                    "name": c.get("name"),
                    "params_b": c_params,
                    "score": c_score,
                    "metric": primary_metric,
                }
            )
    frontier.sort(key=lambda x: (x["params_b"], -x["score"]))
    return frontier


def find_leak_tokens(text: str) -> List[str]:
    """Return any forbidden leak tokens detected in text (case-insensitive word-boundary match)."""
    if not text:
        return []
    found: List[str] = []
    seen: Set[str] = set()
    for tok, pat in _LEAK_PATTERNS:
        if pat.search(text):
            low = tok.lower()
            if low not in seen:
                seen.add(low)
                found.append(tok)
    return found


def sanitize_blinded_text(text: str) -> str:
    """Redact any forbidden leak tokens from text as a defensive fallback."""
    out = text or ""
    for _, pat in _LEAK_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def blind_card(cand: Dict[str, Any], strict: bool = True) -> str:
    """Return verified leak-free blinded description for a candidate."""
    text = (cand.get("blinded_card") or "").strip()
    if not text:
        raise ValueError(f"Candidate {cand.get('id')} is missing blinded_card")
    leaks = find_leak_tokens(text)
    if leaks:
        if strict:
            raise ValueError(
                f"Anti-leak audit failed for candidate {cand.get('id')}: found forbidden tokens {leaks}"
            )
        return sanitize_blinded_text(text)
    return text


def unblinded_card(cand: Dict[str, Any]) -> str:
    """Return unblinded description for a candidate (used only in unblinded hindsight control)."""
    text = (cand.get("unblinded_card") or "").strip()
    if not text:
        raise ValueError(f"Candidate {cand.get('id')} is missing unblinded_card")
    return text


def tokenize(text: str) -> Set[str]:
    """Normalize text into meaningful lowercase tokens for dead-end similarity checking."""
    if not text:
        return set()
    raw = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {t for t in raw if len(t) >= 2 and t not in _STOPWORDS and not t.isdigit()}


def jaccard_similarity(text_a: str, text_b: str) -> float:
    """Token Jaccard similarity in [0.0, 1.0]."""
    ta = tokenize(text_a)
    tb = tokenize(text_b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union else 0.0


def find_similar_dead_end(
    text: str,
    dead_ends: List[Dict[str, Any]],
    threshold: float = 0.45,
) -> Tuple[bool, float, Optional[Dict[str, Any]]]:
    """Check whether a proposed hypothesis is a near-duplicate of any recorded dead end."""
    best_sim = 0.0
    best_de: Optional[Dict[str, Any]] = None
    for de in dead_ends:
        sig = de.get("signature_text") or " ".join(
            [str(de.get("title", "")), str(de.get("mechanism", ""))]
        )
        sim = jaccard_similarity(text, sig)
        if sim > best_sim:
            best_sim = sim
            best_de = de
    return (best_sim >= threshold, round(best_sim, 4), best_de if best_sim >= threshold else None)
