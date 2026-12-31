"""Mathematically rigorous pruning, rubric decomposition, and survivor selection for sidr-rsi.

Dependency-light standalone module (Python stdlib + numpy only).
Supports five interchangeable selection & ablation strategies:
    consensus | fuzzy | game | genetic | hybrid

Core components:
1. Multi-axis rubric decomposition (validity, verifiability, efficiency, novelty)
2. Mamdani fuzzy logic inference with explicit IF-THEN rules & 101-point centroid defuzzification
3. Game-theory strategyproof council aggregation + minimax-regret & pairwise dominance tournament
4. NSGA-II-style non-dominated sorting, crowding distance, crossover planning & mutation scheduling
5. Unified `select_survivors(...)` dispatcher returning clean JSON-serializable dicts
"""

from __future__ import annotations

import math
import random
import re
import statistics
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RUBRIC_AXES: Tuple[str, ...] = ("validity", "verifiability", "efficiency", "novelty")

DEFAULT_RUBRIC_WEIGHTS: Dict[str, float] = {
    "validity": 0.35,
    "verifiability": 0.25,
    "efficiency": 0.25,
    "novelty": 0.15,
}

VALID_METHODS: Tuple[str, ...] = ("consensus", "fuzzy", "game", "genetic", "hybrid")

MUTATION_OPS: Tuple[str, ...] = (
    "tighten_verifier",
    "reduce_params_quant",
    "swap_data_curriculum",
    "add_tool_loop",
    "ablate_component",
)

ROLE_AGGREGATION_WEIGHTS: Dict[str, float] = {
    "Methodologist Rev2": 0.26,
    "Systems Auditor": 0.24,
    "Chair": 0.20,
    "Architect": 0.16,
    "Prior-Art Critic": 0.14,
}

_STOPWORDS: Set[str] = {
    "a", "an", "the", "of", "to", "for", "in", "on", "with", "by", "and", "or",
    "is", "are", "be", "as", "at", "it", "this", "that", "from", "into", "via",
    "model", "models", "using", "only", "no", "not", "without", "all", "its",
    "their", "our", "can", "will", "per", "gb", "params", "parameter", "parameters",
    "base", "training", "method", "recipe", "approach", "hypothesis", "candidate",
}

_MECHANISM_TAG_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("schema_repr", ("schema linking", "schema-linking", "column pruning", "foreign key", "foreign-key", "sample value", "cell value", "ddl pruning", "table linking", "m-schema", "schema representation")),
    ("execution_dpo", ("execution dpo", "execution-guided dpo", "execution preference", "dpo", "preference optimization", "result-set preference")),
    ("verifiable_rl", ("grpo", "ppo", "verifiable rl", "rlvr", "result-set", "row equivalence", "execution equivalence", "execution reward", "verifier reward", "outcome reward", "reinforcement learning")),
    ("tool_integrated", ("python interpreter", "tool-integrated", "tool loop", "calculator", "code execution", "sandbox", "self-debug", "execution feedback", "retry loop", "multi-turn")),
    ("distillation", ("distill", "teacher", "synthetic trace", "reasoning trace", "frontier trace", "cot distillation")),
    ("rejection_sampling", ("rejection sampling", "rft", "best-of-n", "mcts", "self-consistency", "majority vote", "rerank", "candidate selection")),
    ("data_curation", ("curated", "curriculum", "data mixture", "dedup", "synthetic data", "high-density", "difficulty scheduling", "multi-stage")),
    ("quantization_pruning", ("int4", "int8", "fp8", "awq", "gptq", "qlora", "quantiz", "prun", "sparse", "kv cache", "distill-quant")),
    ("weight_merge", ("merge", "slerp", "ties", "dare", "model soup", "weight average", "linearly average")),
    ("lora_sft", ("lora", "adapter", "peft")),
    ("syntax_only", ("syntax-only", "syntax only", "syntax verification", "parser validity", "compile-only")),
)

_VERIFIABLE_POS_CUES: Tuple[str, ...] = (
    "result-set", "result set", "row equivalence", "execution equivalence", "exact match",
    "exact result", "gold query", "gold answer", "live database", "sqlite", "postgres",
    "python interpreter", "executable python", "sympy", "unit test", "deterministic verifier",
    "execution feedback", "compiler", "assertion", "kill if", "kill criterion", "ablation",
    "pass@1", "pass@", "ex accuracy", "gsm8k", "math-500", "bird", "spider", "sandbox",
    "held-out", "benchmark", "automated check", "symbolic check", "ground-truth",
    "ground truth", "row-set", "returned rows", "numerical tolerance", "threshold",
)

_VERIFIABLE_NEG_CUES: Tuple[str, ...] = (
    "syntax-only", "syntax only", "syntax verification", "parse validity", "compile-only",
    "no verifier", "no external verifier", "zero external", "unverified", "own perplexity",
    "own confidence", "own log-probability", "no execution check", "no result-set",
    "no ground-truth", "no ground truth", "no checker", "vibe", "subjective",
    "zero verification", "without comparing returned rows", "without execution",
)

_EFFICIENCY_POS_CUES: Tuple[str, ...] = (
    "int4", "fp8", "awq", "gptq", "qlora", "lora", "quant", "sparse", "moe",
    "prune", "compact", "flash", "kv cache", "distill", "small", "efficient",
    "cpu", "single gpu", "24gb", "16gb", "12gb", "8gb", "lightweight",
)

_EFFICIENCY_NEG_CUES: Tuple[str, ...] = (
    "unfiltered ddl", "full unfiltered database dump", "exhaustive grid",
    "pretrain from scratch", "trillion token", "100b", "70b", "full fine-tune",
)

_NOVELTY_POS_CUES: Tuple[str, ...] = (
    "decoupled", "hybrid", "orthogonal", "complementary", "curriculum", "counterfactual",
    "multi-stage", "execution-guided", "verifiable", "cross-domain", "progressive",
    "dual-branch", "cascaded", "adaptive", "dynamic", "structured",
)

_NOVELTY_NEG_CUES: Tuple[str, ...] = (
    "vanilla sft", "naive", "raw ddl", "rank-4", "r=4", "baseline only",
    "copy of", "duplicate", "identical", "repeat", "answer-only",
)

_GRID_Z: np.ndarray = np.linspace(0.0, 10.0, 101)
_INF_SENTINEL: float = 999.0


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _clamp(val: float, lo: float = 0.0, hi: float = 10.0) -> float:
    if not math.isfinite(val):
        return lo
    return max(lo, min(hi, float(val)))


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _json_float(val: float, digits: int = 4, inf_sentinel: float = _INF_SENTINEL) -> float:
    if math.isnan(val):
        return 0.0
    if math.isinf(val):
        return inf_sentinel if val > 0 else -inf_sentinel
    return round(float(val), digits)


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _tokenize(text: str) -> Set[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9_-]{1,}", (text or "").lower())
    return {tok for tok in tokens if tok not in _STOPWORDS}


def token_jaccard(text_a: str, text_b: str) -> float:
    """Compute token Jaccard similarity in [0, 1] between two texts."""
    ta = _tokenize(text_a)
    tb = _tokenize(text_b)
    if not ta or not tb:
        return 0.0
    union = ta | tb
    return len(ta & tb) / len(union) if union else 0.0


def infer_mechanism_tags(text: str, mutation_type: str = "") -> List[str]:
    """Infer canonical mechanism tags from candidate text and optional mutation_type."""
    blob = f"{mutation_type} {text}".lower()
    tags: List[str] = []
    for tag, patterns in _MECHANISM_TAG_PATTERNS:
        if any(p in blob for p in patterns):
            tags.append(tag)
    if not tags:
        mt = (mutation_type or "").strip().lower().replace(" ", "_").replace("-", "_")
        if mt and mt not in ("root", "proposed", "mutation", "default"):
            tags.append(mt)
        else:
            tags.append("general_sft")
    return tags


def primary_mechanism_tag(text: str, mutation_type: str = "") -> str:
    """Return the dominant canonical mechanism tag for diversity/crossover pairing."""
    return infer_mechanism_tags(text, mutation_type)[0]


def _detect_local_anti_patterns(text: str) -> List[str]:
    """Lightweight standalone anti-pattern detection (mirrors sidr.council signatures)."""
    t = (text or "").lower()
    if not t.strip():
        return []
    hits: List[str] = []

    sql_ctx = any(k in t for k in ("sql", "sqlite", "postgres", "bird", "spider", "query"))
    syntax_only = any(
        k in t
        for k in (
            "syntax verification", "syntax-only", "syntax only", "syntax reward",
            "syntax-based reward", "syntax validity reward", "parser validity",
            "parse validity", "compile-only", "parses cleanly", "only sql syntax",
            "only syntax", "sql syntax rl", "syntax-level reward",
        )
    )
    rl_ctx = any(k in t for k in ("rl", "grpo", "ppo", "reinforcement", "reward", "verif", "dpo"))
    explicit_no_exec = any(
        k in t
        for k in (
            "zero verification of returned rows", "without comparing returned rows",
            "no result-set", "no execution equivalence", "without execution",
            "no live execution", "no row", "no gold query",
        )
    )
    has_exec_equiv = (not explicit_no_exec) and any(
        k in t
        for k in (
            "result-set", "result set", "row equivalence", "row-set", "output equivalence",
            "returned rows", "execution equivalence", "execution-result equivalence",
            "gold query output", "exact result match", "live database result",
            "compare returned",
        )
    )
    if sql_ctx and rl_ctx and syntax_only and not has_exec_equiv:
        hits.append("syntax_only_sql_rl")

    avg_phrase = any(
        k in t
        for k in (
            "average raw", "linearly average", "weight averaging", "weight soup",
            "model soup", "0.5*a + 0.5*b", "averaging raw", "raw parameter tensors",
            "merge raw weights",
        )
    )
    mismatch = any(
        k in t
        for k in (
            "different tokenizer", "distinct tokenizer", "cross-tokenizer",
            "different architecture", "distinct architecture", "different vocab",
            "distinct vocab", "without layer alignment", "unaligned",
            "independently initialized",
        )
    ) or ("phi-2" in t and "llama" in t)
    if avg_phrase and mismatch:
        hits.append("cross_tokenizer_weight_avg")

    self_play = any(
        k in t
        for k in (
            "self-play", "self-training", "self training", "own math traces",
            "own reasoning traces", "self-generated traces",
        )
    )
    unverif = any(
        k in t
        for k in (
            "unverified", "no verifier", "no external verifier", "zero external",
            "no ground-truth", "no ground truth", "own log-probability",
            "own perplexity", "own confidence", "purely by its own", "no checker",
        )
    )
    if self_play and unverif:
        hits.append("unverified_self_play")

    no_cot = any(
        k in t
        for k in (
            "answer-only", "answer only", "strip all chain-of-thought",
            "stripping all chain-of-thought", "remove all intermediate derivation",
            "no cot scratchpad", "zero scratchpad", "single decoding step",
            "only the final integer", "without intermediate tokens", "no chain-of-thought",
        )
    )
    neg_tool = any(k in t for k in ("no calculator", "without calculator", "no python", "without python", "no tool", "zero tool"))
    has_tool = (not neg_tool) and any(k in t for k in ("python interpreter", "executable python", "calculator", "tool-integrated"))
    if no_cot and not has_tool:
        hits.append("answer_only_no_scratchpad")

    raw_ddl = any(
        k in t
        for k in (
            "raw ddl", "raw unfiltered ddl", "raw create table",
            "full unfiltered database dump", "entire raw create table dump", "unfiltered ddl",
        )
    )
    no_link = any(
        k in t
        for k in (
            "no schema linking", "zero schema linking", "no relevance filtering",
            "no column pruning", "without pruning", "no sample values",
            "no example cell", "no foreign key", "no foreign-key",
            "zero-shot greedy", "no execution check",
        )
    )
    if raw_ddl and no_link:
        hits.append("raw_ddl_no_linking")

    tiny_rank = bool(re.search(r"\b(?:rank[- ]?4|r\s*=\s*4)\b", t))
    lora_tok = any(k in t for k in ("lora", "adapter"))
    weak_base = any(
        k in t
        for k in (
            "untuned", "weak base", "weak general base", "500 general",
            "500 random", "non-math base", "no synthetic reasoning", "no math corpus",
        )
    )
    if tiny_rank and lora_tok and weak_base:
        hits.append("tiny_lora_weak_base")

    return hits


def _extract_vote_dict(v: Any) -> Dict[str, Any]:
    return {
        "role": str(_get_field(v, "role", "Unknown")).strip(),
        "score": _clamp(_safe_float(_get_field(v, "score", 5.0), 5.0), 0.0, 10.0),
        "confidence": _clamp(_safe_float(_get_field(v, "confidence", 0.7), 0.7), 0.0, 1.0),
        "kill_flag": bool(_get_field(v, "kill_flag", False)),
        "rationale": str(_get_field(v, "rationale", "") or ""),
    }


def _match_canonical_role(role: str) -> str:
    low = (role or "").strip().lower()
    if "rev2" in low or "method" in low or "reviewer" in low:
        return "Methodologist Rev2"
    if "system" in low or "audit" in low:
        return "Systems Auditor"
    if "chair" in low:
        return "Chair"
    if "arch" in low:
        return "Architect"
    if "prior" in low or "critic" in low:
        return "Prior-Art Critic"
    return role


def _node_text(node: Any) -> str:
    parts = [
        _get_field(node, "title", ""),
        _get_field(node, "name", ""),
        _get_field(node, "mechanism", ""),
        _get_field(node, "base_model", ""),
        _get_field(node, "mutation_type", ""),
        _get_field(node, "verification_plan", ""),
        _get_field(node, "kill_criterion", ""),
        _get_field(node, "expected_gain", ""),
        _get_field(node, "card", ""),
        _get_field(node, "description", ""),
        _get_field(node, "text", ""),
    ]
    return " ".join(str(p).strip() for p in parts if p).strip()


def _node_id(node: Any, fallback_idx: int) -> str:
    nid = _get_field(node, "node_id", None) or _get_field(node, "id", None)
    return str(nid) if nid is not None and str(nid) != "" else f"node_{fallback_idx}"


def normalize_rubric_weights(
    weights: Optional[Union[Mapping[str, Any], str]] = None,
) -> Dict[str, float]:
    """Normalize custom rubric weights to sum to 1.0.

    Accepts None (default), a mapping {axis: weight}, or a comma-separated string
    such as ``"validity=0.4,verifiability=0.2,efficiency=0.25,novelty=0.15"``.
    """
    if weights is None:
        return dict(DEFAULT_RUBRIC_WEIGHTS)

    parsed: Dict[str, float] = {}
    if isinstance(weights, str):
        raw = weights.strip()
        if not raw:
            return dict(DEFAULT_RUBRIC_WEIGHTS)
        for pair in raw.split(","):
            if "=" not in pair:
                continue
            k, v = pair.split("=", 1)
            key = k.strip().lower()
            if key in RUBRIC_AXES:
                parsed[key] = max(0.0, _safe_float(v.strip(), 0.0))
    elif isinstance(weights, Mapping):
        for axis in RUBRIC_AXES:
            if axis in weights:
                parsed[axis] = max(0.0, _safe_float(weights[axis], 0.0))
            elif axis in DEFAULT_RUBRIC_WEIGHTS:
                parsed[axis] = 0.0
    else:
        return dict(DEFAULT_RUBRIC_WEIGHTS)

    total = sum(parsed.get(a, 0.0) for a in RUBRIC_AXES)
    if total <= 1e-12:
        return dict(DEFAULT_RUBRIC_WEIGHTS)
    return {a: round(parsed.get(a, 0.0) / total, 6) for a in RUBRIC_AXES}


# ---------------------------------------------------------------------------
# 1. Multi-Axis Rubric Decomposition
# ---------------------------------------------------------------------------


@dataclass
class RubricScores:
    """Four-axis mechanistic evaluation rubric in [0, 10]."""

    validity: float
    verifiability: float
    efficiency: float
    novelty: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "validity": round(_clamp(self.validity), 4),
            "verifiability": round(_clamp(self.verifiability), 4),
            "efficiency": round(_clamp(self.efficiency), 4),
            "novelty": round(_clamp(self.novelty), 4),
        }

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (
            _clamp(self.validity),
            _clamp(self.verifiability),
            _clamp(self.efficiency),
            _clamp(self.novelty),
        )

    def weighted_sum(self, weights: Optional[Union[Mapping[str, Any], str]] = None) -> float:
        w = normalize_rubric_weights(weights)
        d = self.to_dict()
        return round(sum(w[a] * d[a] for a in RUBRIC_AXES), 4)


def _coerce_rubric(axes: Union[RubricScores, Mapping[str, Any], Sequence[float]]) -> RubricScores:
    if isinstance(axes, RubricScores):
        return axes
    if isinstance(axes, Mapping):
        return RubricScores(
            validity=_clamp(_safe_float(axes.get("validity", 5.0), 5.0)),
            verifiability=_clamp(_safe_float(axes.get("verifiability", 5.0), 5.0)),
            efficiency=_clamp(_safe_float(axes.get("efficiency", 5.0), 5.0)),
            novelty=_clamp(_safe_float(axes.get("novelty", 5.0), 5.0)),
        )
    if len(axes) >= 4:
        return RubricScores(
            validity=_clamp(_safe_float(axes[0], 5.0)),
            verifiability=_clamp(_safe_float(axes[1], 5.0)),
            efficiency=_clamp(_safe_float(axes[2], 5.0)),
            novelty=_clamp(_safe_float(axes[3], 5.0)),
        )
    raise ValueError("axes must be a RubricScores, mapping with 4 rubric keys, or length-4 sequence.")


def extract_rubric_axes(
    votes: Optional[Sequence[Any]],
    text: str,
    params_b: float,
    max_params_b: float = 3.5,
    *,
    anti_patterns: Optional[Sequence[str]] = None,
    prior_texts: Optional[Sequence[str]] = None,
    dead_end_texts: Optional[Sequence[str]] = None,
    kill_criterion: str = "",
    verification_plan: str = "",
) -> RubricScores:
    """Decompose a hypothesis into 4 rubric axes in [0, 10]: validity, verifiability, efficiency, novelty."""
    full_text = " ".join(x for x in (text, verification_plan, kill_criterion) if x).strip()
    low = full_text.lower()
    detected_ap = (
        list(anti_patterns)
        if anti_patterns is not None
        else _detect_local_anti_patterns(full_text)
    )

    parsed_votes = [_extract_vote_dict(v) for v in (votes or [])]
    by_role: Dict[str, Dict[str, Any]] = {}
    for pv in parsed_votes:
        by_role[_match_canonical_role(pv["role"])] = pv
    all_scores = [pv["score"] for pv in parsed_votes]
    mean_score = statistics.fmean(all_scores) if all_scores else 5.5
    stdev_score = statistics.pstdev(all_scores) if len(all_scores) >= 2 else 0.0

    # --- Axis 1: Validity (mechanistic soundness, anchored by Systems Auditor + Methodologist Rev2) ---
    if parsed_votes:
        role_val_weights = {
            "Systems Auditor": 0.35,
            "Methodologist Rev2": 0.35,
            "Chair": 0.15,
            "Architect": 0.10,
            "Prior-Art Critic": 0.05,
        }
        w_sum = 0.0
        s_sum = 0.0
        for rname, rw in role_val_weights.items():
            if rname in by_role:
                s_sum += rw * by_role[rname]["score"]
                w_sum += rw
        validity = (s_sum / w_sum) if w_sum > 0 else mean_score
        validity -= 0.25 * stdev_score

        sa = by_role.get("Systems Auditor")
        mr = by_role.get("Methodologist Rev2")
        if sa and sa["kill_flag"] and sa["score"] <= 4.5:
            validity -= 1.8
        if mr and mr["kill_flag"] and mr["score"] <= 4.5:
            validity -= 1.8
        if (sa and sa["kill_flag"]) and (mr and mr["kill_flag"]):
            validity = min(validity, 2.4)
    else:
        validity = 5.8

    if detected_ap:
        validity = min(validity - 2.5, 2.2)

    # --- Axis 2: Verifiability (deterministic/executable verifier or checkable kill criterion) ---
    pos_hits = sum(1 for cue in _VERIFIABLE_POS_CUES if cue in low)
    neg_hits = sum(1 for cue in _VERIFIABLE_NEG_CUES if cue in low)
    has_numeric_kill = bool(
        re.search(r"(?:kill|stop|prune|abort|reject).{0,35}(?:<|<=|>|>=|\d+\s*%|\d+\.\d+)", low)
    )
    has_kill_plan = bool(kill_criterion.strip()) or ("kill criterion" in low) or ("kill if" in low)
    verif_text_score = 4.6 + min(4.2, pos_hits * 0.95) - min(4.5, neg_hits * 1.9)
    if has_kill_plan:
        verif_text_score += 0.65
    if has_numeric_kill:
        verif_text_score += 0.85
    verif_text_score = _clamp(verif_text_score)

    if "syntax_only_sql_rl" in detected_ap or "unverified_self_play" in detected_ap:
        verif_text_score = min(verif_text_score, 1.8)
    elif detected_ap:
        verif_text_score = min(verif_text_score, 3.6)

    if parsed_votes:
        mr = by_role.get("Methodologist Rev2")
        ch = by_role.get("Chair")
        council_verif = (
            (0.65 * mr["score"] + 0.35 * ch["score"])
            if (mr and ch)
            else (mr["score"] if mr else mean_score)
        )
        verifiability = 0.62 * verif_text_score + 0.38 * council_verif
        if mr and mr["kill_flag"] and mr["score"] <= 3.5:
            verifiability = min(verifiability, 3.2)
    else:
        verifiability = verif_text_score

    if "syntax_only_sql_rl" in detected_ap or "unverified_self_play" in detected_ap:
        verifiability = min(verifiability, 2.0)

    # --- Axis 3: Efficiency (params/VRAM/compute efficiency vs max_params_b) ---
    p = max(0.05, _safe_float(params_b, 3.0))
    mp = max(0.1, _safe_float(max_params_b, 3.5))
    ratio = p / mp
    if ratio <= 0.35:
        eff = 9.4 - ratio * 0.8
    elif ratio <= 0.70:
        eff = 9.12 - (ratio - 0.35) * 2.5
    elif ratio <= 1.00:
        eff = 8.245 - (ratio - 0.70) * 4.15
    elif ratio <= 1.30:
        eff = 7.0 - (ratio - 1.00) * 8.0
    else:
        eff = 4.6 - (ratio - 1.30) * 3.8

    eff_pos = sum(1 for cue in _EFFICIENCY_POS_CUES if cue in low)
    eff_neg = sum(1 for cue in _EFFICIENCY_NEG_CUES if cue in low)
    eff += min(0.85, eff_pos * 0.22)
    eff -= min(2.4, eff_neg * 0.9)
    efficiency = _clamp(eff)

    # --- Axis 4: Novelty (non-duplicate vs prior art / dead ends) ---
    if parsed_votes:
        role_nov_weights = {"Prior-Art Critic": 0.45, "Architect": 0.35, "Chair": 0.20}
        nw = 0.0
        ns = 0.0
        for rname, rw in role_nov_weights.items():
            if rname in by_role:
                ns += rw * by_role[rname]["score"]
                nw += rw
        novelty = (ns / nw) if nw > 0 else mean_score
    else:
        novelty = 6.0

    nov_pos = sum(1 for cue in _NOVELTY_POS_CUES if cue in low)
    nov_neg = sum(1 for cue in _NOVELTY_NEG_CUES if cue in low)
    novelty += min(1.4, nov_pos * 0.35)
    novelty -= min(2.6, nov_neg * 0.75)

    max_prior_sim = 0.0
    if prior_texts:
        max_prior_sim = max((token_jaccard(full_text, pt) for pt in prior_texts if pt), default=0.0)
    max_de_sim = 0.0
    if dead_end_texts:
        max_de_sim = max((token_jaccard(full_text, dt) for dt in dead_end_texts if dt), default=0.0)
    max_dup_sim = max(max_prior_sim, max_de_sim * 1.1)
    if max_dup_sim > 0.25:
        novelty -= min(5.5, (max_dup_sim - 0.25) * 8.0)

    if detected_ap:
        novelty = min(novelty, 3.8)

    return RubricScores(
        validity=round(_clamp(validity), 4),
        verifiability=round(_clamp(verifiability), 4),
        efficiency=round(_clamp(efficiency), 4),
        novelty=round(_clamp(novelty), 4),
    )


# ---------------------------------------------------------------------------
# 2. Fuzzy Logic Inference (Mamdani + 101-point Centroid Defuzzification)
# ---------------------------------------------------------------------------


def _trapmf(x: Union[float, np.ndarray], a: float, b: float, c: float, d: float) -> Union[float, np.ndarray]:
    """Trapezoidal membership function."""
    is_scalar = np.isscalar(x)
    arr = np.asarray(x, dtype=float)
    up = np.where(b > a, (arr - a) / max(1e-12, b - a), np.where(arr >= b, 1.0, 0.0))
    down = np.where(d > c, (d - arr) / max(1e-12, d - c), np.where(arr <= c, 1.0, 0.0))
    out = np.clip(np.minimum(np.minimum(up, down), 1.0), 0.0, 1.0)
    return float(out) if is_scalar else out


def _trimf(x: Union[float, np.ndarray], a: float, b: float, c: float) -> Union[float, np.ndarray]:
    """Triangular membership function."""
    return _trapmf(x, a, b, b, c)


def _fuzzify_axis(val: float) -> Dict[str, float]:
    x = _clamp(val, 0.0, 10.0)
    return {
        "low": round(float(_trapmf(x, -0.1, 0.0, 2.6, 4.9)), 4),
        "med": round(float(_trimf(x, 3.0, 5.6, 8.1)), 4),
        "high": round(float(_trapmf(x, 5.6, 7.7, 10.0, 10.1)), 4),
    }


_OUTPUT_MFS: Dict[str, np.ndarray] = {
    "fatal": np.asarray(_trapmf(_GRID_Z, -0.1, 0.0, 1.5, 3.4), dtype=float),
    "weak": np.asarray(_trimf(_GRID_Z, 2.0, 3.8, 5.5), dtype=float),
    "borderline": np.asarray(_trimf(_GRID_Z, 4.2, 5.7, 7.2), dtype=float),
    "explore": np.asarray(_trimf(_GRID_Z, 5.9, 7.3, 8.6), dtype=float),
    "strong": np.asarray(_trapmf(_GRID_Z, 7.4, 8.8, 10.0, 10.1), dtype=float),
}


def fuzzy_score(
    axes: Union[RubricScores, Mapping[str, Any], Sequence[float]],
    weights: Optional[Union[Mapping[str, Any], str]] = None,
) -> Dict[str, Any]:
    """Run Mamdani fuzzy inference with centroid defuzzification on a 101-point [0, 10] grid.

    Returns:
        {score, decision, fatal_strength, fatal_veto, fired_rules, memberships}
    """
    rubric = _coerce_rubric(axes)
    norm_w = normalize_rubric_weights(weights)
    vals = rubric.to_dict()

    m: Dict[str, Dict[str, float]] = {axis: _fuzzify_axis(vals[axis]) for axis in RUBRIC_AXES}
    v, ver, eff, nov = m["validity"], m["verifiability"], m["efficiency"], m["novelty"]

    # Relative weight scaling (equals 1.0 under DEFAULT_RUBRIC_WEIGHTS)
    def _wfactor(involved: Sequence[str]) -> float:
        if not involved:
            return 1.0
        base = sum(DEFAULT_RUBRIC_WEIGHTS[a] for a in involved)
        cur = sum(norm_w[a] for a in involved)
        return _clamp(cur / max(1e-6, base), 0.35, 1.5)

    # Explicit Mamdani IF-THEN rule base: (rule_id, description, consequent, raw_strength, axes)
    rules: List[Tuple[str, str, str, float, Tuple[str, ...]]] = [
        (
            "R1_fatal_validity_or_verif",
            "IF validity IS low OR verifiability IS low THEN risk IS fatal",
            "fatal",
            max(v["low"], ver["low"]),
            ("validity", "verifiability"),
        ),
        (
            "R2_fatal_unverified_bloat",
            "IF efficiency IS low AND verifiability IS low THEN risk IS fatal",
            "fatal",
            min(eff["low"], ver["low"]),
            ("efficiency", "verifiability"),
        ),
        (
            "R3_strong_promote",
            "IF validity IS high AND verifiability IS high AND efficiency IS (med OR high) THEN promotion IS strong",
            "strong",
            min(v["high"], ver["high"], max(eff["med"], eff["high"])),
            ("validity", "verifiability", "efficiency"),
        ),
        (
            "R4_strong_novel_frontier",
            "IF validity IS high AND verifiability IS (med OR high) AND efficiency IS high AND novelty IS high THEN promotion IS strong",
            "strong",
            min(v["high"], max(ver["med"], ver["high"]), eff["high"], nov["high"]),
            ("validity", "verifiability", "efficiency", "novelty"),
        ),
        (
            "R5_explore_high_upside",
            "IF validity IS med AND efficiency IS high AND novelty IS high THEN promotion IS explore",
            "explore",
            min(v["med"], eff["high"], nov["high"]),
            ("validity", "efficiency", "novelty"),
        ),
        (
            "R6_explore_solid_verifiable",
            "IF validity IS high AND verifiability IS med AND efficiency IS (med OR high) THEN promotion IS explore",
            "explore",
            min(v["high"], ver["med"], max(eff["med"], eff["high"])),
            ("validity", "verifiability", "efficiency"),
        ),
        (
            "R7_explore_novel_verifiable",
            "IF validity IS med AND verifiability IS high AND novelty IS (med OR high) THEN promotion IS explore",
            "explore",
            min(v["med"], ver["high"], max(nov["med"], nov["high"])),
            ("validity", "verifiability", "novelty"),
        ),
        (
            "R8_borderline_balanced",
            "IF validity IS med AND verifiability IS med AND efficiency IS med THEN promotion IS borderline",
            "borderline",
            min(v["med"], ver["med"], eff["med"]),
            ("validity", "verifiability", "efficiency"),
        ),
        (
            "R9_borderline_heavy_valid",
            "IF validity IS high AND verifiability IS high AND efficiency IS low THEN promotion IS borderline",
            "borderline",
            min(v["high"], ver["high"], eff["low"]),
            ("validity", "verifiability", "efficiency"),
        ),
        (
            "R10_weak_low_eff_and_nov",
            "IF efficiency IS low AND novelty IS low THEN risk IS weak",
            "weak",
            min(eff["low"], nov["low"]),
            ("efficiency", "novelty"),
        ),
        (
            "R11_weak_low_novelty_med",
            "IF validity IS med AND verifiability IS med AND novelty IS low THEN risk IS weak",
            "weak",
            min(v["med"], ver["med"], nov["low"]),
            ("validity", "verifiability", "novelty"),
        ),
        (
            "R12_weak_med_val_low_eff",
            "IF validity IS med AND efficiency IS low THEN risk IS weak",
            "weak",
            min(v["med"], eff["low"]),
            ("validity", "efficiency"),
        ),
    ]

    agg = np.zeros_like(_GRID_Z)
    fired_rules: List[Dict[str, Any]] = []
    fatal_strength = 0.0

    for rule_id, desc, consequent, raw_strength, involved_axes in rules:
        if raw_strength <= 1e-6:
            continue
        # Fatal safety rule R1 is never weakened below its raw firing strength.
        wf = 1.0 if rule_id == "R1_fatal_validity_or_verif" else _wfactor(involved_axes)
        strength = _clamp(raw_strength * wf, 0.0, 1.0)
        if consequent == "fatal":
            fatal_strength = max(fatal_strength, strength)
        agg = np.maximum(agg, np.minimum(strength, _OUTPUT_MFS[consequent]))
        fired_rules.append(
            {
                "rule": rule_id,
                "description": desc,
                "consequent": consequent,
                "strength": round(strength, 4),
            }
        )

    denom = float(np.sum(agg))
    if denom > 1e-12:
        centroid = float(np.sum(_GRID_Z * agg) / denom)
    else:
        centroid = rubric.weighted_sum(norm_w)

    # Fatal veto guard: strong low-validity or low-verifiability always vetoes promotion.
    fatal_veto = (v["low"] >= 0.55) or (ver["low"] >= 0.55) or (fatal_strength >= 0.70)
    if fatal_veto:
        centroid = min(centroid, 3.8)

    score = round(_clamp(centroid, 0.0, 10.0), 4)
    if fatal_veto or score < 4.5:
        decision = "prune"
    elif score >= 7.5 and fatal_strength < 0.35:
        decision = "strong_promote"
    elif score >= 6.2 and fatal_strength < 0.45:
        decision = "explore"
    else:
        decision = "borderline"

    fired_rules.sort(key=lambda r: (-r["strength"], r["rule"]))
    return {
        "score": score,
        "decision": decision,
        "fatal_strength": round(fatal_strength, 4),
        "fatal_veto": bool(fatal_veto),
        "fired_rules": fired_rules,
        "memberships": m,
    }


# ---------------------------------------------------------------------------
# 3. Game Theory Aggregation & Tournament Selection
# ---------------------------------------------------------------------------


def robust_payoff(
    votes: Optional[Sequence[Any]],
    role_weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Strategyproof / outlier-resistant council payoff blending median + trimmed mean + role-weighted score.

    Prevents a single sycophantic high vote from inflating a buzzword hypothesis while enforcing
    formal penalties when specialist auditors issue kill vetoes.
    """
    parsed = [_extract_vote_dict(v) for v in (votes or [])]
    if not parsed:
        return {
            "payoff": 5.0,
            "median": 5.0,
            "trimmed_mean": 5.0,
            "role_weighted": 5.0,
            "mean": 5.0,
            "stdev": 0.0,
            "veto_penalty": 0.0,
            "sycophancy_gap": 0.0,
        }

    scores = sorted(pv["score"] for pv in parsed)
    mean_s = statistics.fmean(scores)
    stdev_s = statistics.pstdev(scores) if len(scores) >= 2 else 0.0
    median_s = statistics.median(scores)

    if len(scores) >= 4:
        trim = max(1, len(scores) // 5)
        trimmed = scores[trim:-trim] if (len(scores) - 2 * trim) >= 1 else scores
        trimmed_mean = statistics.fmean(trimmed)
    elif len(scores) == 3:
        trimmed_mean = float(scores[1])
    else:
        trimmed_mean = mean_s

    rw_map = dict(role_weights) if role_weights else dict(ROLE_AGGREGATION_WEIGHTS)
    w_tot = 0.0
    s_tot = 0.0
    veto_penalty = 0.0
    specialist_vetoes = 0
    for pv in parsed:
        canon = _match_canonical_role(pv["role"])
        rw = _safe_float(rw_map.get(canon, 0.15), 0.15)
        conf_mult = 0.5 + 0.5 * pv["confidence"]
        w = rw * conf_mult
        s_tot += w * pv["score"]
        w_tot += w

        if pv["kill_flag"]:
            if canon in ("Systems Auditor", "Methodologist Rev2") and pv["score"] <= 4.5:
                veto_penalty += 2.0
                specialist_vetoes += 1
            elif canon == "Chair" and pv["score"] <= 4.5:
                veto_penalty += 1.5
            else:
                veto_penalty += 0.45

    if specialist_vetoes >= 2:
        veto_penalty = max(veto_penalty, 4.2)

    role_weighted = (s_tot / w_tot) if w_tot > 0 else median_s
    # Outlier/sycophancy inflation guard: detect lone enthusiastic outlier above median.
    sycophancy_gap = max(0.0, scores[-1] - median_s)
    raw_payoff = 0.40 * median_s + 0.35 * trimmed_mean + 0.25 * role_weighted
    payoff = _clamp(raw_payoff - veto_penalty, 0.0, 10.0)

    return {
        "payoff": round(payoff, 4),
        "median": round(float(median_s), 4),
        "trimmed_mean": round(float(trimmed_mean), 4),
        "role_weighted": round(float(role_weighted), 4),
        "mean": round(float(mean_s), 4),
        "stdev": round(float(stdev_s), 4),
        "veto_penalty": round(float(veto_penalty), 4),
        "sycophancy_gap": round(float(sycophancy_gap), 4),
    }


def game_theory_score_and_select(
    candidates: Sequence[Any],
    k: int,
    seed: int = 42,
    rubric_weights: Optional[Union[Mapping[str, Any], str]] = None,
    max_params_b: float = 3.5,
) -> Dict[str, Any]:
    """Run robust payoff aggregation, pairwise dominance tournament (Copeland + Elo), and minimax-regret selection."""
    n = len(candidates)
    if n == 0:
        return {
            "scores": {},
            "ranking": [],
            "minimax_survivors": [],
            "diversity_adjusted": {},
            "copeland": {},
            "elo": {},
            "max_regret": {},
            "robust_payoffs": {},
            "payoff_matrix": [],
            "candidate_ids": [],
        }

    norm_w = normalize_rubric_weights(rubric_weights)
    ids: List[str] = [_node_id(c, i) for i, c in enumerate(candidates)]
    texts: List[str] = [_node_text(c) for c in candidates]
    payoffs: List[Dict[str, Any]] = []
    rubrics: List[RubricScores] = []
    uncertainties: List[float] = []

    for i, c in enumerate(candidates):
        votes = _get_field(c, "votes", []) or []
        rp = robust_payoff(votes)
        if not votes and _get_field(c, "consensus_v", None) is not None:
            cv = _clamp(_safe_float(_get_field(c, "consensus_v", 5.0), 5.0))
            rp["payoff"] = cv
            rp["median"] = cv
            rp["trimmed_mean"] = cv
            rp["role_weighted"] = cv
            rp["mean"] = cv
        payoffs.append(rp)

        existing_rubric = _get_field(c, "rubric", None) or _get_field(c, "axes", None)
        if existing_rubric is not None:
            rub = _coerce_rubric(existing_rubric)
        else:
            params_b = _safe_float(_get_field(c, "params_b", 3.0), 3.0)
            ap = _get_field(c, "anti_patterns", None)
            if ap is None and isinstance(_get_field(c, "tier1_sim", None), Mapping):
                ap = _get_field(c, "tier1_sim", {}).get("anti_patterns")
            rub = extract_rubric_axes(
                votes,
                texts[i],
                params_b,
                max_params_b,
                anti_patterns=ap,
                kill_criterion=str(_get_field(c, "kill_criterion", "") or ""),
                verification_plan=str(_get_field(c, "verification_plan", "") or ""),
            )
        rubrics.append(rub)
        killed_pen = 0.25 if bool(_get_field(c, "killed", False)) else 0.0
        uncertainties.append(0.35 * (rp["stdev"] / 10.0) + 0.15 * (rp["veto_penalty"] / 4.0) + killed_pen)

    # Pairwise similarity matrix for uniqueness protection against cloned buzzword branches
    sim_mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            s = token_jaccard(texts[i], texts[j])
            sim_mat[i, j] = s
            sim_mat[j, i] = s
    uniqueness = np.array(
        [1.0 - (float(np.max(sim_mat[i])) if n > 1 else 0.0) for i in range(n)],
        dtype=float,
    )

    # Skew-symmetric sibling payoff matrix M[i, j]
    M = np.zeros((n, n), dtype=float)
    axis_vals = np.array([r.as_tuple() for r in rubrics], dtype=float)  # (n, 4)
    w_vec = np.array([norm_w[a] for a in RUBRIC_AXES], dtype=float)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            diffs = (axis_vals[i] - axis_vals[j]) / 10.0
            axis_edge = float(np.sum(w_vec * np.tanh(2.5 * diffs)))
            payoff_edge = 0.25 * (payoffs[i]["payoff"] - payoffs[j]["payoff"]) / 10.0
            unc_edge = -0.20 * (uncertainties[i] - uncertainties[j])
            uniq_edge = 0.10 * (uniqueness[i] - uniqueness[j])
            M[i, j] = axis_edge + payoff_edge + unc_edge + uniq_edge

    # Copeland dominance score in [0, 1]
    copeland = np.zeros(n, dtype=float)
    if n > 1:
        for i in range(n):
            wins = 0.0
            for j in range(n):
                if i == j:
                    continue
                if M[i, j] > 1e-6:
                    wins += 1.0
                elif abs(M[i, j]) <= 1e-6:
                    wins += 0.5
            copeland[i] = wins / (n - 1)
    else:
        copeland[0] = 1.0

    # Deterministic seeded Elo rating over pairwise tournament outcomes
    rng = random.Random(seed)
    elo = np.full(n, 1500.0, dtype=float)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    k_factor = 24.0
    for _ in range(4):
        rng.shuffle(pairs)
        for i, j in pairs:
            exp_i = 1.0 / (1.0 + 10.0 ** ((elo[j] - elo[i]) / 400.0))
            actual_i = _clamp(0.5 + 0.5 * M[i, j], 0.0, 1.0)
            delta = k_factor * (actual_i - exp_i)
            elo[i] += delta
            elo[j] -= delta

    # Minimax-Regret across nature states: 4 rubric axes + robust council payoff
    state_payoffs = np.column_stack([axis_vals, np.array([rp["payoff"] for rp in payoffs], dtype=float)])
    best_per_state = np.max(state_payoffs, axis=0)
    regret_mat = best_per_state - state_payoffs
    max_regret = np.max(regret_mat, axis=1)
    regret_quality = np.clip(10.0 - max_regret, 0.0, 10.0)

    # Composite game-theoretic score in [0, 10]
    elo_min, elo_max = float(np.min(elo)), float(np.max(elo))
    if elo_max - elo_min > 1e-6:
        elo_norm = 10.0 * (elo - elo_min) / (elo_max - elo_min)
    else:
        elo_norm = np.array([rp["payoff"] for rp in payoffs], dtype=float)

    base_game = np.array(
        [
            _clamp(
                0.35 * payoffs[i]["payoff"]
                + 0.25 * (10.0 * copeland[i])
                + 0.20 * regret_quality[i]
                + 0.15 * elo_norm[i]
                + 0.05 * (10.0 * uniqueness[i])
            )
            for i in range(n)
        ],
        dtype=float,
    )

    # Diversity-protected greedy minimax-regret survivor selection (MMR-style)
    target_k = max(0, min(int(k), n))
    selected_idx: List[int] = []
    div_adjusted = base_game.copy()
    remaining = set(range(n))
    for _ in range(target_k):
        best_i: Optional[int] = None
        best_val = -1e18
        for i in sorted(remaining):
            if selected_idx:
                max_sim_sel = max(float(sim_mat[i, j]) for j in selected_idx)
                adj = float(base_game[i]) - 1.10 * max_sim_sel
            else:
                adj = float(base_game[i])
            div_adjusted[i] = _clamp(adj, 0.0, 10.0)
            if (adj > best_val + 1e-12) or (
                abs(adj - best_val) <= 1e-12 and ids[i] < (ids[best_i] if best_i is not None else "~")
            ):
                best_val = adj
                best_i = i
        if best_i is None:
            break
        selected_idx.append(best_i)
        remaining.remove(best_i)

    # Compute final diversity adjustment for unselected nodes against final selected set
    for i in remaining:
        max_sim_sel = max((float(sim_mat[i, j]) for j in selected_idx), default=0.0)
        div_adjusted[i] = _clamp(float(base_game[i]) - 1.10 * max_sim_sel, 0.0, 10.0)

    order = sorted(range(n), key=lambda i: (-float(base_game[i]), float(max_regret[i]), ids[i]))
    return {
        "scores": {ids[i]: _json_float(float(base_game[i])) for i in range(n)},
        "ranking": [ids[i] for i in order],
        "minimax_survivors": [ids[i] for i in selected_idx],
        "diversity_adjusted": {ids[i]: _json_float(float(div_adjusted[i])) for i in range(n)},
        "copeland": {ids[i]: _json_float(float(copeland[i])) for i in range(n)},
        "elo": {ids[i]: _json_float(float(elo[i]), 2) for i in range(n)},
        "max_regret": {ids[i]: _json_float(float(max_regret[i])) for i in range(n)},
        "robust_payoffs": {ids[i]: payoffs[i] for i in range(n)},
        "payoff_matrix": [[_json_float(float(M[i, j])) for j in range(n)] for i in range(n)],
        "candidate_ids": ids,
    }


# ---------------------------------------------------------------------------
# 4. Genetic / Evolutionary Operators (NSGA-II + Crossover + Mutation)
# ---------------------------------------------------------------------------


def fast_non_dominated_sort(objectives: np.ndarray) -> List[List[int]]:
    """NSGA-II fast non-dominated sorting (maximizes every objective column)."""
    pts = np.asarray(objectives, dtype=float)
    n = pts.shape[0]
    if n == 0:
        return []
    eps = 1e-9
    dom_sets: List[List[int]] = [[] for _ in range(n)]
    dom_count: List[int] = [0] * n
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            ge_all = bool(np.all(pts[p] >= pts[q] - eps))
            gt_any = bool(np.any(pts[p] > pts[q] + eps))
            if ge_all and gt_any:
                dom_sets[p].append(q)
            else:
                q_ge_all = bool(np.all(pts[q] >= pts[p] - eps))
                q_gt_any = bool(np.any(pts[q] > pts[p] + eps))
                if q_ge_all and q_gt_any:
                    dom_count[p] += 1
        if dom_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: List[int] = []
        for p in fronts[i]:
            for q in dom_sets[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    next_front.append(q)
        if next_front:
            fronts.append(sorted(next_front))
        i += 1
    return [sorted(f) for f in fronts if f]


def compute_crowding_distance(objectives: np.ndarray, front: Sequence[int]) -> Dict[int, float]:
    """Compute NSGA-II crowding distance for indices in a single Pareto front."""
    pts = np.asarray(objectives, dtype=float)
    m = pts.shape[1] if pts.ndim == 2 else 0
    f = list(front)
    if not f:
        return {}
    if len(f) <= 2:
        return {idx: float("inf") for idx in f}

    dist: Dict[int, float] = {idx: 0.0 for idx in f}
    for obj in range(m):
        ordered = sorted(f, key=lambda idx: (float(pts[idx, obj]), idx))
        dist[ordered[0]] = float("inf")
        dist[ordered[-1]] = float("inf")
        lo = float(pts[ordered[0], obj])
        hi = float(pts[ordered[-1], obj])
        span = hi - lo
        if span <= 1e-12:
            continue
        for pos in range(1, len(ordered) - 1):
            cur = ordered[pos]
            if math.isinf(dist[cur]):
                continue
            prev_v = float(pts[ordered[pos - 1], obj])
            next_v = float(pts[ordered[pos + 1], obj])
            dist[cur] += (next_v - prev_v) / span
    return dist


def sample_mutation_op(
    seed: int = 42,
    step: int = 0,
    rng: Optional[random.Random] = None,
    weights: Optional[Mapping[str, float]] = None,
) -> str:
    """Deterministically sample a mutation operator from MUTATION_OPS."""
    local_rng = rng if rng is not None else random.Random(int(seed) * 100003 + int(step) * 7919)
    if weights:
        w = [max(0.0, _safe_float(weights.get(op, 1.0), 1.0)) for op in MUTATION_OPS]
        if sum(w) > 0:
            return local_rng.choices(MUTATION_OPS, weights=w, k=1)[0]
    return local_rng.choice(MUTATION_OPS)


def plan_crossover_pairs(
    population: Sequence[Any],
    max_pairs: int = 2,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Pair complementary diverse parents (distinct primary mechanism tags!) to propose hybrid children."""
    n = len(population)
    if n < 2 or max_pairs <= 0:
        return []

    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []
    for i, node in enumerate(population):
        nid = _node_id(node, i)
        txt = _node_text(node)
        mtype = str(_get_field(node, "mutation_type", "") or "")
        tag = primary_mechanism_tag(txt, mtype)
        fit = _safe_float(
            _get_field(node, "final_score", _get_field(node, "consensus_v", _get_field(node, "score", 5.0))),
            5.0,
        )
        items.append({"id": nid, "text": txt, "tag": tag, "fit": fit})

    candidate_pairs: List[Tuple[float, float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if items[i]["tag"] == items[j]["tag"]:
                continue
            sim = token_jaccard(items[i]["text"], items[j]["text"])
            complementarity = 1.0 - sim
            avg_fit = 0.5 * (items[i]["fit"] + items[j]["fit"]) / 10.0
            score = 0.65 * complementarity + 0.35 * avg_fit
            candidate_pairs.append((score, rng.random(), i, j))

    # Strict preference for distinct mechanism tags; do not pair identical clones.
    candidate_pairs.sort(key=lambda t: (-t[0], -t[1], items[t[2]]["id"], items[t[3]]["id"]))

    plans: List[Dict[str, Any]] = []
    used_nodes: Set[int] = set()
    # First pass: disjoint parents to maximize breadth of hybrid children
    for pass_idx in (0, 1):
        for comp_score, _, i, j in candidate_pairs:
            if len(plans) >= max_pairs:
                break
            if pass_idx == 0 and (i in used_nodes or j in used_nodes):
                continue
            if any(p["parent_a"] == items[i]["id"] and p["parent_b"] == items[j]["id"] for p in plans):
                continue
            a, b = items[i], items[j]
            sim = token_jaccard(a["text"], b["text"])
            mut_op = sample_mutation_op(seed=seed, step=len(plans))
            plans.append(
                {
                    "parent_a": a["id"],
                    "parent_b": b["id"],
                    "tag_a": a["tag"],
                    "tag_b": b["tag"],
                    "hybrid_tag": f"{a['tag']} × {b['tag']}",
                    "complementarity": round(1.0 - sim, 4),
                    "pair_score": round(comp_score, 4),
                    "suggested_mutation": mut_op,
                    "proposal": f"Synthesize {a['tag']} ({a['id']}) with {b['tag']} ({b['id']})",
                }
            )
            used_nodes.add(i)
            used_nodes.add(j)
        if len(plans) >= max_pairs:
            break
    return plans


def evolutionary_select_and_breed(
    population: Sequence[Any],
    k: int,
    seed: int = 42,
    elitism: int = 1,
    crossover_rate: float = 0.5,
    mutation_rate: float = 0.35,
    rubric_weights: Optional[Union[Mapping[str, Any], str]] = None,
    max_params_b: float = 3.5,
) -> Dict[str, Any]:
    """NSGA-II non-dominated sorting + crowding distance + seeded elitism/tournament + crossover/mutation."""
    n = len(population)
    if n == 0:
        return {
            "selected_ids": [],
            "pruned_ids": [],
            "pareto_ranks": {},
            "crowding_distances": {},
            "fronts": [],
            "objectives": {},
            "elite_ids": [],
            "crossover_pairs": [],
            "mutation_schedule": {},
            "seed": seed,
        }

    norm_w = normalize_rubric_weights(rubric_weights)
    rng = random.Random(seed)
    ids = [_node_id(node, i) for i, node in enumerate(population)]
    texts = [_node_text(node) for i, node in enumerate(population)]

    # Pairwise similarity for clone detection on the 3rd objective (novelty_diversity)
    sim_mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            s = token_jaccard(texts[i], texts[j])
            sim_mat[i, j] = s
            sim_mat[j, i] = s

    # Tag frequency penalty so 3 identical/near-identical buzzword branches cannot dominate Front 0
    tags = [primary_mechanism_tag(texts[i], str(_get_field(population[i], "mutation_type", "") or "")) for i in range(n)]
    tag_counts: Dict[str, int] = {}
    for t in tags:
        tag_counts[t] = tag_counts.get(t, 0) + 1

    obj_rows: List[Tuple[float, float, float]] = []
    for i, node in enumerate(population):
        existing_rubric = _get_field(node, "rubric", None) or _get_field(node, "axes", None)
        votes = _get_field(node, "votes", []) or []
        if existing_rubric is not None:
            rub = _coerce_rubric(existing_rubric)
        else:
            params_b = _safe_float(_get_field(node, "params_b", 3.0), 3.0)
            ap = _get_field(node, "anti_patterns", None)
            if ap is None and isinstance(_get_field(node, "tier1_sim", None), Mapping):
                ap = _get_field(node, "tier1_sim", {}).get("anti_patterns")
            rub = extract_rubric_axes(
                votes,
                texts[i],
                params_b,
                max_params_b,
                anti_patterns=ap,
                kill_criterion=str(_get_field(node, "kill_criterion", "") or ""),
                verification_plan=str(_get_field(node, "verification_plan", "") or ""),
            )

        explicit_obj = _get_field(node, "objective_score", None)
        if explicit_obj is not None:
            obj_score = _clamp(_safe_float(explicit_obj, 5.0))
        elif _get_field(node, "consensus_v", None) is not None and votes:
            obj_score = _clamp(0.5 * rub.weighted_sum(norm_w) + 0.5 * _safe_float(_get_field(node, "consensus_v", 5.0), 5.0))
        else:
            obj_score = rub.weighted_sum(norm_w)

        explicit_eff = _get_field(node, "efficiency_score", None)
        eff_score = _clamp(_safe_float(explicit_eff, rub.efficiency)) if explicit_eff is not None else rub.efficiency

        explicit_nov = _get_field(node, "novelty_diversity", None)
        if explicit_nov is not None:
            nov_div = _clamp(_safe_float(explicit_nov, rub.novelty))
        else:
            max_sim = float(np.max(sim_mat[i])) if n > 1 else 0.0
            crowd_pen = (tag_counts[tags[i]] - 1) / max(1, n - 1)
            uniq_score = 10.0 * _clamp(1.0 - max(max_sim, 0.5 * crowd_pen), 0.0, 1.0)
            nov_div = _clamp(0.45 * rub.novelty + 0.55 * uniq_score)

        obj_rows.append((obj_score, eff_score, nov_div))

    objectives = np.asarray(obj_rows, dtype=float)
    fronts = fast_non_dominated_sort(objectives)
    pareto_rank: Dict[int, int] = {}
    crowding: Dict[int, float] = {}
    for rank, front in enumerate(fronts):
        cd = compute_crowding_distance(objectives, front)
        for idx in front:
            pareto_rank[idx] = rank
            crowding[idx] = cd[idx]

    target_k = max(0, min(int(k), n))
    # Elitism: always retain top `elitism` survivors from Pareto front 0
    front0_sorted = sorted(
        fronts[0],
        key=lambda i: (-(crowding[i] if math.isfinite(crowding[i]) else 1e6), -objectives[i, 0], ids[i]),
    )
    selected_idx: List[int] = front0_sorted[: min(max(0, int(elitism)), target_k)]
    selected_set: Set[int] = set(selected_idx)

    # Seeded k-way tournament selection with niching penalty against clones of already selected items
    def _tournament_key(idx: int) -> Tuple[int, float, float, float, str]:
        if selected_idx:
            max_sim_sel = max(float(sim_mat[idx, s]) for s in selected_idx)
            same_tag_sel = sum(1 for s in selected_idx if tags[s] == tags[idx])
        else:
            max_sim_sel = 0.0
            same_tag_sel = 0
        # Heavy clone penalty during tournament selection prevents selecting 3 identical buzzword branches.
        clone_bucket = 1 if (max_sim_sel >= 0.72 or (same_tag_sel >= 1 and max_sim_sel >= 0.45)) else 0
        # Prefer Pareto front rank, but defer near-clones if distinct non-dominated alternatives remain.
        effective_rank = pareto_rank[idx] + 2 * clone_bucket
        cd_val = crowding[idx] if math.isfinite(crowding[idx]) else 1e6
        return (effective_rank, -round(cd_val, 6), -float(objectives[idx, 0]), -float(objectives[idx, 2]), ids[idx])

    remaining = [i for i in range(n) if i not in selected_set]
    while len(selected_idx) < target_k and remaining:
        t_size = min(3, len(remaining))
        contenders = rng.sample(remaining, t_size)
        winner = min(contenders, key=_tournament_key)
        selected_idx.append(winner)
        selected_set.add(winner)
        remaining.remove(winner)

    selected_ids = [ids[i] for i in selected_idx]
    pruned_ids = [ids[i] for i in range(n) if i not in selected_set]
    elite_ids = [ids[i] for i in front0_sorted[: min(max(0, int(elitism)), len(selected_idx))]]

    # Crossover planning over selected complementary parents
    selected_objs = [population[i] for i in selected_idx]
    planned_pairs = plan_crossover_pairs(selected_objs, max_pairs=max(1, target_k // 2), seed=seed)
    crossover_pairs: List[Dict[str, Any]] = []
    for pair in planned_pairs:
        active = bool(rng.random() < _clamp(crossover_rate, 0.0, 1.0))
        entry = dict(pair)
        entry["active"] = active
        crossover_pairs.append(entry)

    # Mutation schedule for selected survivors
    mutation_schedule: Dict[str, Optional[str]] = {}
    for step, idx in enumerate(selected_idx):
        if rng.random() < _clamp(mutation_rate, 0.0, 1.0):
            mutation_schedule[ids[idx]] = sample_mutation_op(seed=seed, step=step, rng=rng)
        else:
            mutation_schedule[ids[idx]] = None

    return {
        "selected_ids": selected_ids,
        "pruned_ids": pruned_ids,
        "pareto_ranks": {ids[i]: int(pareto_rank[i]) for i in range(n)},
        "crowding_distances": {ids[i]: _json_float(crowding[i]) for i in range(n)},
        "fronts": [[ids[i] for i in front] for front in fronts],
        "objectives": {
            ids[i]: {
                "objective_score": _json_float(float(objectives[i, 0])),
                "efficiency_score": _json_float(float(objectives[i, 1])),
                "novelty_diversity": _json_float(float(objectives[i, 2])),
            }
            for i in range(n)
        },
        "elite_ids": elite_ids,
        "crossover_pairs": crossover_pairs,
        "mutation_schedule": mutation_schedule,
        "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# 5. Unified Dispatcher
# ---------------------------------------------------------------------------


def select_survivors(
    nodes: Sequence[Any],
    k: int,
    method: str = "hybrid",
    seed: int = 42,
    rubric_weights: Optional[Union[Mapping[str, Any], str]] = None,
    prune_threshold: float = 5.8,
    max_params_b: float = 3.5,
    *,
    prior_texts: Optional[Sequence[str]] = None,
    dead_end_texts: Optional[Sequence[str]] = None,
    crossover_rate: float = 0.5,
    mutation_rate: float = 0.35,
    elitism: int = 1,
) -> Dict[str, Any]:
    """Unified survivor selection & pruning dispatcher across all 5 ablation strategies.

    Args:
        nodes: Sequence of HypothesisNode instances or dicts.
        k: Maximum number of survivors to select.
        method: One of ``"consensus"``, ``"fuzzy"``, ``"game"``, ``"genetic"``, ``"hybrid"``.
        seed: Deterministic RNG seed.
        rubric_weights: Optional dict or ``"k=v,..."`` string (auto-normalized).
        prune_threshold: Hard score floor below which branches are pruned.
        max_params_b: Parameter budget ceiling used for efficiency scoring.

    Returns:
        JSON-serializable dict:
        {method, seed, rubric_weights, selected_ids, pruned_ids, crossover_pairs, per_node, ...}
    """
    meth = (method or "hybrid").strip().lower()
    if meth not in VALID_METHODS:
        raise ValueError(f"Unknown selection method '{method}'. Expected one of: {VALID_METHODS}")

    norm_w = normalize_rubric_weights(rubric_weights)
    target_k = max(0, int(k))
    n = len(nodes)
    if n == 0:
        return {
            "method": meth,
            "seed": int(seed),
            "rubric_weights": norm_w,
            "prune_threshold": round(float(prune_threshold), 4),
            "selected_ids": [],
            "pruned_ids": [],
            "crossover_pairs": [],
            "mutation_schedule": {},
            "per_node": {},
        }

    # Build normalized candidate descriptors once so every strategy shares identical rubric decomposition.
    records: List[Dict[str, Any]] = []
    for i, node in enumerate(nodes):
        nid = _node_id(node, i)
        txt = _node_text(node)
        votes = _get_field(node, "votes", []) or []
        params_b = _safe_float(_get_field(node, "params_b", 3.0), 3.0)
        kill_criterion = str(_get_field(node, "kill_criterion", "") or "")
        verification_plan = str(_get_field(node, "verification_plan", "") or "")
        mtype = str(_get_field(node, "mutation_type", "") or "")

        t1_sim = _get_field(node, "tier1_sim", None)
        explicit_ap = _get_field(node, "anti_patterns", None)
        if explicit_ap is None and isinstance(t1_sim, Mapping):
            explicit_ap = t1_sim.get("anti_patterns")
        anti_patterns = (
            list(explicit_ap)
            if explicit_ap is not None
            else _detect_local_anti_patterns(" ".join((txt, verification_plan, kill_criterion)))
        )

        # Consensus V = mean - 0.5 * stdev
        if _get_field(node, "consensus_v", None) is not None and (votes or _safe_float(_get_field(node, "consensus_v", 0.0)) > 0):
            consensus_v = _clamp(_safe_float(_get_field(node, "consensus_v", 0.0), 0.0))
        elif votes:
            v_scores = [_extract_vote_dict(v)["score"] for v in votes]
            m_s = statistics.fmean(v_scores)
            sd_s = statistics.pstdev(v_scores) if len(v_scores) >= 2 else 0.0
            consensus_v = _clamp(m_s - 0.5 * sd_s)
        else:
            consensus_v = _clamp(_safe_float(_get_field(node, "score", 5.5), 5.5))

        kill_votes_val = _get_field(node, "kill_votes", None)
        if kill_votes_val is None:
            kill_votes = sum(1 for v in votes if _extract_vote_dict(v)["kill_flag"])
        else:
            kill_votes = int(kill_votes_val)

        killed = bool(_get_field(node, "killed", False))
        kill_reason = str(_get_field(node, "kill_reason", "") or "").strip()

        rubric = extract_rubric_axes(
            votes,
            txt,
            params_b,
            max_params_b,
            anti_patterns=anti_patterns,
            prior_texts=prior_texts,
            dead_end_texts=dead_end_texts,
            kill_criterion=kill_criterion,
            verification_plan=verification_plan,
        )
        fuz = fuzzy_score(rubric, weights=norm_w)

        records.append(
            {
                "id": nid,
                "text": txt,
                "mutation_type": mtype,
                "params_b": params_b,
                "votes": votes,
                "consensus_v": round(consensus_v, 4),
                "kill_votes": kill_votes,
                "killed": killed,
                "kill_reason": kill_reason,
                "anti_patterns": anti_patterns,
                "rubric": rubric,
                "fuzzy": fuz,
                "tag": primary_mechanism_tag(txt, mtype),
            }
        )

    # Evaluate game theory & NSGA-II signals over full pool for consistent diagnostics.
    game_in = [
        {
            "id": r["id"],
            "title": r["text"],
            "mutation_type": r["mutation_type"],
            "params_b": r["params_b"],
            "votes": r["votes"],
            "consensus_v": r["consensus_v"],
            "killed": r["killed"] or bool(r["anti_patterns"]),
            "anti_patterns": r["anti_patterns"],
            "rubric": r["rubric"].to_dict(),
        }
        for r in records
    ]
    game_res = game_theory_score_and_select(
        game_in,
        k=min(target_k, n),
        seed=seed,
        rubric_weights=norm_w,
        max_params_b=max_params_b,
    )

    evo_in = [
        {
            "id": r["id"],
            "title": r["text"],
            "mutation_type": r["mutation_type"],
            "params_b": r["params_b"],
            "votes": r["votes"],
            "consensus_v": r["consensus_v"],
            "objective_score": (
                min(r["fuzzy"]["score"], 2.5)
                if (r["anti_patterns"] or r["killed"] or r["fuzzy"]["fatal_veto"])
                else round(0.55 * r["rubric"].weighted_sum(norm_w) + 0.45 * r["fuzzy"]["score"], 4)
            ),
            "efficiency_score": r["rubric"].efficiency,
            "rubric": r["rubric"].to_dict(),
        }
        for r in records
    ]
    evo_res = evolutionary_select_and_breed(
        evo_in,
        k=min(target_k, n),
        seed=seed,
        elitism=elitism,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        rubric_weights=norm_w,
        max_params_b=max_params_b,
    )

    max_rank = max(evo_res["pareto_ranks"].values()) if evo_res["pareto_ranks"] else 0

    # Hard-prune gating + per-method final score
    hard_pruned: Dict[str, str] = {}
    final_scores: Dict[str, float] = {}

    for r in records:
        nid = r["id"]
        cv = r["consensus_v"]
        f_sc = r["fuzzy"]["score"]
        g_div = game_res["diversity_adjusted"][nid]
        g_pay = game_res["robust_payoffs"][nid]["payoff"]
        p_rank = evo_res["pareto_ranks"][nid]
        pareto_bonus = ((max_rank - p_rank) / max(1, max_rank)) * 1.2 if max_rank > 0 else 0.6
        obj_sc = evo_res["objectives"][nid]["objective_score"]

        reason = ""
        if r["anti_patterns"]:
            reason = f"Anti-pattern hard veto ({', '.join(r['anti_patterns'])})"
        elif r["killed"]:
            reason = r["kill_reason"] or "Killed by council/tier1 check"
        elif r["kill_votes"] >= 2:
            reason = f"Council kill votes ({r['kill_votes']}/5 >= 2)"

        if meth == "consensus":
            fs = cv
            if not reason and cv < prune_threshold:
                reason = f"Consensus V={cv:.2f} < threshold {prune_threshold:.2f}"
        elif meth == "fuzzy":
            fs = f_sc
            if not reason and r["fuzzy"]["fatal_veto"]:
                reason = f"Fuzzy fatal veto (score={f_sc:.2f}, fatal={r['fuzzy']['fatal_strength']:.2f})"
            elif not reason and r["fuzzy"]["decision"] == "prune":
                reason = f"Fuzzy decision=prune (score={f_sc:.2f})"
            elif not reason and f_sc < prune_threshold:
                reason = f"Fuzzy score {f_sc:.2f} < threshold {prune_threshold:.2f}"
        elif meth == "game":
            fs = g_div
            if not reason and g_pay < prune_threshold * 0.85:
                reason = f"Robust payoff {g_pay:.2f} < floor {prune_threshold * 0.85:.2f}"
        elif meth == "genetic":
            fs = _clamp(obj_sc + 0.5 * pareto_bonus, 0.0, 10.0)
            if not reason and obj_sc < prune_threshold * 0.85:
                reason = f"Objective score {obj_sc:.2f} < floor {prune_threshold * 0.85:.2f}"
        else:  # hybrid
            fs = _clamp(
                0.35 * f_sc
                + 0.35 * g_div
                + 0.20 * _clamp(obj_sc + 0.4 * pareto_bonus, 0.0, 10.0)
                + 0.10 * cv,
                0.0,
                10.0,
            )
            if not reason and r["fuzzy"]["fatal_veto"]:
                reason = f"Hybrid fuzzy fatal veto (score={f_sc:.2f}, fatal={r['fuzzy']['fatal_strength']:.2f})"
            elif not reason and fs < prune_threshold:
                reason = f"Hybrid score {fs:.2f} < threshold {prune_threshold:.2f}"

        final_scores[nid] = round(float(fs), 4)
        if reason:
            hard_pruned[nid] = reason

    eligible_records = [r for r in records if r["id"] not in hard_pruned]
    selected_ids: List[str] = []

    if target_k > 0 and eligible_records:
        if meth == "genetic":
            # Re-run NSGA-II on eligible pool so hard-pruned nodes never occupy survivor slots.
            elig_evo = evolutionary_select_and_breed(
                [e for e in evo_in if e["id"] not in hard_pruned],
                k=min(target_k, len(eligible_records)),
                seed=seed,
                elitism=elitism,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                rubric_weights=norm_w,
                max_params_b=max_params_b,
            )
            selected_ids = list(elig_evo["selected_ids"])
            crossover_pairs = elig_evo["crossover_pairs"]
            mutation_schedule = elig_evo["mutation_schedule"]
        elif meth == "game":
            elig_game = game_theory_score_and_select(
                [g for g in game_in if g["id"] not in hard_pruned],
                k=min(target_k, len(eligible_records)),
                seed=seed,
                rubric_weights=norm_w,
                max_params_b=max_params_b,
            )
            selected_ids = list(elig_game["minimax_survivors"])
            crossover_pairs = evo_res["crossover_pairs"]
            mutation_schedule = evo_res["mutation_schedule"]
        elif meth == "hybrid":
            # Hybrid greedy selection with clone-penalty guard so no single heuristic or duplicate cluster dominates.
            elig_by_id = {r["id"]: r for r in eligible_records}
            remaining_ids = [r["id"] for r in eligible_records]
            while len(selected_ids) < target_k and remaining_ids:
                best_id: Optional[str] = None
                best_adj = -1e18
                for nid in sorted(remaining_ids):
                    base_s = final_scores[nid]
                    if selected_ids:
                        max_sim = max(
                            token_jaccard(elig_by_id[nid]["text"], elig_by_id[sid]["text"])
                            for sid in selected_ids
                        )
                        same_tag = sum(1 for sid in selected_ids if elig_by_id[sid]["tag"] == elig_by_id[nid]["tag"])
                        div_pen = 1.05 * max_sim + (0.35 if same_tag >= 1 else 0.0)
                    else:
                        div_pen = 0.0
                    adj = base_s - div_pen
                    if (adj > best_adj + 1e-12) or (
                        abs(adj - best_adj) <= 1e-12 and nid < (best_id or "~")
                    ):
                        best_adj = adj
                        best_id = nid
                if best_id is None:
                    break
                selected_ids.append(best_id)
                remaining_ids.remove(best_id)
            crossover_pairs = evo_res["crossover_pairs"]
            mutation_schedule = evo_res["mutation_schedule"]
        else:  # consensus or fuzzy
            ordered = sorted(
                eligible_records,
                key=lambda r: (-final_scores[r["id"]], -r["rubric"].validity, r["id"]),
            )
            selected_ids = [r["id"] for r in ordered[:target_k]]
            crossover_pairs = evo_res["crossover_pairs"]
            mutation_schedule = evo_res["mutation_schedule"]
    else:
        crossover_pairs = []
        mutation_schedule = {}

    selected_set = set(selected_ids)
    # Recompute crossover pairs specifically from the actual selected survivors for actionable child breeding.
    if len(selected_ids) >= 2:
        sel_nodes = [
            {
                "id": r["id"],
                "title": r["text"],
                "mutation_type": r["mutation_type"],
                "final_score": final_scores[r["id"]],
            }
            for r in records
            if r["id"] in selected_set
        ]
        sel_pairs = plan_crossover_pairs(sel_nodes, max_pairs=max(1, target_k // 2), seed=seed)
        pair_rng = random.Random(int(seed) + 31)
        crossover_pairs = [
            {**p, "active": bool(pair_rng.random() < _clamp(crossover_rate, 0.0, 1.0))}
            for p in sel_pairs
        ]

    pruned_ids = [r["id"] for r in records if r["id"] not in selected_set]

    per_node: Dict[str, Dict[str, Any]] = {}
    for r in records:
        nid = r["id"]
        is_pruned = nid not in selected_set
        if nid in hard_pruned:
            reason = hard_pruned[nid]
        elif is_pruned:
            reason = f"Not selected in top-{target_k} under '{meth}' (score={final_scores[nid]:.2f})"
        else:
            reason = f"Selected survivor under '{meth}' (score={final_scores[nid]:.2f})"

        per_node[nid] = {
            "consensus_v": r["consensus_v"],
            "rubric": r["rubric"].to_dict(),
            "mechanism_tag": r["tag"],
            "anti_patterns": r["anti_patterns"],
            "fuzzy": r["fuzzy"],
            "game": {
                "score": game_res["scores"][nid],
                "diversity_adjusted": game_res["diversity_adjusted"][nid],
                "copeland": game_res["copeland"][nid],
                "elo": game_res["elo"][nid],
                "max_regret": game_res["max_regret"][nid],
                "robust_payoff": game_res["robust_payoffs"][nid],
            },
            "pareto_rank": evo_res["pareto_ranks"][nid],
            "crowding_dist": evo_res["crowding_distances"][nid],
            "final_score": final_scores[nid],
            "pruned": is_pruned,
            "reason": reason,
        }

    return {
        "method": meth,
        "seed": int(seed),
        "rubric_weights": norm_w,
        "prune_threshold": round(float(prune_threshold), 4),
        "selected_ids": selected_ids,
        "pruned_ids": pruned_ids,
        "crossover_pairs": crossover_pairs,
        "mutation_schedule": mutation_schedule,
        "per_node": per_node,
    }


__all__ = [
    "DEFAULT_RUBRIC_WEIGHTS",
    "MUTATION_OPS",
    "RUBRIC_AXES",
    "VALID_METHODS",
    "RubricScores",
    "compute_crowding_distance",
    "evolutionary_select_and_breed",
    "extract_rubric_axes",
    "fast_non_dominated_sort",
    "fuzzy_score",
    "game_theory_score_and_select",
    "infer_mechanism_tags",
    "normalize_rubric_weights",
    "plan_crossover_pairs",
    "primary_mechanism_tag",
    "robust_payoff",
    "sample_mutation_op",
    "select_survivors",
    "token_jaccard",
]
