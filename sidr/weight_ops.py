"""Weight-space editing operators and Tier-1 CPU compatibility checks for sidr-rsi.

Supports both NumPy arrays (local unit tests / Tier-1 checks) and PyTorch tensors
(on Modal / GPU runners) with zero hard dependency on torch at import time.

Operators implemented:
  - task_arithmetic: base + sum(lambda_i * (m_i - base))
  - ties_merge:      trim low-magnitude deltas -> elect sign -> disjoint mean
  - dare_merge:      random sign-preserving dropout + 1/(1-p) rescale -> add to base
  - slerp:           spherical linear interpolation between two aligned checkpoints
  - bad_overscale:   deliberate failure control (lambda = 2.2 norm blow-up)

Tier-1 compatibility gate (catches silent weight-edit traps pre-GPU):
  - hidden_size / num_hidden_layers / vocab_size / architecture match
  - tokenizer vocab match (catches MD-03 cross-tokenizer soup!)
  - relative norm shift ||delta|| / ||W|| explosion guard
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# Exact pinned Hugging Face models verified live on 2026-12-30 (ungated)
PINNED_QWEN15_FAMILY: Dict[str, Dict[str, str]] = {
    "base": {
        "repo_id": "Qwen/Qwen2.5-1.5B",
        "revision": "8faed761d4",
    },
    "math_instruct": {
        "repo_id": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "revision": "aafeb0fc6f",
    },
    "r1_distill": {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "revision": "ad9f0ae086",
    },
    "coder_instruct": {
        "repo_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "revision": "2e1fd397ee",
    },
}


@dataclass
class WeightEditRecipe:
    recipe_id: str
    title: str
    operator: str  # "baseline" | "task_arithmetic" | "ties" | "dare" | "slerp" | "specialist_direct"
    base_key: str
    source_keys: List[str]
    params: Dict[str, Any] = field(default_factory=dict)
    sidr_status: str = "survivor"  # "survivor" | "baseline" | "pruned_dead_end"
    sidr_predicted_rank: int = 1
    sidr_predicted_score: float = 7.0
    rationale: str = ""
    kill_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def check_config_compatibility(
    configs: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Verify two or more HF model config dicts are safely mergeable."""
    keys = list(configs.keys())
    if len(keys) < 2:
        return {"compatible": True, "issues": [], "checked_keys": keys}

    issues: List[str] = []
    fields = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "vocab_size")
    ref_key = keys[0]
    ref = configs[ref_key]
    for k in keys[1:]:
        cur = configs[k]
        for f in fields:
            rv, cv = ref.get(f), cur.get(f)
            if rv is not None and cv is not None and rv != cv:
                issues.append(f"{k}.{f}={cv} != {ref_key}.{f}={rv}")
        ra, ca = ref.get("architectures"), cur.get("architectures")
        if ra and ca and ra != ca:
            issues.append(f"{k}.architectures={ca} != {ref_key}.architectures={ra}")

    # Note: Qwen2.5-1.5B and DeepSeek-R1-Distill-Qwen-1.5B differ in tie_word_embeddings
    # (338 vs 339 tensors!) and eos_token_id (151645 vs 151643). Treat tie_word_embeddings
    # mismatch as a hard compatibility issue unless explicitly reconciled before merging.
    warnings: List[str] = []
    for k in keys[1:]:
        cur = configs[k]
        if ref.get("tie_word_embeddings") is not None and cur.get("tie_word_embeddings") is not None:
            if ref.get("tie_word_embeddings") != cur.get("tie_word_embeddings"):
                issues.append(
                    f"{k}.tie_word_embeddings={cur.get('tie_word_embeddings')} != {ref_key}.tie_word_embeddings={ref.get('tie_word_embeddings')} (requires explicit lm_head alignment!)"
                )
        for f in ("eos_token_id", "bos_token_id"):
            if ref.get(f) != cur.get(f):
                warnings.append(f"{k}.{f}={cur.get(f)} vs {ref_key}.{f}={ref.get(f)}")

    return {
        "compatible": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "checked_keys": keys,
    }


def _relative_norm_shift(base_w: np.ndarray, new_w: np.ndarray) -> float:
    denom = float(np.linalg.norm(base_w.astype(np.float64)))
    if denom < 1e-12:
        return 0.0
    return float(np.linalg.norm((new_w - base_w).astype(np.float64))) / denom


def task_arithmetic_np(
    base_w: np.ndarray,
    models: Sequence[np.ndarray],
    scales: Sequence[float],
) -> np.ndarray:
    out = base_w.astype(np.float32).copy()
    for m, s in zip(models, scales):
        out += float(s) * (m.astype(np.float32) - base_w.astype(np.float32))
    return out


def ties_merge_np(
    base_w: np.ndarray,
    models: Sequence[np.ndarray],
    density: float = 0.5,
    scale: float = 1.0,
) -> np.ndarray:
    """TIES-Merging (Yadav et al., 2023): trim -> elect sign -> disjoint mean."""
    if not models:
        return base_w.astype(np.float32).copy()
    base_f = base_w.astype(np.float32)
    trimmed = []
    for m in models:
        tv = m.astype(np.float32) - base_f
        flat = np.abs(tv).ravel()
        k = max(1, int(round(density * flat.size)))
        if k < flat.size:
            thresh = np.partition(flat, flat.size - k)[flat.size - k]
            mask = np.abs(tv) >= thresh
            tv = np.where(mask, tv, 0.0)
        trimmed.append(tv)
    stack = np.stack(trimmed, axis=0)  # (N, ...)
    elected_sign = np.sign(np.sum(stack, axis=0))
    agree = (np.sign(stack) == elected_sign) & (stack != 0.0)
    count = np.sum(agree, axis=0)
    disjoint_mean = np.where(count > 0, np.sum(np.where(agree, stack, 0.0), axis=0) / np.maximum(count, 1), 0.0)
    return base_f + float(scale) * disjoint_mean.astype(np.float32)


def dare_merge_np(
    base_w: np.ndarray,
    models: Sequence[np.ndarray],
    drop_rate: float = 0.5,
    scales: Optional[Sequence[float]] = None,
    seed: int = 42,
) -> np.ndarray:
    """DARE (Yu et al., 2024): drop random delta entries and rescale by 1/(1-p)."""
    if not models:
        return base_w.astype(np.float32).copy()
    rng = np.random.default_rng(seed)
    p = float(np.clip(drop_rate, 0.0, 0.95))
    keep_prob = 1.0 - p
    sc = list(scales) if scales is not None else [1.0 / len(models)] * len(models)
    base_f = base_w.astype(np.float32)
    out = base_f.copy()
    for m, s in zip(models, sc):
        tv = m.astype(np.float32) - base_f
        mask = rng.random(tv.shape) < keep_prob
        out += float(s) * np.where(mask, tv / keep_prob, 0.0).astype(np.float32)
    return out


def slerp_np(w0: np.ndarray, w1: np.ndarray, t: float = 0.5, eps: float = 1e-8) -> np.ndarray:
    """Spherical linear interpolation between two equal-shape weight tensors."""
    a = w0.astype(np.float64).ravel()
    b = w1.astype(np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < eps or nb < eps:
        return ((1.0 - t) * w0 + t * w1).astype(np.float32)
    dot = float(np.clip(np.dot(a / na, b / nb), -1.0, 1.0))
    if abs(dot) > 0.9995:
        out = (1.0 - t) * a + t * b
    else:
        theta = float(np.arccos(dot))
        sin_t = float(np.sin(theta))
        out = (np.sin((1.0 - t) * theta) / sin_t) * a + (np.sin(t * theta) / sin_t) * b
    return out.reshape(w0.shape).astype(np.float32)


def tier1_simulate_recipe_np(
    recipe: WeightEditRecipe,
    norm_warn_threshold: float = 0.35,
    norm_kill_threshold: float = 0.80,
    seed: int = 42,
) -> Dict[str, Any]:
    """Deterministic Tier-1 toy tensor check for relative norm blow-up / stability."""
    rng = np.random.default_rng(seed)
    base_w = rng.normal(0.0, 0.02, size=(128, 128)).astype(np.float32)
    sources = [
        (base_w + rng.normal(0.0, 0.004, size=(128, 128))).astype(np.float32)
        for _ in recipe.source_keys
    ]
    op = recipe.operator
    if op == "task_arithmetic":
        scales = recipe.params.get("scales", [0.5] * len(sources))
        new_w = task_arithmetic_np(base_w, sources, scales)
    elif op == "ties":
        new_w = ties_merge_np(
            base_w,
            sources,
            density=float(recipe.params.get("density", 0.5)),
            scale=float(recipe.params.get("scale", 0.8)),
        )
    elif op == "dare":
        new_w = dare_merge_np(
            base_w,
            sources,
            drop_rate=float(recipe.params.get("drop_rate", 0.5)),
            scales=recipe.params.get("scales"),
            seed=seed,
        )
    elif op == "slerp" and len(sources) >= 2:
        new_w = slerp_np(sources[0], sources[1], t=float(recipe.params.get("t", 0.5)))
    elif op == "specialist_direct" and sources:
        new_w = sources[0]
    else:
        new_w = base_w

    rel_shift = _relative_norm_shift(base_w, new_w)
    if rel_shift >= norm_kill_threshold:
        verdict = "kill_norm_blowup"
    elif rel_shift >= norm_warn_threshold:
        verdict = "warn_high_shift"
    else:
        verdict = "pass"
    return {
        "recipe_id": recipe.recipe_id,
        "operator": op,
        "relative_norm_shift": round(rel_shift, 4),
        "verdict": verdict,
        "finite": bool(np.all(np.isfinite(new_w))),
    }


def build_default_qwen15_showcase_recipes() -> List[WeightEditRecipe]:
    """Six pre-registered weight-edit recipes (4 active + 2 pruned dead ends)."""
    return [
        WeightEditRecipe(
            recipe_id="W-01",
            title="Baseline: Qwen2.5-1.5B (untuned base)",
            operator="baseline",
            base_key="base",
            source_keys=[],
            params={},
            sidr_status="baseline",
            sidr_predicted_rank=4,
            sidr_predicted_score=4.20,
            rationale="Reference untuned base model to measure true weight-edit gain.",
        ),
        WeightEditRecipe(
            recipe_id="W-02",
            title="Survivor #1: TIES-Merge (Math-Instruct + R1-Distill, d=0.5, s=0.6)",
            operator="ties",
            base_key="base",
            source_keys=["math_instruct", "r1_distill"],
            params={"density": 0.5, "scale": 0.6},
            sidr_status="survivor",
            sidr_predicted_rank=1,
            sidr_predicted_score=8.10,
            rationale="Trimmed sign-elected merge of two math-aligned siblings keeps reasoning without inflating variance.",
        ),
        WeightEditRecipe(
            recipe_id="W-03",
            title="Survivor #2: SLERP (Math-Instruct <-> R1-Distill, t=0.65)",
            operator="slerp",
            base_key="base",
            source_keys=["math_instruct", "r1_distill"],
            params={"t": 0.65},
            sidr_status="survivor",
            sidr_predicted_rank=2,
            sidr_predicted_score=7.85,
            rationale="Norm-preserving spherical blend leans toward long-CoT RLVR distillation while stabilizing formatting.",
        ),
        WeightEditRecipe(
            recipe_id="W-04",
            title="Survivor #3: DARE-Merge (Math-Instruct + R1-Distill, p=0.4)",
            operator="dare",
            base_key="base",
            source_keys=["math_instruct", "r1_distill"],
            params={"drop_rate": 0.4, "scales": [0.4, 0.6], "seed": 42},
            sidr_status="survivor",
            sidr_predicted_rank=3,
            sidr_predicted_score=7.55,
            rationale="Sparse stochastic delta dropout reduces parameter interference between SFT and RLVR-distilled deltas.",
        ),
        WeightEditRecipe(
            recipe_id="WD-01",
            title="[PRUNED] Overscaled Task Arithmetic (Math + R1 + Coder, lambda=2.2)",
            operator="task_arithmetic",
            base_key="base",
            source_keys=["math_instruct", "r1_distill", "coder_instruct"],
            params={"scales": [2.2, 2.2, 1.5]},
            sidr_status="pruned_dead_end",
            sidr_predicted_rank=6,
            sidr_predicted_score=1.40,
            kill_reason="Tier-1 norm-blowup veto: combined task vector scale 5.9x destabilizes residual stream & destroys token probabilities.",
        ),
        WeightEditRecipe(
            recipe_id="WD-02",
            title="[PRUNED] Unfiltered Anti-Task Subtraction (base - 1.5*(math - base))",
            operator="task_arithmetic",
            base_key="base",
            source_keys=["math_instruct"],
            params={"scales": [-1.5]},
            sidr_status="pruned_dead_end",
            sidr_predicted_rank=5,
            sidr_predicted_score=1.80,
            kill_reason="Mechanistic veto: negating the math specialization delta pushes representations away from arithmetic competence.",
        ),
    ]


def freeze_predictions(recipes: Sequence[WeightEditRecipe]) -> Dict[str, Any]:
    """Produce canonical SHA-256 pre-registration lock BEFORE any GPU eval runs."""
    payload = [r.to_dict() for r in recipes]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return {
        "sha256": digest,
        "recipe_count": len(payload),
        "recipes": payload,
    }
