"""Honest comparative backtester: Random vs Flat Single-LLM vs Sidr-RSI (Blinded & Unblinded)."""

from __future__ import annotations

import json
import random
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .council import evaluate_card, evaluate_flat_single_llm
from .datasets import (
    ROOT_DIR,
    blind_card,
    compute_pareto_frontier,
    find_similar_dead_end,
    load_domain,
    unblinded_card,
)
from .llm_router import LLMRouter
from .models import BacktestRun, CandidateResult

RUNS_DIR = ROOT_DIR / "runs"


def pairwise_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact rank-based Mann-Whitney pairwise AUC in [0.0, 1.0] with average tie ranks."""
    pairs = list(zip([float(s) for s in scores], [int(bool(l)) for l in labels]))
    n_pos = sum(1 for _, l in pairs if l == 1)
    n_neg = sum(1 for _, l in pairs if l == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Sort ascending by score and assign average ranks (1-indexed)
    pairs.sort(key=lambda x: x[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[t] = avg_rank
        i = j + 1

    sum_pos_ranks = sum(r for r, (_, l) in zip(ranks, pairs) if l == 1)
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(max(0.0, min(1.0, auc)), 4)


def _oracle_small_best(
    candidates: List[Dict[str, Any]],
    primary_metric: str,
    strict_small_limit_b: float,
) -> float:
    vals = [
        float(c[primary_metric])
        for c in candidates
        if c.get("entry_type") == "real_model_milestone"
        and c.get(primary_metric) is not None
        and float(c.get("params_b", 999.0)) <= strict_small_limit_b
    ]
    return max(vals) if vals else 0.0


def _compute_metrics(
    candidates: List[Dict[str, Any]],
    scores_by_id: Dict[str, float],
    pruned_ids: Set[str],
    ranked_ids: List[str],
    primary_metric: str,
    strict_small_limit_b: float,
    oracle_small_best: float,
    k: int,
) -> Dict[str, Any]:
    target_ids = {
        c["id"] for c in candidates if c.get("is_breakthrough") or c.get("is_pareto_target")
    }
    dead_ids = {c["id"] for c in candidates if c.get("entry_type") == "control_dead_end"}
    cand_map = {c["id"]: c for c in candidates}

    top_k_ids = set(ranked_ids[:k])
    hits = len(top_k_ids & target_ids)
    recall = hits / len(target_ids) if target_ids else 0.0
    precision = hits / max(1, len(top_k_ids))
    false_prune = len(pruned_ids & target_ids) / len(target_ids) if target_ids else 0.0
    survived_ids = set(cand_map.keys()) - pruned_ids
    dead_pass = len(survived_ids & dead_ids) / len(dead_ids) if dead_ids else 0.0

    score_vec = [scores_by_id.get(c["id"], 0.0) for c in candidates]
    label_vec = [1 if c["id"] in target_ids else 0 for c in candidates]
    auc = pairwise_auc(score_vec, label_vec)

    small_vals = [
        float(cand_map[cid][primary_metric])
        for cid in top_k_ids
        if cand_map[cid].get("entry_type") == "real_model_milestone"
        and cand_map[cid].get(primary_metric) is not None
        and float(cand_map[cid].get("params_b", 999.0)) <= strict_small_limit_b
    ]
    selected_small_best = max(small_vals) if small_vals else 0.0
    regret = max(0.0, oracle_small_best - selected_small_best)

    return {
        "k": k,
        "recall_at_k": round(recall, 4),
        "precision_at_k": round(precision, 4),
        "false_prune_rate": round(false_prune, 4),
        "dead_end_pass_rate": round(dead_pass, 4),
        "pairwise_auc": round(auc, 4),
        "pareto_regret": round(regret, 4),
        "selected_small_best": round(selected_small_best, 4),
        "oracle_small_best": round(oracle_small_best, 4),
        "selected_ids": list(ranked_ids[:k]),
        "pruned_ids": sorted(pruned_ids),
    }


def _run_random_baseline(
    candidates: List[Dict[str, Any]],
    primary_metric: str,
    strict_small_limit_b: float,
    oracle_small_best: float,
    k: int,
    n_trials: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    ids = [c["id"] for c in candidates]
    recalls, precs, fps, dps, aucs, regrets = [], [], [], [], [], []
    for _ in range(n_trials):
        perm = list(ids)
        rng.shuffle(perm)
        scores = {cid: float(len(perm) - idx) for idx, cid in enumerate(perm)}
        pruned = set(perm[k:])
        m = _compute_metrics(
            candidates, scores, pruned, perm, primary_metric, strict_small_limit_b, oracle_small_best, k
        )
        recalls.append(m["recall_at_k"])
        precs.append(m["precision_at_k"])
        fps.append(m["false_prune_rate"])
        dps.append(m["dead_end_pass_rate"])
        aucs.append(m["pairwise_auc"])
        regrets.append(m["pareto_regret"])
    return {
        "k": k,
        "n_trials": n_trials,
        "seed": seed,
        "recall_at_k": round(statistics.fmean(recalls), 4),
        "precision_at_k": round(statistics.fmean(precs), 4),
        "false_prune_rate": round(statistics.fmean(fps), 4),
        "dead_end_pass_rate": round(statistics.fmean(dps), 4),
        "pairwise_auc": round(statistics.fmean(aucs), 4),
        "pareto_regret": round(statistics.fmean(regrets), 4),
        "recall_std": round(statistics.pstdev(recalls), 4),
        "auc_std": round(statistics.pstdev(aucs), 4),
        "oracle_small_best": round(oracle_small_best, 4),
    }


def _evaluate_method_on_domain(
    router: LLMRouter,
    candidates: List[Dict[str, Any]],
    domain_goal: str,
    primary_metric: str,
    strict_small_limit_b: float,
    oracle_small_best: float,
    k: int,
    method: str,  # flat_single_llm | sidr_rsi
    mode: str,  # blinded | unblinded
    separate_votes: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    scores_by_id: Dict[str, float] = {}
    pruned_ids: Set[str] = set()
    evals_by_id: Dict[str, Dict[str, Any]] = {}
    dead_end_memory: List[Dict[str, Any]] = []

    for c in candidates:
        cid = c["id"]
        params_b = float(c.get("params_b", 3.0))
        card = blind_card(c, strict=True) if mode == "blinded" else unblinded_card(c)

        if method == "flat_single_llm":
            res = evaluate_flat_single_llm(
                router=router,
                card=card,
                params_b=params_b,
                domain_goal=domain_goal,
                mode=mode,
                min_score=5.0,
            )
            scores_by_id[cid] = float(res["score"])
            if res["killed"]:
                pruned_ids.add(cid)
            evals_by_id[cid] = {
                "score": res["score"],
                "mean_score": res["mean_score"],
                "stdev_score": 0.0,
                "consensus_v": res["score"],
                "kill_votes": res["kill_votes"],
                "killed": res["killed"],
                "pruned": res["killed"],
                "kill_reason": res["kill_reason"],
                "rationale": res["rationale"],
                "votes": [],
            }
        else:
            # Sidr-RSI: dead-end memory dedup (strictly built from prior kills inside this run!)
            is_dup, sim, matched_de = find_similar_dead_end(card, dead_end_memory, threshold=0.65)
            if is_dup and matched_de is not None:
                res = {
                    "votes": [],
                    "mean_score": 0.5,
                    "stdev_score": 0.0,
                    "consensus_v": 0.5,
                    "score": 0.5,
                    "kill_votes": 5,
                    "killed": True,
                    "kill_reason": f"Pruned by dead-end memory (matched {matched_de['id']}, Jaccard={sim:.2f})",
                    "council_mode": "dead_end_memory_skip",
                }
            else:
                res = evaluate_card(
                    router=router,
                    card=card,
                    params_b=params_b,
                    domain_goal=domain_goal,
                    mode=mode,
                    dead_ends=dead_end_memory,
                    min_consensus=4.6,
                    separate_calls=separate_votes,
                )
            scores_by_id[cid] = float(res["consensus_v"])
            if res["killed"]:
                pruned_ids.add(cid)
                dead_end_memory.append(
                    {
                        "id": cid,
                        "title": cid if mode == "blinded" else c.get("name", cid),
                        "reason": res["kill_reason"],
                        "signature_text": card,
                    }
                )
            evals_by_id[cid] = {
                "score": res["consensus_v"],
                "mean_score": res["mean_score"],
                "stdev_score": res["stdev_score"],
                "consensus_v": res["consensus_v"],
                "kill_votes": res["kill_votes"],
                "killed": res["killed"],
                "pruned": res["killed"],
                "kill_reason": res["kill_reason"],
                "council_mode": res.get("council_mode", "structured_5role_panel"),
                "votes": res["votes"],
            }

    # Rank survivors ahead of pruned, then score desc, then smaller params first
    ranked_ids = sorted(
        [c["id"] for c in candidates],
        key=lambda cid: (
            1 if cid in pruned_ids else 0,
            -scores_by_id[cid],
            float(next(x["params_b"] for x in candidates if x["id"] == cid)),
        ),
    )
    for rank_idx, cid in enumerate(ranked_ids, start=1):
        evals_by_id[cid]["rank"] = rank_idx

    metrics = _compute_metrics(
        candidates=candidates,
        scores_by_id=scores_by_id,
        pruned_ids=pruned_ids,
        ranked_ids=ranked_ids,
        primary_metric=primary_metric,
        strict_small_limit_b=strict_small_limit_b,
        oracle_small_best=oracle_small_best,
        k=k,
    )
    return metrics, evals_by_id


def _normalize_domains(domains: Optional[Sequence[str] | str]) -> List[str]:
    if domains is None or domains == "all":
        return ["math", "sql"]
    if isinstance(domains, str):
        parts = [p.strip().lower() for p in domains.split(",") if p.strip()]
    else:
        parts = [str(p).strip().lower() for p in domains if str(p).strip()]
    out: List[str] = []
    for p in parts:
        if p == "all":
            for d in ("math", "sql"):
                if d not in out:
                    out.append(d)
        elif p in ("math", "sql"):
            if p not in out:
                out.append(p)
        else:
            raise ValueError(f"Unknown domain '{p}'. Expected math, sql, or all.")
    return out


def run_backtest(
    domains: Optional[Sequence[str] | str] = None,
    mode: str = "both",
    provider: str = "auto",
    env_file: Optional[str] = None,
    runs_dir: Optional[Path] = None,
    seed: int = 42,
    n_random_trials: int = 200,
    top_k: int = 5,
    separate_votes: bool = False,
) -> BacktestRun:
    """Run honest comparative backtest across domains and save JSON to runs/backtest_<id>.json."""
    domain_list = _normalize_domains(domains)
    eff_mode = (mode or "both").strip().lower()
    if eff_mode not in ("blinded", "unblinded", "both"):
        raise ValueError(f"Unknown mode '{mode}'. Expected blinded, unblinded, or both.")
    modes_to_run = ["blinded", "unblinded"] if eff_mode == "both" else [eff_mode]

    router = LLMRouter(provider=provider, env_file=env_file)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"bt_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    results: Dict[str, Any] = {}
    for domain in domain_list:
        before_usage = router.usage.to_dict()
        data = load_domain(domain)
        primary_metric = data["primary_metric"]
        secondary_metric = data.get("secondary_metric")
        size_limit_b = float(data["size_limit_b"])
        strict_small_limit_b = float(data["strict_small_limit_b"])
        candidates = data["candidates"]
        domain_goal = (
            f"Discover Pareto-optimal small open-source models ({data['title']}) up to {size_limit_b:.1f}B "
            f"parameters maximizing {primary_metric} while minimizing params_b. Models up to {size_limit_b:.1f}B "
            f"are VALID full-budget candidates — do NOT penalize or kill a strong 7B Pareto winner purely for "
            f"being larger than {strict_small_limit_b:.1f}B (smaller models <={strict_small_limit_b:.1f}B earn "
            f"a bonus only when accuracy is competitive)."
        )

        # Verify leak-free blinding upfront
        for c in candidates:
            blind_card(c, strict=True)

        frontier = compute_pareto_frontier(candidates, primary_metric=primary_metric)
        oracle_small_best = _oracle_small_best(candidates, primary_metric, strict_small_limit_b)
        n_targets = sum(1 for c in candidates if c.get("is_breakthrough") or c.get("is_pareto_target"))
        k = max(1, min(int(top_k), n_targets))

        baselines: Dict[str, Any] = {
            "random": _run_random_baseline(
                candidates,
                primary_metric,
                strict_small_limit_b,
                oracle_small_best,
                k=k,
                n_trials=n_random_trials,
                seed=seed,
            )
        }

        cand_results: Dict[str, CandidateResult] = {}
        for c in candidates:
            is_target = bool(c.get("is_breakthrough") or c.get("is_pareto_target"))
            cand_results[c["id"]] = CandidateResult(
                id=c["id"],
                name=c["name"],
                entry_type=c["entry_type"],
                year=c.get("year"),
                params_b=float(c["params_b"]),
                primary_score=c.get(primary_metric),
                secondary_score=c.get(secondary_metric) if secondary_metric else None,
                is_breakthrough=bool(c.get("is_breakthrough")),
                is_pareto_target=bool(c.get("is_pareto_target")),
                is_target=is_target,
                is_control_dead_end=(c.get("entry_type") == "control_dead_end"),
                tier_label=c.get("tier_label", ""),
                source_note=c.get("source_note", ""),
                failure_reason=c.get("failure_reason", ""),
                blinded_card=blind_card(c, strict=True),
                unblinded_card=unblinded_card(c),
            )

        for m in modes_to_run:
            flat_key = f"flat_single_llm_{m}"
            flat_metrics, flat_evals = _evaluate_method_on_domain(
                router=router,
                candidates=candidates,
                domain_goal=domain_goal,
                primary_metric=primary_metric,
                strict_small_limit_b=strict_small_limit_b,
                oracle_small_best=oracle_small_best,
                k=k,
                method="flat_single_llm",
                mode=m,
                separate_votes=separate_votes,
            )
            baselines[flat_key] = flat_metrics
            for cid, ev in flat_evals.items():
                cand_results[cid].evaluations[flat_key] = ev

            sidr_key = f"sidr_rsi_{m}"
            sidr_metrics, sidr_evals = _evaluate_method_on_domain(
                router=router,
                candidates=candidates,
                domain_goal=domain_goal,
                primary_metric=primary_metric,
                strict_small_limit_b=strict_small_limit_b,
                oracle_small_best=oracle_small_best,
                k=k,
                method="sidr_rsi",
                mode=m,
                separate_votes=separate_votes,
            )
            baselines[sidr_key] = sidr_metrics
            for cid, ev in sidr_evals.items():
                cand_results[cid].evaluations[sidr_key] = ev

        gap: Dict[str, Optional[float]] = {
            "sidr_auc_gap": None,
            "sidr_recall_gap": None,
            "flat_auc_gap": None,
            "flat_recall_gap": None,
        }
        if "blinded" in modes_to_run and "unblinded" in modes_to_run:
            gap["sidr_auc_gap"] = round(
                baselines["sidr_rsi_unblinded"]["pairwise_auc"]
                - baselines["sidr_rsi_blinded"]["pairwise_auc"],
                4,
            )
            gap["sidr_recall_gap"] = round(
                baselines["sidr_rsi_unblinded"]["recall_at_k"]
                - baselines["sidr_rsi_blinded"]["recall_at_k"],
                4,
            )
            gap["flat_auc_gap"] = round(
                baselines["flat_single_llm_unblinded"]["pairwise_auc"]
                - baselines["flat_single_llm_blinded"]["pairwise_auc"],
                4,
            )
            gap["flat_recall_gap"] = round(
                baselines["flat_single_llm_unblinded"]["recall_at_k"]
                - baselines["flat_single_llm_blinded"]["recall_at_k"],
                4,
            )

        after_usage = router.usage.to_dict()
        dom_usage = {
            "calls": after_usage["calls"] - before_usage["calls"],
            "prompt_tokens": after_usage["prompt_tokens"] - before_usage["prompt_tokens"],
            "completion_tokens": after_usage["completion_tokens"] - before_usage["completion_tokens"],
            "total_tokens": after_usage["total_tokens"] - before_usage["total_tokens"],
            "errors": after_usage["errors"] - before_usage["errors"],
            "fallbacks": after_usage["fallbacks"] - before_usage["fallbacks"],
        }

        results[domain] = {
            "title": data["title"],
            "primary_metric": primary_metric,
            "secondary_metric": secondary_metric,
            "size_limit_b": size_limit_b,
            "strict_small_limit_b": strict_small_limit_b,
            "pareto_frontier": frontier,
            "candidates": [cand_results[c["id"]].to_dict() for c in candidates],
            "baselines": baselines,
            "hindsight_leak_gap": gap,
            "usage": dom_usage,
        }

    actual_provider = router.last_provider or (
        "offline_heuristic" if provider in ("offline", "offline_heuristic") else provider
    )
    actual_model = router.last_model or "unknown"

    run = BacktestRun(
        run_id=run_id,
        timestamp=timestamp,
        provider=actual_provider,
        model_used=actual_model,
        domains=domain_list,
        results=results,
        usage=router.usage.to_dict(),
    )

    out_dir = Path(runs_dir) if runs_dir else RUNS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"backtest_{run_id}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(run.to_dict(), f, indent=2)

    return run
