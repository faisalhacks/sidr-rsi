"""Recursive Hypothesis-Tree (RSI) exploration engine with dead-end memory and CPU Tier-1 simulation."""

from __future__ import annotations

import json
import re
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from .council import ANTI_PATTERN_REASONS, DEFAULT_PRUNE_THRESHOLD, detect_anti_patterns, evaluate_card
from .datasets import DATA_DIR, ROOT_DIR, find_similar_dead_end
from .llm_router import LLMRouter
from .models import CouncilVote, ExploreRun, HypothesisNode

RUNS_DIR = ROOT_DIR / "runs"


def _infer_domain_from_goal(goal: str) -> Optional[str]:
    g = (goal or "").lower()
    if any(k in g for k in ("sql", "bird", "spider", "database", "schema", "ddl")):
        return "sql"
    if any(k in g for k in ("math", "gsm8k", "aime", "theorem", "arithmetic")):
        return "math"
    return None


def load_seeded_dead_ends(goal: str) -> List[Dict[str, Any]]:
    """Pre-seed known documented_failure / control_dead_end entries from 2021-2026 (or v1) lineage JSON."""
    domain = _infer_domain_from_goal(goal)
    domains = [domain] if domain else ["math", "sql"]
    seeded: List[Dict[str, Any]] = []
    for dom in domains:
        v2_path = DATA_DIR / f"{dom}_lineage_2021_2026.json"
        v1_path = DATA_DIR / f"{dom}_lineage.json"
        if v2_path.is_file():
            try:
                data = json.loads(v2_path.read_text(encoding="utf-8"))
                for node in data.get("nodes", []):
                    if node.get("entry_type") in ("documented_failure", "control_dead_end"):
                        title = str(node.get("name", node.get("id", "dead-end")))
                        mech = str(node.get("mutation_delta") or node.get("blinded_mutation_desc") or "")
                        reason = str(node.get("failure_reason") or node.get("score_note") or "Documented failure mode")
                        seeded.append(
                            {
                                "dead_end_id": f"SEED-{node.get('id', len(seeded) + 1)}",
                                "node_id": None,
                                "tree_id": "SEEDED",
                                "title": title,
                                "mechanism": mech,
                                "reason": reason,
                                "anti_patterns": list(node.get("mechanism_anti_patterns") or []),
                                "consensus_v": 0.0,
                                "kill_votes": 5,
                                "source": f"seeded_{dom}_lineage_2021_2026",
                                "signature_text": f"{title} {mech} {reason}",
                            }
                        )
                continue
            except Exception:
                pass
        if v1_path.is_file():
            try:
                data = json.loads(v1_path.read_text(encoding="utf-8"))
                for cand in data.get("candidates", []):
                    if cand.get("entry_type") == "control_dead_end":
                        title = str(cand.get("name", cand.get("id", "dead-end")))
                        mech = str(cand.get("unblinded_card") or cand.get("blinded_card") or "")
                        reason = str(cand.get("failure_reason") or "Control failure mode")
                        seeded.append(
                            {
                                "dead_end_id": f"SEED-{cand.get('id', len(seeded) + 1)}",
                                "node_id": None,
                                "tree_id": "SEEDED",
                                "title": title,
                                "mechanism": mech,
                                "reason": reason,
                                "anti_patterns": detect_anti_patterns(f"{title} {mech}"),
                                "consensus_v": 0.0,
                                "kill_votes": 5,
                                "source": f"seeded_{dom}_lineage",
                                "signature_text": f"{title} {mech} {reason}",
                            }
                        )
            except Exception:
                pass
    return seeded


def _infer_constraints(goal: str, constraints: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out = dict(constraints or {})
    if "max_params_b" not in out:
        m = re.search(r"(?:<=|≤|under|max|at most|less than)\s*(\d+(?:\.\d+)?)\s*b\b", goal, re.IGNORECASE)
        if m:
            out["max_params_b"] = float(m.group(1))
        else:
            m2 = re.search(r"\b(\d+(?:\.\d+)?)\s*b\s*param", goal, re.IGNORECASE)
            out["max_params_b"] = float(m2.group(1)) if m2 else 3.5
    out.setdefault("max_vram_gb", 24.0)
    out.setdefault("prefer_verifiable_reward", True)
    return out


def estimate_vram(params_b: float) -> Tuple[float, float, float]:
    """Return (vram_fp16_gb, vram_int4_gb, train_lora_vram_gb) estimates."""
    p = max(0.1, float(params_b))
    fp16 = round(p * 2.0 * 1.15, 2)
    int4 = round(p * 0.55 * 1.20, 2)
    lora_train = round(p * 2.0 * 1.35 + 4.0, 2)
    return fp16, int4, lora_train


def run_tier1_sim(node: HypothesisNode, constraints: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic CPU Tier-1 feasibility check (VRAM, param budget, kill criterion, anti-patterns)."""
    max_params = float(constraints.get("max_params_b", 3.5))
    max_vram = float(constraints.get("max_vram_gb", 24.0))
    fp16, int4, lora_train = estimate_vram(node.params_b)
    node.vram_fp16_gb = fp16
    node.vram_int4_gb = int4

    param_ok = node.params_b <= max_params * 1.05
    vram_ok = int4 <= max_vram
    fp16_single_24g_ok = fp16 <= 24.0
    kill_crit_ok = len((node.kill_criterion or "").strip()) >= 12
    mech_low = f"{node.title} {node.mechanism}".lower()

    flags: List[str] = []
    hard_fail = False
    if not param_ok:
        flags.append(f"param_budget_exceeded ({node.params_b:.2f}B > {max_params:.2f}B)")
        if node.params_b > max_params * 1.25:
            hard_fail = True
    if not vram_ok:
        flags.append(f"vram_int4_exceeded ({int4:.1f}GB > {max_vram:.1f}GB)")
        hard_fail = True
    if not kill_crit_ok:
        flags.append("missing_testable_kill_criterion")
    detected_ap = detect_anti_patterns(mech_low)
    for ap in detected_ap:
        flags.append(f"anti_pattern_{ap}")
        hard_fail = True

    est_tps_24g = round(min(220.0, 95.0 / max(0.5, node.params_b)), 1)
    return {
        "passed": not hard_fail,
        "param_budget_ok": param_ok,
        "vram_int4_ok": vram_ok,
        "fp16_fits_24gb": fp16_single_24g_ok,
        "kill_criterion_ok": kill_crit_ok,
        "vram_fp16_gb": fp16,
        "vram_int4_gb": int4,
        "train_lora_vram_gb": lora_train,
        "est_tokens_per_sec_24g": est_tps_24g,
        "anti_patterns": detected_ap,
        "flags": flags,
        "hard_fail": hard_fail,
    }


def _expand_mutations(
    router: LLMRouter,
    goal: str,
    parent_node: HypothesisNode,
    constraints: Dict[str, Any],
    dead_ends: List[Dict[str, Any]],
    existing_titles: List[str],
    branch_factor: int,
    depth_level: int,
) -> List[Dict[str, Any]]:
    dead_summary = "\n".join(
        f"- {d.get('title')}: {d.get('reason')}" for d in dead_ends[-8:]
    ) or "None yet."
    seen_summary = ", ".join(existing_titles[-12:]) or "None yet."
    max_params = float(constraints.get("max_params_b", 3.5))
    system = (
        "You are an expert AI research scientist designing Pareto-optimal small open-source LLM experiments.\n"
        "Generate genuinely DISTINCT hypothesis mutations grounded in real open-source base models and concrete "
        "mechanisms (data curation, structured schema/representations, verifiable RL/GRPO, teacher distillation, "
        "tool-integrated verification, or decoupled architectures). NEVER repeat any known dead end.\n"
        "Respond ONLY with valid JSON: "
        '{"mutations":[{"title":"...","base_model":"...","mechanism":"...","params_b":3.0,'
        '"mutation_type":"...","kill_criterion":"...","expected_gain":"...","verification_plan":"..."}]}'
    )
    user = (
        f"Research Goal: {goal}\n"
        f"Constraints: max_params_b={max_params}, max_vram_gb={constraints.get('max_vram_gb', 24.0)}\n"
        f"Current Depth: {depth_level}\n"
        f"Parent Seed Hypothesis: {parent_node.title}\n"
        f"Parent Mechanism: {parent_node.mechanism or 'Initial root exploration'}\n"
        f"Known Dead Ends (DO NOT REPEAT):\n{dead_summary}\n"
        f"Already Proposed Titles (avoid duplicates): {seen_summary}\n\n"
        f"Propose exactly {branch_factor} distinct, testable child mutations. Keep each field concise."
    )
    parsed, _, _ = router.chat_json(
        system,
        user,
        temperature=0.55 if depth_level > 0 else 0.45,
        max_tokens=1800,
        task_type="expand_mutations",
        context={
            "goal": goal,
            "branch_factor": branch_factor,
            "depth_level": depth_level,
            "dead_ends": dead_ends,
            "existing_titles": existing_titles,
            "parent_title": parent_node.title,
            "max_params_b": max_params,
        },
    )
    raw_list = (
        parsed.get("mutations", [])
        if isinstance(parsed, dict)
        else (parsed if isinstance(parsed, list) else [])
    )
    cleaned: List[Dict[str, Any]] = []
    for item in raw_list[:branch_factor]:
        if not isinstance(item, dict):
            continue
        try:
            pb = float(item.get("params_b", min(3.0, max_params)))
        except (TypeError, ValueError):
            pb = min(3.0, max_params)
        cleaned.append(
            {
                "title": str(item.get("title", "Untitled Hypothesis")).strip()[:120],
                "base_model": str(item.get("base_model", "OSS-3B-Instruct")).strip()[:80],
                "mechanism": str(item.get("mechanism", "")).strip()[:420],
                "params_b": max(0.1, round(pb, 2)),
                "mutation_type": str(item.get("mutation_type", "mutation")).strip()[:40],
                "kill_criterion": str(item.get("kill_criterion", "")).strip()[:240],
                "expected_gain": str(item.get("expected_gain", "")).strip()[:200],
                "verification_plan": str(item.get("verification_plan", "")).strip()[:240],
            }
        )
    return cleaned


def parse_rubric_weights(raw: Optional[str | Dict[str, float]]) -> Optional[Dict[str, float]]:
    """Parse 'validity=0.35,verifiability=0.25,...' or dict into normalized float weights."""
    if not raw:
        return None
    if isinstance(raw, dict):
        return {str(k).strip().lower(): float(v) for k, v in raw.items()}
    s = str(raw).strip()
    if not s:
        return None
    if s.startswith("{"):
        parsed = json.loads(s)
        return {str(k).strip().lower(): float(v) for k, v in parsed.items()}
    out: Dict[str, float] = {}
    for part in s.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip().lower()] = float(v.strip())
    return out or None


def parse_seed_hypotheses(raw: Optional[str | List[Any]]) -> List[Dict[str, Any]]:
    """Parse JSON list or semicolon-separated string of user-injected seed hypotheses."""
    if not raw:
        return []
    items: List[Any]
    if isinstance(raw, list):
        items = raw
    else:
        s = str(raw).strip()
        if not s:
            return []
        if s.startswith("["):
            items = json.loads(s)
        else:
            items = [p.strip() for p in s.split(";") if p.strip()]
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        if isinstance(item, dict):
            title = str(item.get("title") or item.get("name") or f"User Seed {idx}").strip()[:120]
            mech = str(item.get("mechanism") or item.get("description") or title).strip()[:420]
            out.append(
                {
                    "title": title,
                    "base_model": str(item.get("base_model", "user-seed")).strip()[:80],
                    "mechanism": mech,
                    "params_b": max(0.1, float(item.get("params_b", 3.0))),
                    "mutation_type": "user_seed",
                    "kill_criterion": str(
                        item.get("kill_criterion", "Kill if Tier-1 feasibility fails or eval trails baseline.")
                    ).strip()[:240],
                    "expected_gain": str(item.get("expected_gain", "User-injected seed hypothesis")).strip()[:200],
                    "verification_plan": str(item.get("verification_plan", "Holdout benchmark evaluation.")).strip()[:240],
                }
            )
        else:
            text = str(item).strip()
            if not text:
                continue
            out.append(
                {
                    "title": text[:90],
                    "base_model": "user-seed",
                    "mechanism": text[:420],
                    "params_b": 3.0,
                    "mutation_type": "user_seed",
                    "kill_criterion": "Kill if Tier-1 feasibility fails or eval trails baseline.",
                    "expected_gain": "User-injected seed hypothesis",
                    "verification_plan": "Holdout benchmark evaluation.",
                }
            )
    return out


def _apply_selector(
    survivors: List[HypothesisNode],
    k: int,
    selector: str,
    seed: int,
    rubric_weights: Optional[Dict[str, float]],
    prune_threshold: float,
    max_params_b: float,
) -> Tuple[List[HypothesisNode], Dict[str, Any]]:
    """Run sidr.selection.select_survivors if available, else fall back cleanly to consensus_v sort."""
    if not survivors or k <= 0:
        return [], {"method": selector, "seed": seed, "selected_ids": [], "crossover_pairs": []}
    try:
        from .selection import select_survivors  # type: ignore

        payload = [n.to_dict() for n in survivors]
        res = select_survivors(
            payload,
            k=min(k, len(survivors)),
            method=selector,
            seed=seed,
            rubric_weights=rubric_weights,
            prune_threshold=prune_threshold,
            max_params_b=max_params_b,
        )
        sel_ids = list(res.get("selected_ids") or [])
        per_node = res.get("per_node") or {}
        by_id = {n.node_id: n for n in survivors}
        for nid, meta in per_node.items():
            node = by_id.get(nid)
            if node is not None and isinstance(meta, dict):
                node.tier1_sim["selection"] = meta
        ordered = [by_id[nid] for nid in sel_ids if nid in by_id]
        # Append any remaining non-selected survivors after selected
        for n in sorted(survivors, key=lambda x: (-x.consensus_v, x.params_b)):
            if n not in ordered:
                ordered.append(n)
        return ordered[:k], res
    except Exception:
        ordered = sorted(survivors, key=lambda n: (-n.consensus_v, n.params_b))
        return ordered[:k], {
            "method": f"{selector}_fallback_consensus",
            "seed": seed,
            "selected_ids": [n.node_id for n in ordered[:k]],
            "crossover_pairs": [],
        }


def run_explore(
    goal: str,
    max_depth: int = 2,
    branch_factor: int = 3,
    seed_top: int = 2,
    provider: str = "auto",
    env_file: Optional[str] = None,
    runs_dir: Optional[Path] = None,
    constraints: Optional[Dict[str, Any]] = None,
    dead_end_threshold: float = 0.45,
    min_consensus: float = DEFAULT_PRUNE_THRESHOLD,
    max_total_nodes: int = 40,
    separate_votes: bool = False,
    seed_dead_ends: bool = True,
    selector: str = "hybrid",
    seed: int = 42,
    rubric_weights: Optional[str | Dict[str, float]] = None,
    seed_hypotheses: Optional[str | List[Any]] = None,
) -> ExploreRun:
    """Execute recursive hypothesis-tree exploration where top survivors spawn full child trees."""
    max_depth = max(1, min(4, int(max_depth)))
    branch_factor = max(1, min(6, int(branch_factor)))
    seed_top = max(0, min(4, int(seed_top)))
    eff_constraints = _infer_constraints(goal, constraints)
    eff_weights = parse_rubric_weights(rubric_weights)
    user_seeds = parse_seed_hypotheses(seed_hypotheses)
    eff_constraints["selector"] = selector
    eff_constraints["seed"] = int(seed)
    if eff_weights:
        eff_constraints["rubric_weights"] = eff_weights
    if user_seeds:
        eff_constraints["seed_hypotheses_count"] = len(user_seeds)
    router = LLMRouter(provider=provider, env_file=env_file)

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    node_counter = 0
    tree_counter = 0
    trees: List[Dict[str, Any]] = []
    nodes: List[HypothesisNode] = []
    dead_ends: List[Dict[str, Any]] = load_seeded_dead_ends(goal) if seed_dead_ends else []
    existing_titles: List[str] = []

    def next_node_id() -> str:
        nonlocal node_counter
        nid = f"N-{node_counter:03d}"
        node_counter += 1
        return nid

    def next_tree_id() -> str:
        nonlocal tree_counter
        tid = f"T-{tree_counter}"
        tree_counter += 1
        return tid

    root_tree_id = next_tree_id()
    root_node = HypothesisNode(
        node_id=next_node_id(),
        tree_id=root_tree_id,
        parent_node_id=None,
        depth_level=0,
        title=f"ROOT: {goal[:90]}",
        base_model="open-source-pool",
        mechanism="Recursive hypothesis-tree search bounded by parameter/VRAM constraints and dead-end memory.",
        params_b=float(eff_constraints["max_params_b"]),
        mutation_type="root",
        kill_criterion="Stop branch if Tier-1 feasibility fails or 5-role council kills/scores below threshold.",
        status="root",
    )
    root_node.tier1_sim = run_tier1_sim(root_node, eff_constraints)
    nodes.append(root_node)
    root_tree = {
        "tree_id": root_tree_id,
        "parent_tree_id": None,
        "parent_node_id": None,
        "root_node_id": root_node.node_id,
        "depth_level": 0,
        "seed_title": root_node.title,
        "seed_consensus_v": None,
        "child_node_ids": [],
        "survivor_count": 0,
        "pruned_count": 0,
        "best_consensus_v": None,
    }
    trees.append(root_tree)

    queue: Deque[Tuple[Dict[str, Any], HypothesisNode, int]] = deque([(root_tree, root_node, 0)])

    while queue and len(nodes) < max_total_nodes:
        cur_tree, seed_node, depth = queue.popleft()
        if depth >= max_depth:
            continue

        remaining = max_total_nodes - len(nodes)
        k = min(branch_factor, remaining)
        if k <= 0:
            break

        mutations = _expand_mutations(
            router=router,
            goal=goal,
            parent_node=seed_node,
            constraints=eff_constraints,
            dead_ends=dead_ends,
            existing_titles=existing_titles,
            branch_factor=k,
            depth_level=depth,
        )
        # On root tree (depth 0), prepend user-injected seed hypotheses so they get evaluated & compete fairly
        if depth == 0 and user_seeds:
            mutations = list(user_seeds) + mutations[: max(0, remaining - len(user_seeds))]

        survivors: List[HypothesisNode] = []
        for mut in mutations:
            if len(nodes) >= max_total_nodes:
                break
            node = HypothesisNode(
                node_id=next_node_id(),
                tree_id=cur_tree["tree_id"],
                parent_node_id=seed_node.node_id,
                depth_level=depth,
                title=mut["title"],
                base_model=mut["base_model"],
                mechanism=mut["mechanism"],
                params_b=mut["params_b"],
                mutation_type=mut["mutation_type"],
                kill_criterion=mut["kill_criterion"],
                expected_gain=mut["expected_gain"],
                verification_plan=mut["verification_plan"],
                status="proposed",
            )
            existing_titles.append(node.title)
            cur_tree["child_node_ids"].append(node.node_id)

            sig_text = f"{node.title} {node.mechanism}"
            detected_ap = detect_anti_patterns(sig_text)
            is_dup, sim, matched_de = find_similar_dead_end(sig_text, dead_ends, threshold=dead_end_threshold)
            seeded_ap_match = None
            if detected_ap:
                for de in dead_ends:
                    if set(detected_ap) & set(de.get("anti_patterns") or []):
                        seeded_ap_match = de
                        break
            node.tier1_sim = run_tier1_sim(node, eff_constraints)
            node.status = "sim_tested"

            if (is_dup and matched_de is not None) or seeded_ap_match is not None:
                node.killed = True
                node.status = "pruned"
                if is_dup and matched_de is not None:
                    node.kill_reason = f"Dead-end dedup match with {matched_de.get('dead_end_id')} (Jaccard={sim:.2f})"
                    src = "dead_end_dedup"
                else:
                    ap_list = ", ".join(detected_ap)
                    node.kill_reason = (
                        f"Anti-pattern match with {seeded_ap_match.get('dead_end_id')} ({ap_list}): "
                        f"{ANTI_PATTERN_REASONS.get(detected_ap[0], 'Known failure mode')}"
                    )
                    src = "anti_pattern_veto"
                cur_tree["pruned_count"] += 1
                dead_ends.append(
                    {
                        "dead_end_id": f"DE-{len(dead_ends) + 1:03d}",
                        "node_id": node.node_id,
                        "tree_id": node.tree_id,
                        "title": node.title,
                        "mechanism": node.mechanism,
                        "reason": node.kill_reason,
                        "anti_patterns": detected_ap,
                        "consensus_v": 0.0,
                        "kill_votes": 5,
                        "source": src,
                        "signature_text": sig_text,
                    }
                )
                nodes.append(node)
                continue

            if node.tier1_sim.get("hard_fail"):
                node.killed = True
                node.status = "pruned"
                node.kill_reason = "Tier-1 CPU feasibility hard fail: " + "; ".join(node.tier1_sim.get("flags", []))
                cur_tree["pruned_count"] += 1
                dead_ends.append(
                    {
                        "dead_end_id": f"DE-{len(dead_ends) + 1:03d}",
                        "node_id": node.node_id,
                        "tree_id": node.tree_id,
                        "title": node.title,
                        "mechanism": node.mechanism,
                        "reason": node.kill_reason,
                        "consensus_v": 0.0,
                        "kill_votes": 0,
                        "source": "tier1_sim",
                        "signature_text": sig_text,
                    }
                )
                nodes.append(node)
                continue

            card = (
                f"Title: {node.title}\n"
                f"Base Model: {node.base_model} ({node.params_b:.2f}B params, ~{node.vram_fp16_gb:.1f} GB FP16, "
                f"~{node.vram_int4_gb:.1f} GB INT4)\n"
                f"Mechanism: {node.mechanism}\n"
                f"Expected Gain: {node.expected_gain}\n"
                f"Kill Criterion: {node.kill_criterion}\n"
                f"Verification Plan: {node.verification_plan}"
            )
            verdict = evaluate_card(
                router=router,
                card=card,
                params_b=node.params_b,
                domain_goal=goal,
                mode="unblinded",
                dead_ends=dead_ends,
                min_consensus=min_consensus,
                separate_calls=separate_votes,
            )
            node.votes = [CouncilVote(**v) for v in verdict["votes"]]
            node.mean_score = verdict["mean_score"]
            node.stdev_score = verdict["stdev_score"]
            node.consensus_v = verdict["consensus_v"]
            node.kill_votes = verdict["kill_votes"]
            node.killed = verdict["killed"]
            node.kill_reason = verdict["kill_reason"]

            if node.killed:
                node.status = "pruned"
                cur_tree["pruned_count"] += 1
                dead_ends.append(
                    {
                        "dead_end_id": f"DE-{len(dead_ends) + 1:03d}",
                        "node_id": node.node_id,
                        "tree_id": node.tree_id,
                        "title": node.title,
                        "mechanism": node.mechanism,
                        "reason": node.kill_reason,
                        "consensus_v": node.consensus_v,
                        "kill_votes": node.kill_votes,
                        "source": "council",
                        "signature_text": sig_text,
                    }
                )
            else:
                node.status = "council_passed"
                cur_tree["survivor_count"] += 1
                survivors.append(node)

            nodes.append(node)

        selected_for_spawn: List[HypothesisNode] = []
        if survivors:
            survivors.sort(key=lambda n: (-n.consensus_v, n.params_b))
            cur_tree["best_consensus_v"] = survivors[0].consensus_v
            if depth + 1 < max_depth and seed_top > 0:
                selected_for_spawn, sel_meta = _apply_selector(
                    survivors=survivors,
                    k=seed_top,
                    selector=selector,
                    seed=int(seed) + depth,
                    rubric_weights=eff_weights,
                    prune_threshold=min_consensus,
                    max_params_b=float(eff_constraints["max_params_b"]),
                )
                cur_tree["selection_meta"] = {
                    "method": sel_meta.get("method", selector),
                    "seed": sel_meta.get("seed", int(seed) + depth),
                    "selected_ids": sel_meta.get("selected_ids", []),
                    "crossover_pairs": sel_meta.get("crossover_pairs", []),
                }

        # Spawn FULL CHILD TREES for top selected survivors when depth allows
        if depth + 1 < max_depth and seed_top > 0 and selected_for_spawn:
            for surv in selected_for_spawn:
                if len(nodes) >= max_total_nodes:
                    break
                child_tree_id = next_tree_id()
                surv.status = "seeded_child"
                surv.spawned_tree_id = child_tree_id
                child_tree = {
                    "tree_id": child_tree_id,
                    "parent_tree_id": cur_tree["tree_id"],
                    "parent_node_id": surv.node_id,
                    "root_node_id": surv.node_id,
                    "depth_level": depth + 1,
                    "seed_title": surv.title,
                    "seed_consensus_v": surv.consensus_v,
                    "child_node_ids": [],
                    "survivor_count": 0,
                    "pruned_count": 0,
                    "best_consensus_v": None,
                }
                trees.append(child_tree)
                queue.append((child_tree, surv, depth + 1))

    candidate_survivors = [n for n in nodes if n.mutation_type != "root" and not n.killed]
    candidate_survivors.sort(key=lambda n: (-n.consensus_v, n.params_b))
    top_survivors = [
        {
            "node_id": n.node_id,
            "tree_id": n.tree_id,
            "depth_level": n.depth_level,
            "title": n.title,
            "base_model": n.base_model,
            "params_b": n.params_b,
            "vram_fp16_gb": n.vram_fp16_gb,
            "vram_int4_gb": n.vram_int4_gb,
            "consensus_v": n.consensus_v,
            "mean_score": n.mean_score,
            "stdev_score": n.stdev_score,
            "spawned_tree_id": n.spawned_tree_id,
            "mechanism": n.mechanism,
            "kill_criterion": n.kill_criterion,
        }
        for n in candidate_survivors[:5]
    ]

    actual_provider = router.last_provider or (
        "offline_heuristic" if provider in ("offline", "offline_heuristic") else provider
    )
    actual_model = router.last_model or "unknown"

    run = ExploreRun(
        run_id=run_id,
        timestamp=timestamp,
        goal=goal,
        constraints=eff_constraints,
        provider=actual_provider,
        model_used=actual_model,
        max_depth=max_depth,
        branch_factor=branch_factor,
        seed_top=seed_top,
        trees=trees,
        nodes=[n.to_dict() for n in nodes],
        dead_ends=dead_ends,
        top_survivors=top_survivors,
        usage=router.usage.to_dict(),
    )

    out_dir = Path(runs_dir) if runs_dir else RUNS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"explore_{run_id}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(run.to_dict(), f, indent=2)

    return run
