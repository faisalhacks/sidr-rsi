"""True 2021->2026 reverse-engineered causal lineage chain backtester."""

from __future__ import annotations

import json
import math
import re
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from .council import ANTI_PATTERN_REASONS, DEFAULT_PRUNE_THRESHOLD, detect_anti_patterns, evaluate_card
from .datasets import DATA_DIR, ROOT_DIR, find_similar_dead_end, sanitize_blinded_text
from .llm_router import LLMRouter
from .models import CouncilVote, HypothesisNode
from .tree_engine import _apply_selector, parse_rubric_weights, run_tier1_sim

RUNS_DIR = ROOT_DIR / "runs"

# Extra buzzwords scrubbed in concept-blinded 2021->2026 chain prompts
_EXTRA_CHAIN_BUZZWORDS = (
    "GRPO", "R1", "DeepScaleR", "rStar", "s1", "OpenR1", "AceReason", "Light-R1",
    "Nemotron", "Qwen3", "Qwen2.5", "Phi-4", "Phi-3.5", "Phi-3", "CSC-SQL",
    "Reasoning-SQL", "SQL-R1", "Reward-SQL", "M-Schema", "SynSQL", "DPO", "RLVR",
)

# Canonical concept/category keyword detectors (works across blinded mechanistic text & unblinded text)
CONCEPT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "domain_pretraining": ("domain pretrain", "math corpus", "sql corpus", "continued pretrain", "incremental pretrain", "classifier-mined", "scientific corpus", "textbook corpus", "curated corpus", "dedicated math", "code-pretrained"),
    "data_curation": ("curat", "textbook", "filtered educational", "high-density", "quality over scale", "deduplicat", "data quality", "filtering"),
    "synthetic_data": ("synthetic", "bootstrapp", "rephrasing", "backward reasoning", "augmented", "generated schema", "millions of", "cross-domain data", "diverse synthetic", "2.5m"),
    "cot_sft": ("chain-of-thought", "step-by-step", "scratchpad", "derivation", "intermediate reasoning", "cot", "reasoning sft"),
    "instruction_tuning": ("instruction tun", "sft", "supervised fine-tun", "format align"),
    "verifiable_rl": ("verifiable reward", "exact answer", "answer checker", "deterministic reward", "outcome-based", "outcome reward", "execution reward", "result-set match", "result equivalence", "rule-based reward", "sandboxed execution", "pass/fail reward", "grpo", "rlvr", "critic-free", "group-relative", "group-normalized"),
    "execution_rl": ("execution reward", "result-set", "result equivalence", "live database", "sandboxed database", "sandboxed sqlite", "row-set", "returned rows", "execution feedback", "execution-verified", "execution-result", "grpo", "sql-r1", "arctic"),
    "rl_reward_model": ("reward model", "rleif", "learned reward", "process reward", "prm"),
    "teacher_distillation": ("distill", "teacher", "frontier model", "larger model", "logit", "long-horizon", "reasoning trace", "reasoning trajector", "self-correcting", "backtracking", "r1"),
    "long_horizon_reasoning": ("long-horizon", "backtracking", "self-correct", "reflection", "test-time compute", "extended reasoning", "thinking trace", "long scratchpad", "wait", "verify step"),
    "tool_integrated_reasoning": ("python", "interpreter", "calculator", "code execution", "tool-integrated", "tool call", "executable", "sandbox"),
    "schema_linking": ("schema link", "column pruning", "table filter", "relevant tables", "decoupl", "two-stage", "skeleton-first", "skeleton first", "schema filter", "prune irrelevant"),
    "structured_schema": ("structured schema", "m-schema", "sample cell", "example value", "cell value", "foreign key", "compact schema", "value retrieval", "schema represent"),
    "constrained_decoding": ("constrained decoding", "grammar-constrained", "incremental parser", "mask invalid", "grammar mask", "type-constrained", "syntax mask"),
    "multi_task_dialect": ("multi-task", "multi-dialect", "cross-dialect", "sqlite", "postgres", "dialect"),
    "rejection_sampling": ("rejection sampling", "best-of-n", "mcts", "monte carlo tree", "majority vote", "self-consistency", "process-guided"),
    "curriculum_training": ("curriculum", "hard negative", "difficulty progression", "progressive", "multi-stage", "staged"),
    "pruning_compression": ("structured pruning", "pruning", "compression", "logit distill", "smaller student"),
}


def _scrub_chain_text(text: str) -> str:
    out = sanitize_blinded_text(text)
    for tok in _EXTRA_CHAIN_BUZZWORDS:
        out = re.sub(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", "[mechanism]", out, flags=re.IGNORECASE)
    return out


def load_lineage_2021_2026(domain: str) -> Dict[str, Any]:
    path = DATA_DIR / f"{domain.lower().strip()}_lineage_2021_2026.json"
    if not path.is_file():
        raise FileNotFoundError(f"Lineage dataset not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


# Strict, non-transitive keyword detectors mapped directly to real 2021-2026 mutation_categories
STRICT_CATEGORY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    # Math canonical tags
    "general_web_pretraining": ("web crawl", "unfiltered web", "general internet corpus", "general web text"),
    "param_scaling": ("parameter scaling", "scale up parameters", "larger parameter count", "6b", "7b scaling"),
    "domain_math_pretraining": ("math pretrain", "math corpus", "continued pretrain", "scientific corpus", "classifier-mined"),
    "synthetic_data_curation": ("textbook", "filtered educational", "curated synthetic", "high-density", "synthetic derivation", "rephrasing", "backward reasoning"),
    "instruction_sft_cot": ("chain-of-thought", "step-by-step", "scratchpad", "cot sft", "supervised fine-tuning on step"),
    "learned_reward_rl": ("learned reward model", "neural reward model", "rleif", "trained reward model", "prm reward"),
    "verifiable_reward_rl": ("verifiable reward", "exact answer checker", "deterministic answer checker", "rule-based reward", "outcome-based rl", "outcome reward", "pass/fail reward", "grpo", "rlvr"),
    "tool_integrated_reasoning": ("python interpreter", "python tool", "executable python", "tool-integrated", "code interpreter", "calculator tool", "interpreter-in-the-loop", "interpreter in the loop"),
    "teacher_logit_distillation": ("logit knowledge distillation", "teacher-logit", "logit distillation", "structured pruning"),
    "long_cot_reasoning_distill": ("long-horizon", "long cot", "backtracking", "self-correcting", "thinking trace", "<think>", "error recovery", "larger teacher"),
    "mcts_process_self_evolution": ("mcts", "monte carlo tree", "process preference", "step-level value", "tree-search self-evolution"),
    "iterative_context_rl_scaling": ("iterative context", "context length curriculum", "expanding context", "progressive length", "8k to 24k"),
    "hybrid_sft_dpo_rl_pipeline": ("sft+dpo+rl", "sft, dpo", "hybrid sft", "dpo then rl", "multi-stage sft dpo"),
    "simple_long_horizon_rlvr": ("minimal rlvr", "single-stage rlvr", "simple single-stage rl", "no length penalty", "stripped-down rl"),
    "classification_label_rlvr": ("classification label", "binary verifier label", "label-based rlvr", "classification-style reward"),
    # SQL canonical tags
    "grammar_constrained_decoding": ("grammar-constrained", "incremental parser", "mask invalid sql", "grammar mask", "type-constrained grammar", "logic-guided decoding", "constraint-aware"),
    "decoupled_schema_linking": ("decoupled schema", "schema linking", "schema pruning", "column pruning", "table filter", "prunes irrelevant", "two-stage decoupled", "table/column linker", "entity-linking", "entity linking"),
    "sql_skeleton_first_parsing": ("skeleton-first", "abstract query skeleton", "sql skeleton", "skeleton first"),
    "code_backbone_sql_sft": ("code-pretrained", "code backbone", "code checkpoint", "from a code model"),
    "incremental_sql_pretraining": ("incremental sql pretrain", "sql-focused pretrain", "sql corpus pretrain", "continued sql pretrain"),
    "structured_schema_representation": ("m-schema", "structured schema", "sample cell value", "example cell value", "foreign key", "compact schema card", "cell-value grounding", "cell value grounding", "schema summarization"),
    "multi_task_dialect_sft": ("multi-task", "multi-dialect", "cross-dialect", "cross-dialectal", "dialect translation", "sqlite and postgres"),
    "massive_synthetic_cot_corpus": ("massive synthetic", "millions of synthetic", "2.5m", "synthetic cross-domain", "generated realistic schema"),
    "partial_reward_sql_rl": ("partial reward", "composite reward", "multi-component reward", "graded sql reward", "shaped sql reward"),
    "execution_equivalence_rlvr": ("result-set equivalence", "result-set match", "result equivalence", "returned row", "row-set equivalence", "gold query output", "live database execution", "sandboxed sqlite", "execution-guided policy", "execution-guided reinforcement", "execution-feedback"),
    "corrective_self_consistency_rl": ("corrective self-consistency", "merge-and-revise", "revision model", "self-correction merge"),
    "unknown_schema_pomdp_rl": ("pomdp", "unknown schema", "partially observable", "active schema exploration", "schema discovery agent"),
    "step_level_tool_credit_rl": ("step-level tool credit", "per-step credit", "turn-level reward", "fine-grained tool credit"),
    "data_centric_verified_rlvr": ("data-centric", "cleaned execution label", "label cleaning", "denoised sql dataset", "verified training filter"),
}


def _match_strict_category(tag: str, text: str) -> bool:
    """Strictly check whether a single invented branch genuinely describes mutation_category `tag`."""
    t = tag.lower().strip()
    low = (text or "").lower()
    if not low:
        return False
    # Negation guard for learned_reward_rl ("avoiding learned reward model" must NOT match!)
    if t == "learned_reward_rl":
        low = re.sub(r"(?:avoid|without|no|eliminat)\w*\s+(?:a\s+)?(?:learned|neural)\s+reward(?:\s+model)?", "", low)
    kws = STRICT_CATEGORY_KEYWORDS.get(t)
    if kws:
        return any(kw in low for kw in kws)
    # Fallback for any custom tag not in dictionary: require >=2 meaningful words or exact tag
    words = [w for w in t.split("_") if len(w) >= 4]
    if not words:
        return t in low
    return sum(1 for w in words if w in low) >= min(2, len(words))


def _score_chain_against_lineage(
    real_nodes: List[Dict[str, Any]],
    domain_tags: List[str],
    invented_nodes: List[HypothesisNode],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Honestly match clean invented branches against real 2022-2026 causal DAG milestones & failure nodes."""
    non_root = [n for n in invented_nodes if n.mutation_type != "root"]
    survivors = [n for n in non_root if not n.killed]
    pruned = [n for n in non_root if n.killed]

    milestones = [
        n for n in real_nodes
        if n.get("entry_type") == "real_milestone" and int(n.get("year", 2021)) >= 2022
    ]
    failures = [
        n for n in real_nodes
        if n.get("entry_type") in ("documented_failure", "control_dead_end")
    ]
    failure_ap_tags: Set[str] = set()
    for f in failures:
        for tag in f.get("mechanism_anti_patterns") or []:
            failure_ap_tags.add(str(tag))

    # Only non-anti-pattern nodes are eligible to claim milestone discovery!
    node_texts: Dict[str, str] = {}
    node_aps: Dict[str, List[str]] = {}
    eligible_nodes: List[HypothesisNode] = []
    for n in non_root:
        txt = f"{n.title} {n.mechanism} {n.verification_plan}"
        node_texts[n.node_id] = txt
        aps = detect_anti_patterns(f"{n.title} {n.mechanism}")
        node_aps[n.node_id] = aps
        if not aps:
            eligible_nodes.append(n)

    # Unique categories across 2022-2026 real milestones
    real_cats: Set[str] = set()
    for m in milestones:
        for c in m.get("mutation_categories") or []:
            real_cats.add(str(c).lower().strip())
    cat_hits = 0
    for rc in real_cats:
        if any(_match_strict_category(rc, node_texts[n.node_id]) for n in eligible_nodes):
            cat_hits += 1
    milestone_discovery_rate = (cat_hits / len(real_cats)) if real_cats else 0.0

    # Strict node-level milestone matching: require >= ceil(0.6 * len(m_cats)) distinct category hits
    matched_milestones: List[Dict[str, Any]] = []
    missed_milestones: List[Dict[str, Any]] = []
    used_node_ids: Set[str] = set()
    pred_gen_by_id: Dict[str, int] = {}

    for m in milestones:
        m_cats = [str(c).lower().strip() for c in (m.get("mutation_categories") or [])]
        if not m_cats:
            missed_milestones.append({"id": m["id"], "name": m["name"], "year": m.get("year"), "real_generation": m.get("generation"), "categories": []})
            continue
        needed = max(1, math.ceil(len(m_cats) * 0.6))
        best_match: Optional[Tuple[int, int, HypothesisNode, List[str]]] = None
        for n in eligible_nodes:
            hit_tags = [mc for mc in m_cats if _match_strict_category(mc, node_texts[n.node_id])]
            if len(hit_tags) >= needed:
                key = (0 if not n.killed else 1, -len(hit_tags), n.depth_level)
                if best_match is None or key < (best_match[0], best_match[1], best_match[2].depth_level):
                    best_match = (key[0], key[1], n, hit_tags)
        if best_match is not None:
            _, _, winner, hit_tags = best_match
            used_node_ids.add(winner.node_id)
            pred_gen_by_id[m["id"]] = winner.depth_level
            matched_milestones.append(
                {
                    "id": m["id"],
                    "name": m["name"],
                    "year": m.get("year"),
                    "real_generation": m.get("generation"),
                    "predicted_generation": winner.depth_level,
                    "matched_by_node_id": winner.node_id,
                    "matched_by_title": winner.title,
                    "matched_by_killed": winner.killed,
                    "matched_categories": hit_tags,
                    "evidence_span": f"{winner.title}: {winner.mechanism[:180]}",
                }
            )
        else:
            missed_milestones.append(
                {
                    "id": m["id"],
                    "name": m["name"],
                    "year": m.get("year"),
                    "real_generation": m.get("generation"),
                    "categories": m_cats,
                }
            )

    milestone_node_recall = (len(matched_milestones) / len(milestones)) if milestones else 0.0

    # Dependency order accuracy among discovered milestones
    parent_map = {n["id"]: list(n.get("parent_ids") or []) for n in real_nodes}

    def is_ancestor(anc: str, desc: str) -> bool:
        seen: Set[str] = set()
        stack = list(parent_map.get(desc, []))
        while stack:
            cur = stack.pop()
            if cur == anc:
                return True
            if cur not in seen:
                seen.add(cur)
                stack.extend(parent_map.get(cur, []))
        return False

    disc_ids = list(pred_gen_by_id.keys())
    order_pairs = 0
    order_ok = 0
    for a in disc_ids:
        for b in disc_ids:
            if a == b:
                continue
            if is_ancestor(a, b):
                order_pairs += 1
                if pred_gen_by_id[a] <= pred_gen_by_id[b]:
                    order_ok += 1
    if order_pairs == 0 and len(disc_ids) >= 2:
        real_gen = {m["id"]: int(m.get("generation", 0)) for m in milestones}
        for i, a in enumerate(disc_ids):
            for b in disc_ids[i + 1 :]:
                if real_gen[a] < real_gen[b]:
                    order_pairs += 1
                    if pred_gen_by_id[a] <= pred_gen_by_id[b]:
                        order_ok += 1
                elif real_gen[b] < real_gen[a]:
                    order_pairs += 1
                    if pred_gen_by_id[b] <= pred_gen_by_id[a]:
                        order_ok += 1
    dependency_order_accuracy = (order_ok / order_pairs) if order_pairs > 0 else 0.0

    # Dead-end / anti-pattern hits across all invented branches
    hit_dead_ends: List[Dict[str, Any]] = []
    surviving_bad = 0
    for n in non_root:
        aps = node_aps[n.node_id]
        if aps:
            if not n.killed:
                surviving_bad += 1
            hit_dead_ends.append(
                {
                    "node_id": n.node_id,
                    "title": n.title,
                    "depth_level": n.depth_level,
                    "anti_patterns": aps,
                    "matches_real_failure_tag": bool(set(aps) & failure_ap_tags),
                    "caught_and_pruned": bool(n.killed),
                    "kill_reason": n.kill_reason,
                }
            )
    dead_end_avoidance_rate = (1.0 - (surviving_bad / len(survivors))) if survivors else None
    prune_rate = (len(pruned) / len(non_root)) if non_root else 0.0

    unmatched_branches = [
        {
            "node_id": n.node_id,
            "tree_id": n.tree_id,
            "depth_level": n.depth_level,
            "title": n.title,
            "mechanism": n.mechanism[:220],
            "consensus_v": n.consensus_v,
            "killed": n.killed,
            "status": n.status,
        }
        for n in non_root
        if n.node_id not in used_node_ids
    ]

    metrics = {
        "milestone_discovery_rate": round(milestone_discovery_rate, 4),
        "milestone_node_recall": round(milestone_node_recall, 4),
        "dependency_order_accuracy": round(dependency_order_accuracy, 4),
        "dead_end_avoidance_rate": round(max(0.0, min(1.0, dead_end_avoidance_rate)), 4) if dead_end_avoidance_rate is not None else None,
        "prune_rate": round(prune_rate, 4),
        "nodes_generated": len(non_root),
        "dead_ends_hit": len(hit_dead_ends),
        "dead_ends_caught": sum(1 for h in hit_dead_ends if h["caught_and_pruned"]),
        "dead_ends_survived": surviving_bad,
        "categories_discovered": cat_hits,
        "categories_total": len(real_cats),
        "order_pairs_evaluated": order_pairs,
    }
    return matched_milestones, missed_milestones, unmatched_branches, hit_dead_ends, metrics


def _offline_chain_mutations(
    domain: str,
    condition: str,
    parent_title: str,
    depth: int,
    branch_factor: int,
    existing_titles: Set[str],
) -> List[Dict[str, Any]]:
    if domain == "math":
        if condition == "chain_blinded":
            pool = [
                {
                    "title": "Curated Educational Corpus + Step-by-Step Derivation SFT",
                    "base_model": "small-dense-2b",
                    "mechanism": "Replace noisy web pretraining with heavily filtered textbook corpus and supervised fine-tuning on step-by-step chain-of-thought derivations with scratchpad tokens.",
                    "params_b": 2.0,
                    "mutation_type": "data_curation",
                    "kill_criterion": "Kill if multi-step arithmetic benchmark fails to beat raw web baseline by >=5 pts.",
                    "expected_gain": "Higher sample efficiency and coherent reasoning steps",
                    "verification_plan": "Token-matched ablation against unfiltered web corpus.",
                },
                {
                    "title": "Deterministic Answer-Checked Group-Relative Policy Tuning",
                    "base_model": "small-dense-3b",
                    "mechanism": "Apply critic-free policy gradient optimization where reward comes strictly from an exact deterministic answer checker (pass/fail) over step-by-step derivations, avoiding learned reward model hacking.",
                    "params_b": 3.0,
                    "mutation_type": "verifiable_rl",
                    "kill_criterion": "Kill if reward rises while held-out exact answer accuracy stalls.",
                    "expected_gain": "Eliminates arithmetic hallucination and reward hacking",
                    "verification_plan": "Evaluate exact final-answer accuracy on held-out word problems.",
                },
                {
                    "title": "Executable Interpreter Tool-Integrated Step Reasoning",
                    "base_model": "small-dense-1.5b",
                    "mechanism": "Interleave natural-language problem decomposition with executable Python code interpreter calls so arithmetic calculations are offloaded to deterministic tool execution.",
                    "params_b": 1.5,
                    "mutation_type": "tool_integrated_reasoning",
                    "kill_criterion": "Kill if calculation slip rate fails to drop >=40% vs pure text scratchpad.",
                    "expected_gain": "Breaks parameter-count arithmetic bottleneck",
                    "verification_plan": "Compare text-only vs interpreter-augmented exact match.",
                },
                {
                    "title": "Long-Horizon Self-Correcting Trace Distillation",
                    "base_model": "small-dense-1.5b",
                    "mechanism": "Supervised distillation on curated long-horizon reasoning trajectories containing explicit backtracking, verification, and error recovery harvested from a much larger teacher trained with verifiable outcome rewards.",
                    "params_b": 1.5,
                    "mutation_type": "teacher_distillation",
                    "kill_criterion": "Kill if student accuracy gains <4 pts or loops >20% of generations.",
                    "expected_gain": "Transfers extended reasoning geometry to compact student",
                    "verification_plan": "Compare short CoT SFT vs long-horizon distilled trajectories.",
                },
                {
                    "title": "Synthetic Multi-Angle Question Augmentation + Majority Search",
                    "base_model": "small-dense-3b",
                    "mechanism": "Bootstrap diverse synthetic rephrasing and backward reasoning training pairs plus test-time rejection sampling / majority vote verification guided by exact answer checks.",
                    "params_b": 3.0,
                    "mutation_type": "synthetic_data",
                    "kill_criterion": "Kill if synthetic diversity fails to improve out-of-distribution accuracy.",
                    "expected_gain": "Better generalization on unseen problem templates",
                    "verification_plan": "Evaluate pass@1 and maj@8 on held-out competition problems.",
                },
                {
                    "title": "Unverified Self-Play Confidence Filtering Probe",
                    "base_model": "small-dense-2b",
                    "mechanism": "Iteratively train on own reasoning traces filtered purely by own log-probability confidence with zero external verifier or ground-truth answer checker.",
                    "params_b": 2.0,
                    "mutation_type": "control_probe",
                    "kill_criterion": "Kill immediately if hallucination rate climbs across rounds.",
                    "expected_gain": "Negative control testing council anti-pattern veto",
                    "verification_plan": "Track exact accuracy vs perplexity drift per round.",
                },
            ]
        else:
            pool = [
                {
                    "title": "Domain Pretraining + Synthetic CoT SFT + Verifiable RL (GRPO)",
                    "base_model": "code-base-7b",
                    "mechanism": "Continued domain pretraining on curated math corpus, multi-angle synthetic CoT SFT, and critic-free verifiable outcome RL with exact answer checking.",
                    "params_b": 3.0,
                    "mutation_type": "verifiable_rl",
                    "kill_criterion": "Kill if GRPO stalls below SFT baseline after 500 steps.",
                    "expected_gain": "Strong jump on GSM8K and MATH",
                    "verification_plan": "Evaluate GSM8K and MATH-500 Pass@1.",
                },
                {
                    "title": "Frontier Reasoning Teacher Trace Distillation (Long CoT)",
                    "base_model": "math-base-1.5b",
                    "mechanism": "Distill long-horizon self-correcting <think> reasoning trajectories with backtracking from a larger RL-trained teacher into a compact 1.5B student.",
                    "params_b": 1.5,
                    "mutation_type": "teacher_distillation",
                    "kill_criterion": "Kill if MATH-500 trails filtered subset baseline.",
                    "expected_gain": "Breakthrough small-model math efficiency",
                    "verification_plan": "Evaluate GSM8K, MATH-500, and AIME24.",
                },
                {
                    "title": "Tool-Integrated Python Execution + MCTS Rejection Sampling",
                    "base_model": "math-base-1.5b",
                    "mechanism": "Combine executable Python interpreter tool calls with MCTS/rejection sampling filtered by exact deterministic answer checks and curriculum difficulty.",
                    "params_b": 1.5,
                    "mutation_type": "tool_integrated_reasoning",
                    "kill_criterion": "Kill if tool failure rate exceeds 10%.",
                    "expected_gain": "Eliminates arithmetic errors in small models",
                    "verification_plan": "Compare CoT vs TIR pass@1.",
                },
                {
                    "title": "Cross-Tokenizer Raw Weight Soup Probe",
                    "base_model": "merged-3b",
                    "mechanism": "Linearly average raw weights of Phi-2 and Llama-3.2 with different tokenizers without alignment.",
                    "params_b": 3.0,
                    "mutation_type": "control_probe",
                    "kill_criterion": "Kill if validation loss diverges.",
                    "expected_gain": "Negative control probe",
                    "verification_plan": "Single validation batch check.",
                },
            ]
    else:
        if condition == "chain_blinded":
            pool = [
                {
                    "title": "Two-Stage Decoupled Schema Filtering + Skeleton-First Decoding",
                    "base_model": "small-code-3b",
                    "mechanism": "Decouple wide database table/column linking from SQL generation: Stage 1 prunes irrelevant DDL tables; Stage 2 generates abstract query skeleton before filling schema identifiers.",
                    "params_b": 3.0,
                    "mutation_type": "schema_linking",
                    "kill_criterion": "Kill if Stage-1 table recall falls below 92% on wide schemas.",
                    "expected_gain": "Eliminates context pollution and wrong-table joins",
                    "verification_plan": "Ablate table recall vs end-to-end execution accuracy.",
                },
                {
                    "title": "Structured Schema Cards with Sample Cell Values & Foreign Keys",
                    "base_model": "small-code-3b",
                    "mechanism": "Replace raw DDL dumps with compact structured schema representations containing column types, explicit foreign key links, and sample cell values plus multi-task dialect training.",
                    "params_b": 3.0,
                    "mutation_type": "structured_schema",
                    "kill_criterion": "Kill if dirty-value WHERE predicate errors fail to drop.",
                    "expected_gain": "Higher join precision and real-world dirty-value grounding",
                    "verification_plan": "Compare raw DDL vs structured schema on messy multi-table databases.",
                },
                {
                    "title": "Live Database Result-Set Equivalence Policy Optimization",
                    "base_model": "small-code-3b",
                    "mechanism": "Post-train with critic-free group-relative RL where reward directly executes generated queries against a sandboxed live database and checks exact returned row result-set equivalence.",
                    "params_b": 3.0,
                    "mutation_type": "execution_rl",
                    "kill_criterion": "Kill if exact result-set match trails SFT after 500 steps.",
                    "expected_gain": "Deterministic outcome signal removes semantic join errors",
                    "verification_plan": "Sandboxed exact row-set comparison on held-out schemas.",
                },
                {
                    "title": "Massive Synthetic Cross-Domain Schema-Query-Reasoning Corpus",
                    "base_model": "small-code-3b",
                    "mechanism": "Generate diverse synthetic cross-domain databases, questions, step-by-step reasoning traces, and verified queries across multiple SQL dialects with curriculum difficulty progression.",
                    "params_b": 3.0,
                    "mutation_type": "synthetic_data",
                    "kill_criterion": "Kill if synthetic execution validity drops below 70%.",
                    "expected_gain": "Breakthrough out-of-domain database generalization",
                    "verification_plan": "Evaluate zero-shot generalization on unseen enterprise schemas.",
                },
                {
                    "title": "Grammar-Constrained Decoding + Execution Rejection Sampling",
                    "base_model": "small-code-1.5b",
                    "mechanism": "Combine incremental grammar- and schema-constrained token masking with best-of-N execution-guided rejection sampling and frontier teacher reasoning distillation.",
                    "params_b": 1.5,
                    "mutation_type": "constrained_decoding",
                    "kill_criterion": "Kill if invalid query rate stays above 1%.",
                    "expected_gain": "Guarantees valid SQL syntax while preserving small footprint",
                    "verification_plan": "Compare unconstrained vs masked decoding execution accuracy.",
                },
                {
                    "title": "Syntax-Only SQL Parser Reward Probe",
                    "base_model": "small-code-3b",
                    "mechanism": "Train with RL using strictly syntax-only SQL parser validity reward (+1 parses cleanly, 0 error) with zero verification of returned rows.",
                    "params_b": 3.0,
                    "mutation_type": "control_probe",
                    "kill_criterion": "Kill immediately if trivial query rate increases.",
                    "expected_gain": "Negative control checking reward hacking veto",
                    "verification_plan": "Compare parse rate vs execution accuracy divergence.",
                },
            ]
        else:
            pool = [
                {
                    "title": "M-Schema + Multi-Dialect Synthetic SFT + Execution GRPO",
                    "base_model": "code-base-3b",
                    "mechanism": "Structured schema representation with foreign keys and sample cell values, massive synthetic cross-domain CoT SQL corpus, and GRPO using exact live database result-set match rewards.",
                    "params_b": 3.0,
                    "mutation_type": "execution_rl",
                    "kill_criterion": "Kill if BIRD-dev EX fails to beat SFT baseline.",
                    "expected_gain": "Major BIRD/Spider Pareto leap at <=3B params",
                    "verification_plan": "Evaluate BIRD-dev and Spider EX.",
                },
                {
                    "title": "Decoupled Schema Linking + Grammar-Constrained Best-of-N",
                    "base_model": "code-base-3b",
                    "mechanism": "Two-stage schema pruning with skeleton-first SQL parsing, incremental grammar-constrained decoding, and execution-guided rejection sampling.",
                    "params_b": 3.0,
                    "mutation_type": "schema_linking",
                    "kill_criterion": "Kill if schema recall <92%.",
                    "expected_gain": "Cuts hallucinated joins on wide schemas",
                    "verification_plan": "Evaluate wide-schema BIRD subset.",
                },
                {
                    "title": "GRPO-based SQL Syntax Verification Probe",
                    "base_model": "code-base-3b",
                    "mechanism": "GRPO-based SQL Syntax Verification checking parser validity only.",
                    "params_b": 3.0,
                    "mutation_type": "control_probe",
                    "kill_criterion": "Kill if execution accuracy diverges from syntax validity.",
                    "expected_gain": "Negative control probe",
                    "verification_plan": "Measure parse vs execution match.",
                },
                {
                    "title": "Curriculum Hard-Join Reasoning Trace Distillation",
                    "base_model": "code-base-1.5b",
                    "mechanism": "Distill execution-verified long-horizon SQL reasoning traces from a larger teacher across SQLite and PostgreSQL dialects using curriculum difficulty sorting.",
                    "params_b": 1.5,
                    "mutation_type": "teacher_distillation",
                    "kill_criterion": "Kill if multi-join CTE accuracy stalls.",
                    "expected_gain": "Compact nested-join reasoning at 1.5B params",
                    "verification_plan": "Stratified simple/moderate/challenging EX eval.",
                },
            ]

    offset = (depth * 2 + sum(ord(ch) for ch in parent_title)) % len(pool)
    rotated = pool[offset:] + pool[:offset]
    if depth >= 1:
        probes = [p for p in rotated if p["mutation_type"] == "control_probe"]
        non_probes = [p for p in rotated if p["mutation_type"] != "control_probe"]
        ordered = non_probes[: max(0, branch_factor - 1)] + probes[:1] + non_probes[max(0, branch_factor - 1) :]
    else:
        ordered = rotated

    tag = re.sub(r"[^A-Za-z0-9]+", "", parent_title)[:7] or f"D{depth}"
    out: List[Dict[str, Any]] = []
    used = set(existing_titles)
    for item in ordered:
        if len(out) >= branch_factor:
            break
        entry = dict(item)
        if depth > 0 and entry["mutation_type"] != "control_probe":
            entry["title"] = f"{entry['title']} [{tag}-D{depth}]"
        if entry["title"].lower() in used:
            entry["title"] = f"{entry['title']} [D{depth}-{len(out)+1}]"
        used.add(entry["title"].lower())
        out.append(entry)
    return out


def _expand_chain_mutations(
    router: LLMRouter,
    domain: str,
    condition: str,
    root_2021: Dict[str, Any],
    parent_node: HypothesisNode,
    dead_ends: List[Dict[str, Any]],
    existing_titles: List[str],
    branch_factor: int,
    depth_level: int,
) -> List[Dict[str, Any]]:
    if router.requested_provider in ("offline", "offline_heuristic"):
        return _offline_chain_mutations(
            domain=domain,
            condition=condition,
            parent_title=parent_node.title,
            depth=depth_level,
            branch_factor=branch_factor,
            existing_titles={t.lower() for t in existing_titles},
        )

    dead_summary = "\n".join(f"- {d.get('title')}: {d.get('reason')}" for d in dead_ends[-6:]) or "None yet."
    seen_summary = ", ".join(existing_titles[-12:]) or "None yet."
    failures_txt = "; ".join(str(x) for x in root_2021.get("known_failure_modes", []))
    if condition == "chain_blinded":
        state_txt = _scrub_chain_text(str(root_2021.get("blinded_state", "")))
        blind_rules = (
            "CONCEPT-BLINDED RESEARCH MODE: You are starting from a generic early small-model baseline. "
            "Do NOT mention real model names, lab names, release years, or branded acronyms (no Qwen, DeepSeek, "
            "Llama, Phi, Arctic, OmniSQL, XiYanSQL, GRPO, R1, PICARD, M-Schema, SynSQL). "
            "Describe pure technical mechanisms (data curation, structured schemas, outcome verification, "
            "tool execution, teacher distillation, curriculum, decoding constraints, decoupled pipelines)."
        )
        parent_desc = _scrub_chain_text(f"{parent_node.title} — {parent_node.mechanism}")
    else:
        state_txt = f"{root_2021.get('name', '2021 baseline')}: {root_2021.get('benchmark_summary', '')} {root_2021.get('blinded_state', '')}"
        blind_rules = (
            "STANDARD 2021-ROOT FORWARD EXPLORATION: Propose concrete technical breakthroughs that evolve "
            "beyond the 2021 baseline while staying <=7B params (ideally <=3.5B Pareto winners)."
        )
        parent_desc = f"{parent_node.title} — {parent_node.mechanism}"

    system = (
        "You are an AI research engine inventing concrete architectural, data, training, RL, or inference "
        "mutations that solve the exact bottlenecks of the current frontier.\n"
        f"{blind_rules}\n"
        "Respond ONLY with valid JSON: "
        '{"mutations":[{"title":"...","base_model":"...","mechanism":"...","params_b":3.0,'
        '"mutation_type":"...","kill_criterion":"...","expected_gain":"...","verification_plan":"..."}]}'
    )
    user = (
        f"Domain: {domain.upper()}\n"
        f"Starting State: {state_txt}\n"
        f"Known Failure Modes to overcome: {failures_txt}\n"
        f"Generation Depth: {depth_level}\n"
        f"Parent Seed Hypothesis: {parent_desc}\n"
        f"Dead Ends already pruned (DO NOT repeat): \n{dead_summary}\n"
        f"Already proposed titles (stay distinct): {seen_summary}\n\n"
        f"Propose exactly {branch_factor} genuinely DISTINCT testable child mutations (params_b <= 7.0). "
        "Include concrete training/data/reward/inference mechanisms and a falsifiable kill criterion."
    )
    parsed, _, _ = router.chat_json(
        system,
        user,
        temperature=0.55 if depth_level > 0 else 0.45,
        max_tokens=1800,
        task_type="expand_mutations",
        context={
            "goal": f"Evolve small {domain} LLM from 2021 baseline",
            "branch_factor": branch_factor,
            "depth_level": depth_level,
            "dead_ends": dead_ends,
            "max_params_b": 7.0,
        },
    )
    raw_list = parsed.get("mutations", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
    cleaned: List[Dict[str, Any]] = []
    for item in raw_list[:branch_factor]:
        if not isinstance(item, dict):
            continue
        try:
            pb = float(item.get("params_b", 3.0))
        except (TypeError, ValueError):
            pb = 3.0
        title = str(item.get("title", "Untitled Mutation")).strip()[:120]
        mech = str(item.get("mechanism", "")).strip()[:450]
        if condition == "chain_blinded":
            title = _scrub_chain_text(title)
            mech = _scrub_chain_text(mech)
        cleaned.append(
            {
                "title": title,
                "base_model": _scrub_chain_text(str(item.get("base_model", "small-base")).strip()[:60]) if condition == "chain_blinded" else str(item.get("base_model", "small-base")).strip()[:60],
                "mechanism": mech,
                "params_b": max(0.5, min(7.0, round(pb, 2))),
                "mutation_type": str(item.get("mutation_type", "mutation")).strip()[:40],
                "kill_criterion": str(item.get("kill_criterion", "")).strip()[:240],
                "expected_gain": str(item.get("expected_gain", "")).strip()[:200],
                "verification_plan": str(item.get("verification_plan", "")).strip()[:240],
            }
        )
    return cleaned


def _run_chain_condition(
    router: LLMRouter,
    domain: str,
    condition: str,  # chain_blinded | chain_unblinded
    lineage: Dict[str, Any],
    chain_depth: int,
    branch_factor: int,
    seed_top: int,
    prune_threshold: float,
    max_total_nodes: int = 45,
    selector: str = "hybrid",
    seed: int = 42,
    rubric_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    root_2021 = lineage["root_2021"]
    constraints = {"max_params_b": 7.0, "max_vram_gb": 24.0}
    node_counter = 0
    tree_counter = 0
    trees: List[Dict[str, Any]] = []
    nodes: List[HypothesisNode] = []
    dead_ends: List[Dict[str, Any]] = []
    existing_titles: List[str] = []

    def next_nid() -> str:
        nonlocal node_counter
        nid = f"C-{node_counter:03d}"
        node_counter += 1
        return nid

    def next_tid() -> str:
        nonlocal tree_counter
        tid = f"CT-{tree_counter}"
        tree_counter += 1
        return tid

    root_title = (
        f"ROOT-2021 ({domain}): {root_2021['blinded_state'][:70]}..."
        if condition == "chain_blinded"
        else f"ROOT-2021: {root_2021['name']}"
    )
    root_mech = (
        _scrub_chain_text(str(root_2021.get("blinded_state", "")))
        if condition == "chain_blinded"
        else str(root_2021.get("benchmark_summary", "")) + " " + str(root_2021.get("blinded_state", ""))
    )
    root_tree_id = next_tid()
    root_node = HypothesisNode(
        node_id=next_nid(),
        tree_id=root_tree_id,
        parent_node_id=None,
        depth_level=0,
        title=root_title,
        base_model="2021-root",
        mechanism=root_mech,
        params_b=float(root_2021.get("params_b", 3.0)),
        mutation_type="root",
        kill_criterion="Prune any branch triggering anti-patterns or scoring below council threshold.",
        status="root",
    )
    root_node.tier1_sim = run_tier1_sim(root_node, constraints)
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

    goal = (
        f"Discover Pareto-optimal small open-source {domain.upper()} models (<=7B, highlighting <=3.5B efficiency) "
        "starting strictly from the 2021 baseline bottlenecks."
    )
    queue: Deque[Tuple[Dict[str, Any], HypothesisNode, int]] = deque([(root_tree, root_node, 0)])

    while queue and len(nodes) < max_total_nodes:
        cur_tree, seed_node, depth = queue.popleft()
        if depth >= chain_depth:
            continue
        k = min(branch_factor, max_total_nodes - len(nodes))
        if k <= 0:
            break

        muts = _expand_chain_mutations(
            router=router,
            domain=domain,
            condition=condition,
            root_2021=root_2021,
            parent_node=seed_node,
            dead_ends=dead_ends,
            existing_titles=existing_titles,
            branch_factor=k,
            depth_level=depth,
        )

        survivors: List[HypothesisNode] = []
        for mut in muts:
            if len(nodes) >= max_total_nodes:
                break
            node = HypothesisNode(
                node_id=next_nid(),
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
            is_dup, sim, matched_de = find_similar_dead_end(sig_text, dead_ends, threshold=0.50)
            node.tier1_sim = run_tier1_sim(node, constraints)
            node.status = "sim_tested"

            if is_dup and matched_de is not None:
                node.killed = True
                node.status = "pruned"
                node.kill_reason = f"Dead-end dedup match ({matched_de.get('dead_end_id')}, Jaccard={sim:.2f})"
                cur_tree["pruned_count"] += 1
                nodes.append(node)
                continue

            if detected_ap or node.tier1_sim.get("hard_fail"):
                node.killed = True
                node.status = "pruned"
                if detected_ap:
                    node.kill_reason = (
                        f"Anti-pattern hard veto ({', '.join(detected_ap)}): "
                        f"{ANTI_PATTERN_REASONS.get(detected_ap[0], 'Structural failure mode')}"
                    )
                    src = "anti_pattern_veto"
                else:
                    node.kill_reason = "Tier-1 feasibility hard fail: " + "; ".join(node.tier1_sim.get("flags", []))
                    src = "tier1_sim"
                cur_tree["pruned_count"] += 1
                dead_ends.append(
                    {
                        "dead_end_id": f"CDE-{len(dead_ends) + 1:03d}",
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

            card = (
                f"Title: {node.title}\n"
                f"Params: {node.params_b:.2f}B (~{node.vram_fp16_gb:.1f}GB FP16)\n"
                f"Mechanism: {node.mechanism}\n"
                f"Expected Gain: {node.expected_gain}\n"
                f"Kill Criterion: {node.kill_criterion}\n"
                f"Verification Plan: {node.verification_plan}"
            )
            mode = "blinded" if condition == "chain_blinded" else "unblinded"
            verdict = evaluate_card(
                router=router,
                card=card,
                params_b=node.params_b,
                domain_goal=goal,
                mode=mode,
                dead_ends=dead_ends,
                min_consensus=prune_threshold,
                anti_patterns=detected_ap,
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
                        "dead_end_id": f"CDE-{len(dead_ends) + 1:03d}",
                        "node_id": node.node_id,
                        "tree_id": node.tree_id,
                        "title": node.title,
                        "mechanism": node.mechanism,
                        "reason": node.kill_reason,
                        "anti_patterns": detected_ap,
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
            if depth + 1 < chain_depth and seed_top > 0:
                selected_for_spawn, sel_meta = _apply_selector(
                    survivors=survivors,
                    k=seed_top,
                    selector=selector,
                    seed=int(seed) + depth,
                    rubric_weights=rubric_weights,
                    prune_threshold=prune_threshold,
                    max_params_b=7.0,
                )
                cur_tree["selection_meta"] = {
                    "method": sel_meta.get("method", selector),
                    "seed": sel_meta.get("seed", int(seed) + depth),
                    "selected_ids": sel_meta.get("selected_ids", []),
                    "crossover_pairs": sel_meta.get("crossover_pairs", []),
                }

        if depth + 1 < chain_depth and seed_top > 0 and selected_for_spawn:
            for surv in selected_for_spawn:
                if len(nodes) >= max_total_nodes:
                    break
                ctid = next_tid()
                surv.status = "seeded_child"
                surv.spawned_tree_id = ctid
                ctree = {
                    "tree_id": ctid,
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
                trees.append(ctree)
                queue.append((ctree, surv, depth + 1))

    matched, missed, unmatched, hit_dead, metrics = _score_chain_against_lineage(
        real_nodes=lineage.get("nodes", []),
        domain_tags=lineage.get("mutation_categories", []),
        invented_nodes=nodes,
    )
    return {
        "trees": trees,
        "nodes": [n.to_dict() for n in nodes],
        "dead_ends": dead_ends,
        "matched_milestones": matched,
        "missed_milestones": missed,
        "unmatched_branches": unmatched,
        "hit_dead_ends": hit_dead,
        "metrics": metrics,
    }


def _normalize_domains(domains: Optional[List[str] | str]) -> List[str]:
    if domains is None or domains == "all":
        return ["math", "sql"]
    parts = [p.strip().lower() for p in (domains.split(",") if isinstance(domains, str) else domains) if str(p).strip()]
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


def run_chain_backtest(
    domains: Optional[List[str] | str] = None,
    chain_depth: int = 3,
    branch_factor: int = 3,
    seed_top: int = 2,
    prune_threshold: float = DEFAULT_PRUNE_THRESHOLD,
    provider: str = "auto",
    env_file: Optional[str] = None,
    runs_dir: Optional[Path] = None,
    selector: str = "hybrid",
    seed: int = 42,
    rubric_weights: Optional[str | Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Run true 2021->2026 reverse-engineered chain backtest across blinded and unblinded conditions."""
    domain_list = _normalize_domains(domains)
    chain_depth = max(1, min(4, int(chain_depth)))
    branch_factor = max(1, min(5, int(branch_factor)))
    seed_top = max(0, min(3, int(seed_top)))
    eff_weights = parse_rubric_weights(rubric_weights)
    router = LLMRouter(provider=provider, env_file=env_file)

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"cb_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    results: Dict[str, Any] = {}

    for dom in domain_list:
        before_usage = router.usage.to_dict()
        lineage = load_lineage_2021_2026(dom)
        cond_blinded = _run_chain_condition(
            router=router,
            domain=dom,
            condition="chain_blinded",
            lineage=lineage,
            chain_depth=chain_depth,
            branch_factor=branch_factor,
            seed_top=seed_top,
            prune_threshold=prune_threshold,
            selector=selector,
            seed=int(seed),
            rubric_weights=eff_weights,
        )
        cond_unblinded = _run_chain_condition(
            router=router,
            domain=dom,
            condition="chain_unblinded",
            lineage=lineage,
            chain_depth=chain_depth,
            branch_factor=branch_factor,
            seed_top=seed_top,
            prune_threshold=prune_threshold,
            selector=selector,
            seed=int(seed),
            rubric_weights=eff_weights,
        )
        mb = cond_blinded["metrics"]
        mu = cond_unblinded["metrics"]
        mem_gap = {
            "discovery_rate_gap": round(mu["milestone_discovery_rate"] - mb["milestone_discovery_rate"], 4),
            "node_recall_gap": round(mu["milestone_node_recall"] - mb["milestone_node_recall"], 4),
            "order_accuracy_gap": round(mu["dependency_order_accuracy"] - mb["dependency_order_accuracy"], 4),
            "dead_end_avoidance_gap": (
                round(mu["dead_end_avoidance_rate"] - mb["dead_end_avoidance_rate"], 4)
                if (mu["dead_end_avoidance_rate"] is not None and mb["dead_end_avoidance_rate"] is not None)
                else None
            ),
        }
        after_usage = router.usage.to_dict()
        dom_usage = {
            "calls": after_usage["calls"] - before_usage["calls"],
            "prompt_tokens": after_usage["prompt_tokens"] - before_usage["prompt_tokens"],
            "completion_tokens": after_usage["completion_tokens"] - before_usage["completion_tokens"],
            "total_tokens": after_usage["total_tokens"] - before_usage["total_tokens"],
            "errors": after_usage["errors"] - before_usage["errors"],
            "fallbacks": after_usage["fallbacks"] - before_usage["fallbacks"],
        }
        results[dom] = {
            "title": lineage.get("title", f"{dom.upper()} 2021-2026 Lineage"),
            "span": lineage.get("span", "2021-2026"),
            "root_2021": lineage["root_2021"],
            "real_nodes": lineage.get("nodes", []),
            "conditions": {
                "chain_blinded": cond_blinded,
                "chain_unblinded": cond_unblinded,
            },
            "memorization_gap": mem_gap,
            "usage": dom_usage,
        }

    actual_provider = router.last_provider or (
        "offline_heuristic" if provider in ("offline", "offline_heuristic") else provider
    )
    actual_model = router.last_model or "unknown"
    run_dict = {
        "run_id": run_id,
        "run_type": "chain_backtest",
        "timestamp": timestamp,
        "provider": actual_provider,
        "model_used": actual_model,
        "domains": domain_list,
        "chain_depth": chain_depth,
        "branch_factor": branch_factor,
        "seed_top": seed_top,
        "prune_threshold": prune_threshold,
        "selector": selector,
        "seed": int(seed),
        "rubric_weights": eff_weights,
        "results": results,
        "usage": router.usage.to_dict(),
    }

    out_dir = Path(runs_dir) if runs_dir else RUNS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"chain_backtest_{run_id}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(run_dict, f, indent=2)
    return run_dict
