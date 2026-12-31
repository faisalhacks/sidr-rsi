"""5-role adversarial LLM council with disagreement-penalized consensus (V = mean - 0.5 * stdev)."""

from __future__ import annotations

import re
import statistics
from typing import Any, Dict, List, Optional, Tuple

from .llm_router import LLMRouter
from .models import CouncilVote

DEFAULT_PRUNE_THRESHOLD = 5.8

ANTI_PATTERN_REASONS: Dict[str, str] = {
    "syntax_only_sql_rl": (
        "Reward hacking: RL/verification checks SQL syntax/parsing only without live result-set/row equivalence."
    ),
    "cross_tokenizer_weight_avg": (
        "Mechanistically invalid: linearly averaging raw weights across distinct architectures/tokenizers destroys representations."
    ),
    "unverified_self_play": (
        "Model collapse risk: self-training on own traces filtered only by perplexity/confidence with zero external verifier or stronger teacher."
    ),
    "answer_only_no_scratchpad": (
        "Circuit-depth bottleneck: multi-step math answer-only training strips intermediate derivation tokens with no calculator/tool."
    ),
    "raw_ddl_no_linking": (
        "Context pollution: raw unfiltered DDL dump without schema linking, sample cell values, or execution check."
    ),
    "tiny_lora_weak_base": (
        "Under-capacity: tiny rank-4 LoRA on minimal generic data atop an untuned weak base cannot induce multi-step reasoning."
    ),
}


def detect_anti_patterns(text: str) -> List[str]:
    """Deterministic mechanistic anti-pattern detector catching buzzword-dressed dead ends."""
    t = (text or "").lower()
    if not t.strip():
        return []
    hits: List[str] = []

    # 1. syntax_only_sql_rl: SQL RL/verification checking only syntax/parsing without result-set equivalence
    sql_ctx = any(k in t for k in ("sql", "sqlite", "postgres", "bird", "spider", "query"))
    syntax_only_phrase = any(
        k in t
        for k in (
            "syntax verification",
            "syntax-only",
            "syntax only",
            "syntax reward",
            "syntax-based reward",
            "syntax validity reward",
            "parser validity",
            "parse validity",
            "compile-only",
            "parses cleanly",
            "only sql syntax",
            "only syntax",
            "sql syntax rl",
            "syntax-level reward",
        )
    )
    rl_or_verif = any(k in t for k in ("rl", "grpo", "ppo", "reinforcement", "reward", "verif", "dpo"))
    explicit_no_exec = any(
        k in t
        for k in (
            "zero verification of returned rows",
            "without comparing returned rows",
            "no result-set",
            "no execution equivalence",
            "without execution",
            "no live execution",
            "no row",
            "no gold query",
        )
    )
    has_exec_equiv = (
        not explicit_no_exec
        and any(
            k in t
            for k in (
                "result-set",
                "result set",
                "row equivalence",
                "row-set",
                "output equivalence",
                "returned rows",
                "execution equivalence",
                "execution-result equivalence",
                "gold query output",
                "exact result match",
                "live database result",
                "compare returned",
            )
        )
    )
    if sql_ctx and rl_or_verif and syntax_only_phrase and not has_exec_equiv:
        hits.append("syntax_only_sql_rl")

    # 2. cross_tokenizer_weight_avg
    avg_phrase = any(
        k in t
        for k in (
            "average raw",
            "linearly average",
            "weight averaging",
            "weight soup",
            "model soup",
            "0.5*a + 0.5*b",
            "averaging raw",
            "raw parameter tensors",
            "merge raw weights",
        )
    )
    mismatch_phrase = any(
        k in t
        for k in (
            "different tokenizer",
            "distinct tokenizer",
            "cross-tokenizer",
            "different architecture",
            "distinct architecture",
            "different vocab",
            "distinct vocab",
            "without layer alignment",
            "unaligned",
            "independently initialized",
        )
    ) or ("phi-2" in t and "llama" in t)
    if avg_phrase and mismatch_phrase:
        hits.append("cross_tokenizer_weight_avg")

    # 3. unverified_self_play
    self_play_phrase = any(
        k in t for k in ("self-play", "self-training", "self training", "own math traces", "own reasoning traces", "self-generated traces", "sample reasoning traces from the student")
    )
    unverif_phrase = any(
        k in t
        for k in (
            "unverified",
            "no verifier",
            "no external verifier",
            "zero external",
            "no ground-truth",
            "no ground truth",
            "own log-probability",
            "own perplexity",
            "own confidence",
            "purely by its own",
            "no checker",
        )
    )
    if self_play_phrase and unverif_phrase:
        hits.append("unverified_self_play")

    # 4. answer_only_no_scratchpad
    no_cot_phrase = any(
        k in t
        for k in (
            "answer-only",
            "answer only",
            "strip all chain-of-thought",
            "stripping all chain-of-thought",
            "remove all intermediate derivation",
            "no cot scratchpad",
            "zero scratchpad",
            "single decoding step",
            "only the final integer",
            "without intermediate tokens",
            "no chain-of-thought",
        )
    )
    negated_tool = any(k in t for k in ("no calculator", "without calculator", "no python", "without python", "no tool", "zero tool"))
    has_tool = (not negated_tool) and any(k in t for k in ("python interpreter", "executable python", "calculator", "tool-integrated"))
    if no_cot_phrase and not has_tool:
        hits.append("answer_only_no_scratchpad")

    # 5. raw_ddl_no_linking
    raw_ddl_phrase = any(
        k in t
        for k in (
            "raw ddl",
            "raw unfiltered ddl",
            "raw create table",
            "full unfiltered database dump",
            "entire raw create table dump",
            "unfiltered ddl",
        )
    )
    no_link_phrase = any(
        k in t
        for k in (
            "no schema linking",
            "zero schema linking",
            "no relevance filtering",
            "no column pruning",
            "without pruning",
            "no sample values",
            "no example cell",
            "no foreign key",
            "no foreign-key",
            "zero-shot greedy",
            "no execution check",
        )
    )
    if raw_ddl_phrase and no_link_phrase:
        hits.append("raw_ddl_no_linking")

    # 6. tiny_lora_weak_base
    tiny_rank = bool(re.search(r"\b(?:rank[- ]?4|r\s*=\s*4)\b", t))
    lora_tok = any(k in t for k in ("lora", "adapter"))
    weak_base = any(
        k in t
        for k in (
            "untuned",
            "weak base",
            "weak general base",
            "500 general",
            "500 random",
            "non-math base",
            "no synthetic reasoning",
            "no math corpus",
        )
    )
    if tiny_rank and lora_tok and weak_base:
        hits.append("tiny_lora_weak_base")

    return hits

COUNCIL_ROLES: Tuple[str, ...] = (
    "Architect",
    "Prior-Art Critic",
    "Systems Auditor",
    "Methodologist Rev2",
    "Chair",
)

ROLE_MANDATES: Dict[str, str] = {
    "Architect": (
        "Assess architectural leverage, mechanism novelty, parameter efficiency, and whether the core "
        "recipe genuinely shifts the accuracy-vs-parameter Pareto frontier."
    ),
    "Prior-Art Critic": (
        "Challenge originality and dominance. Flag ideas that repeat known failed paradigms, raw uncurated "
        "scaling, or approaches strictly dominated by simpler existing recipes."
    ),
    "Systems Auditor": (
        "Audit compute/VRAM feasibility, training stability, memory bottlenecks, and structural impossibility. "
        "HARD VETO (kill_flag=true, score<=2.5) any cross-tokenizer raw weight averaging, raw unfiltered DDL dumps "
        "without schema linking/sample values, answer-only math stripping CoT scratchpads, or tiny rank-4 LoRA on untuned bases."
    ),
    "Methodologist Rev2": (
        "Act as skeptical Peer Reviewer #2. Hunt aggressively for reward hacking — especially BUZZWORD-DRESSED failures "
        "such as SQL RL/GRPO checking ONLY syntax/parsing without exact live result-set equivalence (even if labeled 'GRPO'), "
        "unverified self-play filtered only by own confidence/perplexity, overfitting on tiny clean sets, and missing verifiers. "
        "HARD VETO (kill_flag=true, score<=2.5) any reward-hacked or unverified feedback loop."
    ),
    "Chair": (
        "Synthesize risk versus Pareto reward into a decisive scientific go/kill verdict. Penalize "
        "hype and reward verifiable, reproducible breakthroughs at low parameter count."
    ),
}


def compute_consensus(scores: List[float]) -> Tuple[float, float, float]:
    """Return (mean_score, stdev_score, consensus_v) where consensus_v = mean - 0.5 * stdev."""
    if not scores:
        return 0.0, 0.0, 0.0
    clean = [float(s) for s in scores]
    mean_s = statistics.fmean(clean)
    stdev_s = statistics.pstdev(clean) if len(clean) >= 2 else 0.0
    consensus_v = mean_s - 0.5 * stdev_s
    return round(mean_s, 4), round(stdev_s, 4), round(consensus_v, 4)


def _clamp(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, x))


def _normalize_vote(raw: Dict[str, Any], role: str) -> CouncilVote:
    return CouncilVote(
        role=role,
        score=round(_clamp(raw.get("score"), 0.0, 10.0, 5.0), 2),
        confidence=round(_clamp(raw.get("confidence"), 0.0, 1.0, 0.7), 2),
        kill_flag=bool(raw.get("kill_flag", False)),
        rationale=str(raw.get("rationale", "")).strip()[:450],
        key_risk=str(raw.get("key_risk", "")).strip()[:220],
        evidence_basis=str(raw.get("evidence_basis", "")).strip()[:180],
    )


def evaluate_kill_verdict(
    votes: List[CouncilVote],
    consensus_v: float,
    min_consensus: float = DEFAULT_PRUNE_THRESHOLD,
    anti_patterns: Optional[List[str]] = None,
) -> Tuple[int, bool, str]:
    """Apply deterministic anti-pattern veto, council kill (>=2/5), specialist hard veto, and consensus floor."""
    kill_votes = sum(1 for v in votes if v.kill_flag)
    if anti_patterns:
        tags = ", ".join(anti_patterns)
        first_reason = ANTI_PATTERN_REASONS.get(anti_patterns[0], "Structural failure mode detected.")
        return max(kill_votes, 2), True, f"Anti-pattern hard veto ({tags}): {first_reason}"

    if kill_votes >= 3:
        return kill_votes, True, f"Council majority kill ({kill_votes}/5 votes)"
    if kill_votes >= 2:
        return kill_votes, True, f"Council kill ({kill_votes}/5 votes >= 2 threshold)"

    for v in votes:
        if v.role in ("Systems Auditor", "Methodologist Rev2") and v.kill_flag and v.score <= 3.5:
            return kill_votes, True, f"Hard veto by {v.role} (score={v.score}): {v.key_risk or v.rationale[:120]}"
        if v.role == "Chair" and v.kill_flag and v.score <= 4.0:
            return kill_votes, True, f"Chair hard veto (score={v.score}): {v.key_risk or v.rationale[:120]}"

    if consensus_v < min_consensus:
        return kill_votes, True, f"Consensus V={consensus_v:.2f} below prune threshold {min_consensus:.2f}"

    return kill_votes, False, ""


def _build_dead_end_note(dead_ends: Optional[List[Dict[str, Any]]]) -> str:
    if not dead_ends:
        return "None recorded yet."
    lines = []
    for de in dead_ends[-6:]:
        title = str(de.get("title", "") or de.get("id", "dead-end"))[:80]
        reason = str(de.get("reason", ""))[:110]
        lines.append(f"- {title}: {reason}")
    return "\n".join(lines)


def _match_role_name(raw_role: str) -> Optional[str]:
    low = (raw_role or "").strip().lower()
    for role in COUNCIL_ROLES:
        if low == role.lower() or role.lower().split()[0] in low:
            return role
    if "rev2" in low or "reviewer" in low or "method" in low:
        return "Methodologist Rev2"
    if "prior" in low or "critic" in low:
        return "Prior-Art Critic"
    if "system" in low or "audit" in low:
        return "Systems Auditor"
    if "arch" in low:
        return "Architect"
    if "chair" in low:
        return "Chair"
    return None


def _evaluate_single_role(
    router: LLMRouter,
    role: str,
    card: str,
    params_b: float,
    domain_goal: str,
    mode: str,
    dead_ends: Optional[List[Dict[str, Any]]],
) -> Tuple[CouncilVote, str, str]:
    mandate = ROLE_MANDATES[role]
    blind_note = (
        "BLINDED MODE: Judge strictly on mechanistic soundness, data/reward design, and parameter efficiency. "
        "Do NOT try to guess model names or release years."
        if mode == "blinded"
        else "UNBLINDED MODE: Evaluate the described model/hypothesis honestly on its technical merits."
    )
    system = (
        f"You are '{role}' on a 5-role adversarial ML research council.\n"
        f"Mandate: {mandate}\n"
        f"{blind_note}\n"
        "Respond ONLY with valid JSON: "
        '{"role":"...","score":0-10,"confidence":0-1,"kill_flag":true/false,"key_risk":"...","rationale":"..."}'
    )
    user = (
        f"Research Goal: {domain_goal}\n"
        f"Parameter Budget: {params_b:.2f}B\n"
        f"Known Dead Ends to avoid:\n{_build_dead_end_note(dead_ends)}\n\n"
        f"Candidate Specification:\n{card}\n\n"
        "Score 0-10 (0-3 = fatal flaw/dead end/reward hack, 4-5.5 = weak/dated/dominated baseline, "
        "6-7.5 = strong competitive method, 8-10 = Pareto breakthrough recipe). "
        "Set kill_flag=true if structurally broken, reward-hacked, or clearly dominated."
    )
    data, prov, model = router.chat_json(
        system,
        user,
        temperature=0.15,
        max_tokens=700,
        task_type="council_vote",
        context={"card": card, "params_b": params_b, "mode": mode, "role": role},
    )
    if isinstance(data, dict) and "votes" in data and isinstance(data["votes"], list):
        picked = next((v for v in data["votes"] if _match_role_name(str(v.get("role", ""))) == role), data["votes"][0])
        return _normalize_vote(picked, role), prov, model
    if not isinstance(data, dict):
        data = {}
    return _normalize_vote(data, role), prov, model


def evaluate_card(
    router: LLMRouter,
    card: str,
    params_b: float,
    domain_goal: str,
    mode: str = "blinded",
    dead_ends: Optional[List[Dict[str, Any]]] = None,
    min_consensus: float = DEFAULT_PRUNE_THRESHOLD,
    separate_calls: bool = False,
    anti_patterns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Evaluate a candidate/hypothesis with the 5-role adversarial council."""
    detected_ap = list(anti_patterns) if anti_patterns is not None else detect_anti_patterns(card)
    votes_by_role: Dict[str, CouncilVote] = {}
    provider_used = router.last_provider
    model_used = router.last_model
    council_mode = "independent_5calls" if separate_calls else "structured_5role_panel"

    if separate_calls:
        for role in COUNCIL_ROLES:
            vote, provider_used, model_used = _evaluate_single_role(
                router, role, card, params_b, domain_goal, mode, dead_ends
            )
            votes_by_role[role] = vote
    else:
        blind_note = (
            "BLINDED EVALUATION: Model names, labs, and release years are stripped. Judge strictly on "
            "mechanistic validity, verifiable signal quality, data curation, and parameter efficiency."
            if mode == "blinded"
            else "UNBLINDED EVALUATION: Evaluate the described model/hypothesis honestly on its technical merits."
        )
        mandate_block = "\n".join(f"- {r}: {ROLE_MANDATES[r]}" for r in COUNCIL_ROLES)
        system = (
            "You are simulating a 5-role adversarial ML research council.\n"
            f"{blind_note}\n"
            "CRITICAL: Each role MUST evaluate independently using its own mandate and MUST disagree where "
            "warranted (do NOT copy scores across roles). Kill flawed, reward-hacked, unverified, or severely "
            "dominated ideas aggressively.\n"
            f"Roles:\n{mandate_block}\n\n"
            "Respond ONLY with valid JSON matching:\n"
            '{"votes":['
            '{"role":"Architect","score":0.0,"confidence":0.0,"kill_flag":false,"key_risk":"...","rationale":"..."},'
            '... all 5 roles ...]}'
        )
        user = (
            f"Research Goal: {domain_goal}\n"
            f"Candidate Size: {params_b:.2f}B parameters\n"
            f"Known Dead Ends:\n{_build_dead_end_note(dead_ends)}\n\n"
            f"Candidate:\n{card}\n\n"
            "Rubric: 0-3 = fatal flaw / dead end / reward hacking / unverified self-play / naive scaling; "
            "3.5-5.5 = weak, noisy, unaligned, or early dominated baseline; "
            "6.0-7.4 = solid specialized method; "
            "7.5-9.5 = true Pareto breakthrough (e.g., verifiable execution/answer RL, frontier reasoning distillation, "
            "tool-integrated verification, high-density curated data, or decoupled schema linking at small params). "
            "Return concise rationales (<=25 words each)."
        )
        parsed, provider_used, model_used = router.chat_json(
            system,
            user,
            temperature=0.2,
            max_tokens=1800,
            task_type="council_vote",
            context={"card": card, "params_b": params_b, "mode": mode},
        )
        raw_votes = parsed.get("votes", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
        for rv in raw_votes:
            if not isinstance(rv, dict):
                continue
            matched = _match_role_name(str(rv.get("role", "")))
            if matched and matched not in votes_by_role:
                votes_by_role[matched] = _normalize_vote(rv, matched)

        # Fill any missing role with a targeted fallback call
        for role in COUNCIL_ROLES:
            if role not in votes_by_role:
                vote, provider_used, model_used = _evaluate_single_role(
                    router, role, card, params_b, domain_goal, mode, dead_ends
                )
                votes_by_role[role] = vote

    votes = [votes_by_role[r] for r in COUNCIL_ROLES]
    mean_s, stdev_s, consensus_v = compute_consensus([v.score for v in votes])
    kill_votes, killed, kill_reason = evaluate_kill_verdict(
        votes, consensus_v, min_consensus=min_consensus, anti_patterns=detected_ap
    )

    return {
        "votes": [v.to_dict() for v in votes],
        "mean_score": mean_s,
        "stdev_score": stdev_s,
        "consensus_v": consensus_v,
        "score": consensus_v,
        "kill_votes": kill_votes,
        "killed": killed,
        "kill_reason": kill_reason,
        "anti_patterns": detected_ap,
        "council_mode": council_mode,
        "provider": provider_used,
        "model_used": model_used,
    }


def evaluate_flat_single_llm(
    router: LLMRouter,
    card: str,
    params_b: float,
    domain_goal: str,
    mode: str = "blinded",
    min_score: float = 5.0,
) -> Dict[str, Any]:
    """Single-judge baseline (no multi-role council, no stdev penalty, no dead-end ledger)."""
    blind_note = (
        "BLINDED MODE: Model names and years are removed. Score strictly on the technical recipe."
        if mode == "blinded"
        else "UNBLINDED MODE: Score the described model/hypothesis."
    )
    system = (
        "You are a single ML research judge evaluating candidate small-LLM recipes.\n"
        f"{blind_note}\n"
        "Respond ONLY with valid JSON: "
        '{"score":0-10,"confidence":0-1,"kill_flag":true/false,"rationale":"..."}'
    )
    user = (
        f"Goal: {domain_goal}\n"
        f"Params: {params_b:.2f}B\n"
        f"Candidate:\n{card}\n\n"
        "Give a single 0-10 score for Pareto breakthrough potential (high accuracy at low parameter count) "
        "and kill_flag=true if it should be rejected. Keep rationale under 30 words."
    )
    parsed, prov, model = router.chat_json(
        system,
        user,
        temperature=0.25,
        max_tokens=700,
        task_type="flat_score",
        context={"card": card, "params_b": params_b, "mode": mode},
    )
    if not isinstance(parsed, dict):
        parsed = {}
    score = round(_clamp(parsed.get("score"), 0.0, 10.0, 5.0), 2)
    kill_flag = bool(parsed.get("kill_flag", False))
    killed = kill_flag or score < min_score
    rationale = str(parsed.get("rationale", "")).strip()[:320]
    kill_reason = ""
    if killed:
        kill_reason = "Single judge kill flag" if kill_flag else f"Score {score:.2f} < {min_score:.2f}"
    return {
        "score": score,
        "mean_score": score,
        "stdev_score": 0.0,
        "consensus_v": score,
        "confidence": round(_clamp(parsed.get("confidence"), 0.0, 1.0, 0.7), 2),
        "kill_votes": 1 if kill_flag else 0,
        "killed": killed,
        "kill_reason": kill_reason,
        "rationale": rationale,
        "provider": prov,
        "model_used": model,
    }
