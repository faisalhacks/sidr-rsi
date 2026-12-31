"""Data models for sidr-rsi."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


def _serialize(obj: Any) -> Any:
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize(x) for x in obj]
    return obj


@dataclass
class CouncilVote:
    role: str
    score: float
    confidence: float
    kill_flag: bool
    rationale: str
    key_risk: str = ""
    evidence_basis: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HypothesisNode:
    node_id: str
    tree_id: str
    parent_node_id: Optional[str] = None
    depth_level: int = 0
    title: str = ""
    base_model: str = ""
    mechanism: str = ""
    params_b: float = 3.0
    mutation_type: str = "root"
    vram_fp16_gb: float = 0.0
    vram_int4_gb: float = 0.0
    kill_criterion: str = ""
    expected_gain: str = ""
    verification_plan: str = ""
    status: str = "proposed"  # root | proposed | sim_tested | council_passed | pruned | seeded_child
    tier1_sim: Dict[str, Any] = field(default_factory=dict)
    votes: List[CouncilVote] = field(default_factory=list)
    mean_score: float = 0.0
    stdev_score: float = 0.0
    consensus_v: float = 0.0
    kill_votes: int = 0
    killed: bool = False
    kill_reason: str = ""
    spawned_tree_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "tree_id": self.tree_id,
            "parent_node_id": self.parent_node_id,
            "depth_level": self.depth_level,
            "title": self.title,
            "base_model": self.base_model,
            "mechanism": self.mechanism,
            "params_b": self.params_b,
            "mutation_type": self.mutation_type,
            "vram_fp16_gb": self.vram_fp16_gb,
            "vram_int4_gb": self.vram_int4_gb,
            "kill_criterion": self.kill_criterion,
            "expected_gain": self.expected_gain,
            "verification_plan": self.verification_plan,
            "status": self.status,
            "tier1_sim": _serialize(self.tier1_sim),
            "votes": [v.to_dict() for v in self.votes],
            "mean_score": self.mean_score,
            "stdev_score": self.stdev_score,
            "consensus_v": self.consensus_v,
            "kill_votes": self.kill_votes,
            "killed": self.killed,
            "kill_reason": self.kill_reason,
            "spawned_tree_id": self.spawned_tree_id,
        }


@dataclass
class CandidateResult:
    id: str
    name: str
    entry_type: str
    year: Optional[int]
    params_b: float
    primary_score: Optional[float]
    secondary_score: Optional[float]
    is_breakthrough: bool
    is_pareto_target: bool
    is_target: bool
    is_control_dead_end: bool
    tier_label: str
    source_note: str
    failure_reason: str = ""
    blinded_card: str = ""
    unblinded_card: str = ""
    evaluations: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _serialize(asdict(self))


@dataclass
class BacktestRun:
    run_id: str
    timestamp: str
    provider: str
    model_used: str
    domains: List[str]
    results: Dict[str, Any]
    usage: Dict[str, Any] = field(default_factory=dict)
    run_type: str = "backtest"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_type": self.run_type,
            "timestamp": self.timestamp,
            "provider": self.provider,
            "model_used": self.model_used,
            "domains": list(self.domains),
            "results": _serialize(self.results),
            "usage": _serialize(self.usage),
        }


@dataclass
class ExploreRun:
    run_id: str
    timestamp: str
    goal: str
    constraints: Dict[str, Any]
    provider: str
    model_used: str
    max_depth: int
    branch_factor: int
    seed_top: int
    trees: List[Dict[str, Any]]
    nodes: List[Dict[str, Any]]
    dead_ends: List[Dict[str, Any]]
    top_survivors: List[Dict[str, Any]]
    usage: Dict[str, Any] = field(default_factory=dict)
    run_type: str = "explore"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_type": self.run_type,
            "timestamp": self.timestamp,
            "goal": self.goal,
            "constraints": _serialize(self.constraints),
            "provider": self.provider,
            "model_used": self.model_used,
            "max_depth": self.max_depth,
            "branch_factor": self.branch_factor,
            "seed_top": self.seed_top,
            "trees": _serialize(self.trees),
            "nodes": _serialize(self.nodes),
            "dead_ends": _serialize(self.dead_ends),
            "top_survivors": _serialize(self.top_survivors),
            "usage": _serialize(self.usage),
        }
