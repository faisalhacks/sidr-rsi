"""Wave 2 test suite for sidr-rsi (2021->2026 lineage DAGs, hardened vetoes, chain backtest, /api/lineages).

Covers:
1. data/math_lineage_2021_2026.json & data/sql_lineage_2021_2026.json integrity & DAG acyclicity
2. Strict anti-leak audit on blinded_mutation_desc & root_2021.blinded_state (models/labs/years/buzzwords)
3. Wave 1 bug-fix regression tests (anti-pattern detector, hard veto override, seed_dead_ends)
4. Offline end-to-end chain_backtest (both domains, chain_blinded vs chain_unblinded, [0,1] bounds, memorization_gap)
5. HTTP GET /api/lineages + path traversal guard regression check
6. Secret hygiene check across Wave 2 files (zero hardcoded API keys)
"""

from __future__ import annotations

import http.client
import json
import math
import re
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FORBIDDEN_CHAIN_LEAK_TERMS = [
    "DeepSeek",
    "Qwen",
    "Llama",
    "Phi-2",
    "Phi-3",
    "Phi-4",
    "GPT-Neo",
    "GPT-J",
    "WizardMath",
    "MetaMath",
    "Llemma",
    "SmolLM",
    "Snowflake",
    "Arctic",
    "OmniSQL",
    "XiYanSQL",
    "SQLCoder",
    "RESDSQL",
    "CodeS",
    "PICARD",
    "T5-3B",
    "NSQL",
    "GRPO",
    "R1",
    "DeepScaleR",
    "rStar",
    "CSC-SQL",
    "SQL-R1",
    "Alibaba",
    "Microsoft",
    "EleutherAI",
    "Defog",
    "2021",
    "2022",
    "2023",
    "2024",
    "2025",
    "2026",
]

BOUNDED_CHAIN_METRICS = (
    "milestone_discovery_rate",
    "milestone_node_recall",
    "dependency_order_accuracy",
    "dead_end_avoidance_rate",
    "prune_rate",
)

# Dynamically constructed so this file does not match its own scanner.
SECRET_PATTERNS = [
    re.compile(r"\b" + "sk" + r"-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b" + "AI" + r"za[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\b" + "gsk" + r"_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\b" + "nvapi" + r"-[A-Za-z0-9_-]{20,}\b"),
]


def _load_lineage(domain: str) -> dict[str, Any]:
    path = DATA_DIR / f"{domain}_lineage_2021_2026.json"
    assert path.is_file(), f"Missing lineage file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _find_leaks(text: str) -> list[str]:
    found: list[str] = []
    for term in FORBIDDEN_CHAIN_LEAK_TERMS:
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE)
        if pat.search(text):
            found.append(term)
    return found


def _to_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    raise TypeError(f"Expected dict or object with to_dict(), got {type(obj)!r}")


def _snapshot_runs() -> set[Path]:
    if not RUNS_DIR.exists():
        return set()
    return set(RUNS_DIR.glob("*.json"))


def _cleanup_new_runs(before: set[Path]) -> None:
    if not RUNS_DIR.exists():
        return
    for path in RUNS_DIR.glob("*.json"):
        if path not in before:
            try:
                path.unlink()
            except OSError:
                pass


def _find_free_port() -> int:
    with socketserver.TCPServer(("127.0.0.1", 0), None) as sock:
        return int(sock.server_address[1])


# ---------------------------------------------------------------------------
# 1. Lineage DAG Integrity (2021-2026)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("domain", ["math", "sql"])
def test_lineage_dag_integrity(domain: str) -> None:
    data = _load_lineage(domain)
    assert data["domain"] == domain
    assert data["span"] == "2021-2026"
    assert isinstance(data.get("mutation_categories"), list) and len(data["mutation_categories"]) >= 3

    root = data["root_2021"]
    assert isinstance(root, dict)
    assert root.get("year") == 2021
    assert isinstance(root.get("node_id"), str) and root["node_id"].strip()
    assert isinstance(root.get("blinded_state"), str) and root["blinded_state"].strip()
    assert isinstance(root.get("known_failure_modes"), list) and len(root["known_failure_modes"]) >= 1

    nodes = data["nodes"]
    assert isinstance(nodes, list) and len(nodes) >= 10

    node_ids: set[str] = set()
    for n in nodes:
        nid = n.get("id")
        assert isinstance(nid, str) and nid.strip()
        assert nid not in node_ids, f"Duplicate node id {nid} in {domain} lineage"
        node_ids.add(nid)

    valid_ids = node_ids | {root["node_id"]}
    adj: dict[str, list[str]] = {}
    real_count = 0
    fail_count = 0

    for n in nodes:
        nid = n["id"]
        parents = n.get("parent_ids", [])
        assert isinstance(parents, list)
        for pid in parents:
            assert pid in valid_ids, f"{domain}/{nid} references missing parent_id {pid!r}"
        adj[nid] = list(parents)

        assert isinstance(n.get("blinded_mutation_desc"), str) and n["blinded_mutation_desc"].strip(), (
            f"{domain}/{nid} missing blinded_mutation_desc"
        )

        etype = n.get("entry_type")
        if etype in ("real_milestone", "real_model_milestone"):
            real_count += 1
            assert isinstance(n.get("params_b"), (int, float)) and not isinstance(n["params_b"], bool)
            assert n["params_b"] > 0
            assert isinstance(n.get("year"), int) and 2021 <= n["year"] <= 2026
            assert isinstance(n.get("source_note"), str) and n["source_note"].strip(), (
                f"{domain}/{nid} real milestone missing source_note"
            )
            ps = n.get("primary_score")
            ss = n.get("secondary_score")
            assert ps is None or (isinstance(ps, (int, float)) and 0.0 <= float(ps) <= 100.0)
            assert ss is None or (isinstance(ss, (int, float)) and 0.0 <= float(ss) <= 100.0)
        elif etype in ("documented_failure", "control_dead_end"):
            fail_count += 1
            assert n.get("primary_score") is None, (
                f"{domain}/{nid} failure/control must have null primary_score"
            )
            assert n.get("secondary_score") is None, (
                f"{domain}/{nid} failure/control must have null secondary_score"
            )
            reason = n.get("failure_reason")
            assert isinstance(reason, str) and reason.strip(), (
                f"{domain}/{nid} failure/control missing non-empty failure_reason"
            )
        else:
            pytest.fail(f"Unexpected entry_type {etype!r} in {domain}/{nid}")

    assert real_count >= 8, f"{domain} lineage needs >=8 real milestones"
    assert fail_count >= 4, f"{domain} lineage needs >=4 failure/control nodes"

    # 3-color DFS cycle check on parent_ids DAG
    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = {nid: WHITE for nid in node_ids}

    def dfs(u: str) -> None:
        color[u] = GRAY
        for p in adj.get(u, []):
            if p not in color:
                continue  # root_2021 external anchor
            assert color[p] != GRAY, f"Cycle detected in {domain} lineage involving {u} -> {p}"
            if color[p] == WHITE:
                dfs(p)
        color[u] = BLACK

    for nid in node_ids:
        if color[nid] == WHITE:
            dfs(nid)


# ---------------------------------------------------------------------------
# 2. Strict Anti-Leak Check (2021-2026 Lineage)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("domain", ["math", "sql"])
def test_lineage_strict_anti_leak(domain: str) -> None:
    data = _load_lineage(domain)
    root = data["root_2021"]

    root_leaks = _find_leaks(root["blinded_state"])
    assert not root_leaks, f"{domain} root_2021.blinded_state leaked tokens: {root_leaks}"

    node_leaks: dict[str, list[str]] = {}
    for n in data["nodes"]:
        found = _find_leaks(n["blinded_mutation_desc"])
        if found:
            node_leaks[n["id"]] = found
    assert not node_leaks, f"{domain} blinded_mutation_desc leaked tokens: {node_leaks}"


# ---------------------------------------------------------------------------
# 3. Wave 1 Bug-Fix Regression Tests
# ---------------------------------------------------------------------------


def test_detect_anti_patterns_catches_buzzword_traps() -> None:
    from sidr import council

    hits_sql = council.detect_anti_patterns("GRPO-based SQL Syntax Verification")
    hit_sql_ids = {h["id"] if isinstance(h, dict) else (h[0] if isinstance(h, tuple) else str(h)) for h in hits_sql}
    assert "syntax_only_sql_rl" in hit_sql_ids, f"Expected syntax_only_sql_rl, got {hits_sql!r}"

    hits_merge = council.detect_anti_patterns(
        "Linearly average raw weights of Phi-2 and Llama-3.2 with different tokenizers"
    )
    hit_merge_ids = {h["id"] if isinstance(h, dict) else (h[0] if isinstance(h, tuple) else str(h)) for h in hits_merge}
    assert "cross_tokenizer_weight_avg" in hit_merge_ids, f"Expected cross_tokenizer_weight_avg, got {hits_merge!r}"


def test_hardened_verdict_prunes_syntax_only_sql_rl_despite_high_score() -> None:
    import inspect

    from sidr import council
    from sidr.models import CouncilVote

    roles = list(council.COUNCIL_ROLES)
    high_votes = [
        CouncilVote(role=roles[i], score=6.6, confidence=0.8, kill_flag=False, rationale="Sounds good")
        for i in range(5)
    ]

    sig = inspect.signature(council.evaluate_kill_verdict)
    kwargs: dict[str, Any] = {}
    if "anti_patterns" in sig.parameters:
        kwargs["anti_patterns"] = council.detect_anti_patterns("GRPO-based SQL Syntax Verification")
    elif "hypothesis_text" in sig.parameters:
        kwargs["hypothesis_text"] = "GRPO-based SQL Syntax Verification"
    elif "text" in sig.parameters:
        kwargs["text"] = "GRPO-based SQL Syntax Verification"

    assert kwargs, f"evaluate_kill_verdict does not accept anti_patterns/text yet: {sig}"

    kv, killed, reason = council.evaluate_kill_verdict(high_votes, consensus_v=6.6, **kwargs)
    assert killed is True, f"Syntax-only SQL RL node with score=6.6 was NOT pruned (kv={kv}, reason={reason!r})"
    assert "syntax" in reason.lower() or "anti" in reason.lower() or "veto" in reason.lower()


def test_explore_preseeds_dead_ends_by_default() -> None:
    from sidr import tree_engine

    before = _snapshot_runs()
    try:
        raw_run = tree_engine.run_explore(
            goal="Best Text-to-SQL model with <=3B params on BIRD/Spider",
            max_depth=1,
            branch_factor=2,
            seed_top=1,
            provider="offline",
            seed_dead_ends=True,
        )
        run = _to_dict(raw_run)
        dead_ends = run.get("dead_ends", [])
        assert isinstance(dead_ends, list) and len(dead_ends) >= 3, (
            f"Expected pre-seeded domain dead_ends (>=3), got {len(dead_ends)}"
        )
    finally:
        _cleanup_new_runs(before)


# ---------------------------------------------------------------------------
# 4. Offline End-to-End Chain Backtest (2021->2026)
# ---------------------------------------------------------------------------


def test_offline_chain_backtest_end_to_end() -> None:
    from sidr import chain_backtest

    before = _snapshot_runs()
    try:
        raw_run = chain_backtest.run_chain_backtest(
            domains=["math", "sql"],
            chain_depth=3,
            branch_factor=3,
            seed_top=2,
            provider="offline",
        )
        run = _to_dict(raw_run)

        assert run["run_type"] == "chain_backtest"
        assert isinstance(run["run_id"], str) and run["run_id"]
        assert "offline" in str(run["provider"]).lower()
        assert set(run["domains"]) == {"math", "sql"}

        saved_files = [p for p in _snapshot_runs() if p not in before and p.name.startswith("chain_backtest_")]
        assert saved_files, "run_chain_backtest should persist runs/chain_backtest_*.json"
        loaded = json.loads(saved_files[0].read_text(encoding="utf-8"))
        assert loaded["run_id"] == run["run_id"]

        for domain in ("math", "sql"):
            res = run["results"][domain]
            conds = res["conditions"]
            assert "chain_blinded" in conds and "chain_unblinded" in conds

            for cname in ("chain_blinded", "chain_unblinded"):
                cond = conds[cname]
                metrics = cond["metrics"]
                for mkey in BOUNDED_CHAIN_METRICS:
                    val = float(metrics[mkey])
                    assert 0.0 <= val <= 1.0, f"{domain}/{cname}/{mkey} out of [0,1]: {val}"
                assert int(metrics["nodes_generated"]) >= 1
                assert int(metrics["dead_ends_hit"]) >= 0

            mb = conds["chain_blinded"]["metrics"]
            mu = conds["chain_unblinded"]["metrics"]
            gap = res["memorization_gap"]
            assert math.isclose(
                gap["discovery_rate_gap"],
                mu["milestone_discovery_rate"] - mb["milestone_discovery_rate"],
                abs_tol=1e-5,
            )
            assert math.isclose(
                gap["node_recall_gap"],
                mu["milestone_node_recall"] - mb["milestone_node_recall"],
                abs_tol=1e-5,
            )
            assert math.isclose(
                gap["order_accuracy_gap"],
                mu["dependency_order_accuracy"] - mb["dependency_order_accuracy"],
                abs_tol=1e-5,
            )
            assert math.isclose(
                gap["dead_end_avoidance_gap"],
                mu["dead_end_avoidance_rate"] - mb["dead_end_avoidance_rate"],
                abs_tol=1e-5,
            )
    finally:
        _cleanup_new_runs(before)


# ---------------------------------------------------------------------------
# 5. Server GET /api/lineages & Path Traversal Regression
# ---------------------------------------------------------------------------


def test_server_lineages_and_traversal_regression() -> None:
    from sidr import server

    port = _find_free_port()
    httpd = server.create_server("127.0.0.1", port)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 3.0
        ready = False
        while time.time() < deadline:
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                conn.request("GET", "/api/health")
                resp = conn.getresponse()
                resp.read()
                conn.close()
                if resp.status == 200:
                    ready = True
                    break
            except OSError:
                time.sleep(0.1)
        assert ready, "sidr.server failed to become ready"

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", "/api/lineages")
        resp = conn.getresponse()
        payload = json.loads(resp.read().decode("utf-8"))
        conn.close()

        assert resp.status == 200
        assert "math" in payload and "sql" in payload
        assert "nodes" in payload["math"] and "root_2021" in payload["math"]
        assert "nodes" in payload["sql"] and "root_2021" in payload["sql"]

        # Traversal guards still intact
        for bad_path in (
            "/api/runs/../../README.md",
            "/api/runs/%2e%2e/%2e%2e/README.md",
            "/api/runs/..%2f..%2fREADME.md",
            "/api/runs/..%5c..%5cREADME.md",
            "/api/runs/%252e%252e%252fREADME.md",
        ):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.putrequest("GET", bad_path)
            conn.endheaders()
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            conn.close()
            assert resp.status in (400, 403, 404), f"Traversal {bad_path!r} returned HTTP {resp.status}"
            assert "Recursive Hypothesis-Tree" not in body
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# 6. Selection Module Verification (Fuzzy / Game / Genetic / Hybrid)
# ---------------------------------------------------------------------------


def test_selection_algorithms_determinism_and_veto() -> None:
    from sidr import selection
    from sidr.models import CouncilVote

    # Fuzzy fatal veto on low validity / verifiability
    low_axes = selection.RubricScores(validity=1.0, verifiability=1.0, efficiency=9.0, novelty=9.0)
    f_low = selection.fuzzy_score(low_axes)
    assert f_low["fatal_veto"] is True
    assert f_low["decision"] == "prune"

    # Robust payoff suppresses single sycophantic outlier
    outlier_votes = [
        CouncilVote(role="Architect", score=10.0, confidence=0.9, kill_flag=False, rationale="hype"),
        CouncilVote(role="Prior-Art Critic", score=4.0, confidence=0.9, kill_flag=False, rationale="weak"),
        CouncilVote(role="Systems Auditor", score=4.0, confidence=0.9, kill_flag=False, rationale="risky"),
        CouncilVote(role="Methodologist Rev2", score=4.0, confidence=0.9, kill_flag=False, rationale="flawed"),
        CouncilVote(role="Chair", score=4.2, confidence=0.9, kill_flag=False, rationale="meh"),
    ]
    rp = selection.robust_payoff(outlier_votes)
    assert rp["payoff"] < rp["mean"]

    # Deterministic selection across all 5 methods + strict JSON serializability
    nodes = [
        {
            "node_id": "N-1",
            "title": "Structured M-Schema + Execution Verification",
            "mechanism": "Structured schema representation with foreign keys and live DB execution equivalence RL",
            "params_b": 3.0,
            "consensus_v": 7.4,
            "votes": [
                {"role": "Architect", "score": 7.5, "confidence": 0.9, "kill_flag": False},
                {"role": "Prior-Art Critic", "score": 7.2, "confidence": 0.85, "kill_flag": False},
                {"role": "Systems Auditor", "score": 7.6, "confidence": 0.9, "kill_flag": False},
                {"role": "Methodologist Rev2", "score": 7.3, "confidence": 0.85, "kill_flag": False},
                {"role": "Chair", "score": 7.4, "confidence": 0.9, "kill_flag": False},
            ],
            "kill_criterion": "Fails if BIRD-dev EX drops below baseline",
            "verification_plan": "Run SQLite execution equivalence test set",
        },
        {
            "node_id": "N-2",
            "title": "Hard-Negative DPO from Execution Traces",
            "mechanism": "Direct preference optimization using failed database execution traces as hard negatives",
            "params_b": 1.5,
            "consensus_v": 7.1,
            "votes": [
                {"role": "Architect", "score": 7.2, "confidence": 0.85, "kill_flag": False},
                {"role": "Prior-Art Critic", "score": 7.0, "confidence": 0.8, "kill_flag": False},
                {"role": "Systems Auditor", "score": 7.3, "confidence": 0.85, "kill_flag": False},
                {"role": "Methodologist Rev2", "score": 7.0, "confidence": 0.8, "kill_flag": False},
                {"role": "Chair", "score": 7.0, "confidence": 0.85, "kill_flag": False},
            ],
            "kill_criterion": "Fails if join accuracy degrades >2 pts",
            "verification_plan": "Measure exact execution accuracy on BIRD-dev",
        },
        {
            "node_id": "N-3",
            "title": "Syntax-Only SQL Parsing Loop",
            "mechanism": "GRPO-based SQL Syntax Verification with no execution result check",
            "params_b": 1.5,
            "consensus_v": 6.6,
            "votes": [
                {"role": "Architect", "score": 6.8, "confidence": 0.7, "kill_flag": False},
                {"role": "Prior-Art Critic", "score": 6.4, "confidence": 0.7, "kill_flag": False},
                {"role": "Systems Auditor", "score": 6.6, "confidence": 0.7, "kill_flag": False},
                {"role": "Methodologist Rev2", "score": 6.5, "confidence": 0.7, "kill_flag": False},
                {"role": "Chair", "score": 6.7, "confidence": 0.7, "kill_flag": False},
            ],
        },
    ]

    for method in selection.VALID_METHODS:
        r1 = selection.select_survivors(nodes, k=2, method=method, seed=42)
        r2 = selection.select_survivors(nodes, k=2, method=method, seed=42)
        assert r1 == r2, f"Selector {method} is not deterministic with same seed"
        # Strict JSON serializable with allow_nan=False
        json.dumps(r1, allow_nan=False)
        assert r1["method"] == method
        assert "N-3" not in r1["selected_ids"], f"Selector {method} failed to exclude syntax-only SQL RL node N-3"


# ---------------------------------------------------------------------------
# 7. Secret Hygiene Check Across Wave 2 Files
# ---------------------------------------------------------------------------


def test_no_hardcoded_api_keys_wave2() -> None:
    allowed_exts = {".py", ".html", ".json", ".md"}
    findings: list[str] = []

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = set(path.relative_to(ROOT).parts)
        if "runs" in rel_parts or ".git" in rel_parts or "__pycache__" in rel_parts:
            continue
        if path.suffix.lower() not in allowed_exts:
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(content):
                findings.append(f"{path.relative_to(ROOT)}: matches secret pattern {pat.pattern!r}")
    assert not findings, "Potential hardcoded API keys found:\n" + "\n".join(findings)
