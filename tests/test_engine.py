"""Comprehensive test suite for sidr-rsi.

Covers:
1. Datasets integrity (math_lineage.json & sql_lineage.json)
2. Blinding anti-leak audit (forbidden model/lab/year terms absent from blinded_card)
3. Pareto frontier correctness & consensus formula (V = mean - 0.5 * stdev)
4. Dead-end similarity deduplication
5. Offline end-to-end backtest (both math & sql, all 5 baselines, metric bounds, hindsight_leak_gap)
6. Offline end-to-end recursive explore (max_depth=2, >=2 trees, dead_ends, valid node refs)
7. Server HTTP smoke test & path traversal rejection
8. Secret hygiene check (zero hardcoded API keys)
"""

from __future__ import annotations

import http.client
import inspect
import json
import math
import re
import socketserver
import statistics
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FORBIDDEN_LEAK_TERMS = [
    "DeepSeek",
    "Qwen",
    "Llama",
    "Phi-2",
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
    "2021",
    "2022",
    "2023",
    "2024",
    "2025",
    "Alibaba",
    "Microsoft",
    "EleutherAI",
    "Defog",
]

EXPECTED_BASELINES = {
    "random",
    "flat_single_llm_blinded",
    "flat_single_llm_unblinded",
    "sidr_rsi_blinded",
    "sidr_rsi_unblinded",
}

BOUNDED_METRICS = (
    "recall_at_k",
    "precision_at_k",
    "false_prune_rate",
    "dead_end_pass_rate",
    "pairwise_auc",
)

# Built dynamically so this test file never triggers its own secret scanner.
SECRET_PATTERNS = [
    re.compile(r"\b" + "sk" + r"-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b" + "AI" + r"za[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\b" + "gsk" + r"_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\b" + "nvapi" + r"-[A-Za-z0-9_-]{20,}\b"),
]


def _load_raw_dataset(domain: str) -> dict[str, Any]:
    path = DATA_DIR / f"{domain}_lineage.json"
    assert path.is_file(), f"Missing dataset file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _to_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    raise TypeError(f"Expected dict or dataclass with to_dict(), got {type(obj)!r}")


def _find_free_port() -> int:
    with socketserver.TCPServer(("127.0.0.1", 0), None) as sock:
        return int(sock.server_address[1])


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


def _find_leaks(text: str) -> list[str]:
    found: list[str] = []
    for term in FORBIDDEN_LEAK_TERMS:
        if re.match(r"^[A-Za-z0-9-]+$", term):
            pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE)
        else:
            pattern = re.compile(re.escape(term), re.IGNORECASE)
        if pattern.search(text):
            found.append(term)
    return found


def _reference_pareto_ids(candidates: list[dict[str, Any]], primary_metric: str) -> set[str]:
    """Reference Pareto frontier: maximize primary_metric, minimize params_b."""
    eligible = [
        c for c in candidates
        if c.get("entry_type") == "real_model_milestone"
        and isinstance(c.get(primary_metric), (int, float))
        and isinstance(c.get("params_b"), (int, float))
    ]
    frontier: set[str] = set()
    for a in eligible:
        a_score = float(a[primary_metric])
        a_params = float(a["params_b"])
        dominated = False
        for b in eligible:
            if b["id"] == a["id"]:
                continue
            b_score = float(b[primary_metric])
            b_params = float(b["params_b"])
            if b_params <= a_params and b_score >= a_score and (b_params < a_params or b_score > a_score):
                dominated = True
                break
        if not dominated:
            frontier.add(a["id"])
    return frontier


# ---------------------------------------------------------------------------
# 1. Dataset Integrity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("domain", ["math", "sql"])
def test_dataset_integrity(domain: str) -> None:
    ds = _load_raw_dataset(domain)
    primary = ds["primary_metric"]
    secondary = ds["secondary_metric"]
    candidates = ds["candidates"]

    assert ds["domain"] == domain
    assert isinstance(ds["size_limit_b"], (int, float)) and ds["size_limit_b"] > 0
    assert isinstance(ds["strict_small_limit_b"], (int, float)) and ds["strict_small_limit_b"] > 0
    assert len(candidates) >= 10

    seen_ids: set[str] = set()
    real_count = 0
    dead_count = 0

    for cand in candidates:
        cid = cand.get("id")
        assert isinstance(cid, str) and cid.strip(), f"Missing id in {domain}: {cand}"
        assert cid not in seen_ids, f"Duplicate id {cid} in {domain}"
        seen_ids.add(cid)

        # Zero empty blinded_card or unblinded_card
        assert isinstance(cand.get("blinded_card"), str) and cand["blinded_card"].strip(), (
            f"{domain}/{cid} has empty blinded_card"
        )
        assert isinstance(cand.get("unblinded_card"), str) and cand["unblinded_card"].strip(), (
            f"{domain}/{cid} has empty unblinded_card"
        )

        # Numeric params_b
        assert isinstance(cand.get("params_b"), (int, float)) and not isinstance(cand["params_b"], bool)
        assert cand["params_b"] > 0

        entry_type = cand.get("entry_type")
        if entry_type == "real_model_milestone":
            real_count += 1
            p_val = cand.get(primary)
            s_val = cand.get(secondary)
            has_primary = isinstance(p_val, (int, float)) and not isinstance(p_val, bool)
            has_secondary = isinstance(s_val, (int, float)) and not isinstance(s_val, bool)
            assert has_primary or has_secondary, (
                f"{domain}/{cid} real_model_milestone lacks both {primary} and {secondary}"
            )
            if has_primary:
                assert 0.0 <= float(p_val) <= 100.0, f"{domain}/{cid} {primary} out of [0,100]: {p_val}"
            if has_secondary:
                assert 0.0 <= float(s_val) <= 100.0, f"{domain}/{cid} {secondary} out of [0,100]: {s_val}"
            assert isinstance(cand.get("source_note"), str) and cand["source_note"].strip(), (
                f"{domain}/{cid} missing source_note"
            )
        elif entry_type == "control_dead_end":
            dead_count += 1
            assert cand.get(primary) is None, (
                f"{domain}/{cid} control_dead_end must have null {primary}"
            )
            assert cand.get(secondary) is None, (
                f"{domain}/{cid} control_dead_end must have null {secondary}"
            )
            assert isinstance(cand.get("failure_reason"), str) and cand["failure_reason"].strip(), (
                f"{domain}/{cid} control_dead_end missing failure_reason"
            )
        else:
            pytest.fail(f"Unexpected entry_type {entry_type!r} in {domain}/{cid}")

    assert real_count >= 5, f"{domain} needs >=5 real milestones"
    assert dead_count >= 3, f"{domain} needs >=3 control dead ends"


# ---------------------------------------------------------------------------
# 2. Blinding Anti-Leak Audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("domain", ["math", "sql"])
def test_blinding_anti_leak_raw_cards(domain: str) -> None:
    ds = _load_raw_dataset(domain)
    leaks: dict[str, list[str]] = {}
    for cand in ds["candidates"]:
        found = _find_leaks(cand["blinded_card"])
        if found:
            leaks[cand["id"]] = found
    assert not leaks, f"Forbidden leak terms found in {domain} blinded_card: {leaks}"


def test_blind_card_helper_scrubs_or_rejects_leaks() -> None:
    from sidr import datasets

    assert hasattr(datasets, "blind_card"), "sidr.datasets.blind_card is required"
    for domain in ("math", "sql"):
        ds = _load_raw_dataset(domain)
        for cand in ds["candidates"]:
            text = datasets.blind_card(cand)
            assert isinstance(text, str) and text.strip()
            assert not _find_leaks(text), f"blind_card leaked terms for {domain}/{cand['id']}: {_find_leaks(text)}"

    poisoned = {
        "id": "X-99",
        "name": "DeepSeek-R1-Distill-Qwen-1.5B (2025)",
        "year": 2025,
        "params_b": 1.5,
        "blinded_card": "Uses DeepSeek and Qwen weights released by Alibaba in 2025.",
        "unblinded_card": "DeepSeek Qwen 2025 Alibaba",
    }
    try:
        scrubbed = datasets.blind_card(poisoned)
    except (ValueError, AssertionError):
        # Raising on a leaked card is a valid anti-leak contract.
        return
    assert isinstance(scrubbed, str)
    assert not _find_leaks(scrubbed), f"blind_card failed to scrub poisoned terms: {_find_leaks(scrubbed)}"


# ---------------------------------------------------------------------------
# 3. Pareto Frontier & Consensus Formula (V = mean - 0.5 * stdev)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("domain", ["math", "sql"])
def test_pareto_frontier_real_datasets(domain: str) -> None:
    from sidr import datasets

    ds = _load_raw_dataset(domain)
    primary = ds["primary_metric"]
    expected = _reference_pareto_ids(ds["candidates"], primary)
    assert len(expected) >= 1

    fn = (
        getattr(datasets, "compute_pareto_frontier", None)
        or getattr(datasets, "pareto_frontier", None)
        or getattr(datasets, "get_pareto_frontier", None)
    )
    assert fn is not None, "sidr.datasets must expose a Pareto frontier helper"

    sig = inspect.signature(fn)
    if len(sig.parameters) >= 2:
        result = fn(ds["candidates"], primary)
    else:
        result = fn(ds)

    if isinstance(result, dict):
        actual = set(result.keys())
    else:
        actual = {
            item["id"] if isinstance(item, dict) else (item.id if hasattr(item, "id") else str(item))
            for item in result
        }
    assert actual == expected, f"{domain} Pareto mismatch: got {actual}, expected {expected}"


def test_pareto_frontier_synthetic() -> None:
    from sidr import datasets

    fn = (
        getattr(datasets, "compute_pareto_frontier", None)
        or getattr(datasets, "pareto_frontier", None)
        or getattr(datasets, "get_pareto_frontier", None)
    )
    assert fn is not None

    synth = [
        {"id": "A", "entry_type": "real_model_milestone", "params_b": 1.5, "score": 80.0},
        {"id": "B", "entry_type": "real_model_milestone", "params_b": 3.0, "score": 78.0},  # dominated by A
        {"id": "C", "entry_type": "real_model_milestone", "params_b": 3.0, "score": 85.0},  # Pareto
        {"id": "D", "entry_type": "real_model_milestone", "params_b": 7.0, "score": 84.0},  # dominated by C
        {"id": "E", "entry_type": "real_model_milestone", "params_b": 7.0, "score": 90.0},  # Pareto
        {"id": "F", "entry_type": "control_dead_end", "params_b": 1.0, "score": None},  # excluded
    ]
    sig = inspect.signature(fn)
    if len(sig.parameters) >= 2:
        result = fn(synth, "score")
    else:
        result = fn({"candidates": synth, "primary_metric": "score"})
    actual = {
        item["id"] if isinstance(item, dict) else (item.id if hasattr(item, "id") else str(item))
        for item in result
    }
    assert actual == {"A", "C", "E"}


def test_consensus_formula_penalizes_disagreement() -> None:
    from sidr import council
    from sidr.models import CouncilVote

    uniform_scores = [7.0, 7.0, 7.0, 7.0, 7.0]
    divergent_scores = [10.0, 10.0, 7.0, 4.0, 4.0]  # same mean (7.0), nonzero stdev

    u_mean, u_stdev, u_v = council.compute_consensus(uniform_scores)
    d_mean, d_stdev, d_v = council.compute_consensus(divergent_scores)

    assert math.isclose(u_mean, 7.0, abs_tol=1e-4)
    assert math.isclose(u_stdev, 0.0, abs_tol=1e-4)
    assert math.isclose(u_v, 7.0, abs_tol=1e-4)

    expected_pstdev = statistics.pstdev(divergent_scores)
    expected_v = 7.0 - 0.5 * expected_pstdev
    assert math.isclose(d_mean, 7.0, abs_tol=1e-4)
    assert math.isclose(d_stdev, expected_pstdev, abs_tol=1e-4)
    assert math.isclose(d_v, expected_v, abs_tol=1e-4)
    assert d_v < u_v, "Disagreement must lower consensus_v"

    # Verify kill verdict: majority kill (>=3/5), hard veto, consensus floor
    roles = list(council.COUNCIL_ROLES)
    votes_majority = [
        CouncilVote(role=roles[i], score=5.0, confidence=0.8, kill_flag=(i < 3), rationale=f"v{i}")
        for i in range(5)
    ]
    kv, killed, reason = council.evaluate_kill_verdict(votes_majority, consensus_v=5.0)
    assert kv == 3
    assert killed is True
    assert "majority" in reason.lower()

    votes_veto = [
        CouncilVote(
            role=roles[i],
            score=2.5 if roles[i] == "Methodologist Rev2" else 8.0,
            confidence=0.9,
            kill_flag=(roles[i] == "Methodologist Rev2"),
            rationale=f"v{i}",
        )
        for i in range(5)
    ]
    kv2, killed2, reason2 = council.evaluate_kill_verdict(votes_veto, consensus_v=6.0)
    assert kv2 == 1
    assert killed2 is True
    assert "veto" in reason2.lower()

    votes_pass = [
        CouncilVote(role=roles[i], score=7.5, confidence=0.85, kill_flag=False, rationale=f"v{i}")
        for i in range(5)
    ]
    kv3, killed3, reason3 = council.evaluate_kill_verdict(votes_pass, consensus_v=7.5)
    assert kv3 == 0
    assert killed3 is False
    assert reason3 == ""

    # Below consensus floor triggers kill even without kill_flag votes
    kv4, killed4, reason4 = council.evaluate_kill_verdict(votes_pass, consensus_v=4.0, min_consensus=4.6)
    assert kv4 == 0
    assert killed4 is True
    assert "below" in reason4.lower()


# ---------------------------------------------------------------------------
# 4. Dead-End Similarity Dedup
# ---------------------------------------------------------------------------


def test_dead_end_similarity_dedup() -> None:
    from sidr import datasets

    ledger = [
        {
            "id": "DE-001",
            "title": "Syntax-only SQL RL reward",
            "mechanism": "Train a 3B model with syntax-only SQL parser reward and zero execution result verification.",
        },
        {
            "id": "DE-002",
            "title": "Cross-tokenizer raw weight averaging",
            "mechanism": "Linearly average raw weights of two independently initialized models with distinct tokenizers.",
        },
    ]
    near_dup = "Train a 3B model using syntax-only SQL parser reward without execution result verification."
    distinct = "Distill long-horizon self-correcting reasoning traces into a 1.5B math model using verifiable RL teacher."

    dup_flag, dup_sim, dup_de = datasets.find_similar_dead_end(near_dup, ledger)
    dist_flag, dist_sim, dist_de = datasets.find_similar_dead_end(distinct, ledger)

    assert dup_flag is True, f"Near-duplicate hypothesis was not caught (sim={dup_sim})"
    assert dup_de is not None and dup_de["id"] == "DE-001"
    assert dist_flag is False, f"Distinct hypothesis falsely flagged as duplicate (sim={dist_sim})"
    assert dist_de is None
    assert dup_sim > dist_sim
    assert datasets.jaccard_similarity(near_dup, ledger[0]["mechanism"]) > 0.5
    assert datasets.jaccard_similarity(distinct, ledger[0]["mechanism"]) < 0.25


# ---------------------------------------------------------------------------
# 5. Offline End-to-End Backtest
# ---------------------------------------------------------------------------


def test_offline_backtest_end_to_end() -> None:
    from sidr import backtest

    before = _snapshot_runs()
    try:
        raw_run = backtest.run_backtest(
            domains=["math", "sql"],
            mode="both",
            provider="offline",
        )
        run = _to_dict(raw_run)

        assert run["run_type"] == "backtest"
        assert isinstance(run["run_id"], str) and run["run_id"]
        assert "offline" in str(run["provider"]).lower()
        assert set(run["domains"]) == {"math", "sql"}

        # Ensure saved JSON exists and parses cleanly
        saved_files = [p for p in _snapshot_runs() if p not in before]
        assert saved_files, "run_backtest should persist a JSON file in runs/"
        loaded = json.loads(saved_files[0].read_text(encoding="utf-8"))
        assert loaded["run_id"] == run["run_id"]

        for domain in ("math", "sql"):
            res = run["results"][domain]
            assert "baselines" in res
            assert EXPECTED_BASELINES.issubset(set(res["baselines"].keys()))

            for bname in EXPECTED_BASELINES:
                b = res["baselines"][bname]
                for metric in BOUNDED_METRICS:
                    val = float(b[metric])
                    assert 0.0 <= val <= 1.0, f"{domain}/{bname}/{metric} out of [0,1]: {val}"
                regret = float(b["pareto_regret"])
                assert math.isfinite(regret) and regret >= 0.0

            gap = res["hindsight_leak_gap"]
            sb = res["baselines"]["sidr_rsi_blinded"]
            su = res["baselines"]["sidr_rsi_unblinded"]
            fb = res["baselines"]["flat_single_llm_blinded"]
            fu = res["baselines"]["flat_single_llm_unblinded"]

            assert math.isclose(gap["sidr_auc_gap"], su["pairwise_auc"] - sb["pairwise_auc"], abs_tol=1e-5)
            assert math.isclose(gap["sidr_recall_gap"], su["recall_at_k"] - sb["recall_at_k"], abs_tol=1e-5)
            assert math.isclose(gap["flat_auc_gap"], fu["pairwise_auc"] - fb["pairwise_auc"], abs_tol=1e-5)
            assert math.isclose(gap["flat_recall_gap"], fu["recall_at_k"] - fb["recall_at_k"], abs_tol=1e-5)

            # Control dead-ends must keep null benchmark scores (no fabricated numbers)
            primary = res["primary_metric"]
            secondary = res["secondary_metric"]
            for c in res["candidates"]:
                if c.get("entry_type") == "control_dead_end":
                    assert c.get(primary) is None
                    assert c.get(secondary) is None
    finally:
        _cleanup_new_runs(before)


# ---------------------------------------------------------------------------
# 6. Offline End-to-End Recursive Explore
# ---------------------------------------------------------------------------


def test_offline_recursive_explore_end_to_end() -> None:
    from sidr import tree_engine

    before = _snapshot_runs()
    try:
        raw_run = tree_engine.run_explore(
            goal="Best Text-to-SQL model with <=3B params on BIRD/Spider",
            max_depth=2,
            branch_factor=3,
            seed_top=2,
            provider="offline",
        )
        run = _to_dict(raw_run)

        assert run["run_type"] == "explore"
        assert isinstance(run["run_id"], str) and run["run_id"]
        assert "offline" in str(run["provider"]).lower()
        assert run["max_depth"] == 2
        assert isinstance(run["trees"], list) and len(run["trees"]) >= 2
        assert isinstance(run["nodes"], list) and len(run["nodes"]) >= 4
        assert isinstance(run["dead_ends"], list) and len(run["dead_ends"]) >= 1
        assert isinstance(run["top_survivors"], list)

        node_ids = {n["node_id"] for n in run["nodes"]}
        tree_ids = {t["tree_id"] for t in run["trees"]}
        assert len(node_ids) == len(run["nodes"]), "Duplicate node_id in ExploreRun"
        assert len(tree_ids) == len(run["trees"]), "Duplicate tree_id in ExploreRun"

        for node in run["nodes"]:
            assert node["tree_id"] in tree_ids, f"Node {node['node_id']} points to missing tree {node['tree_id']}"
            parent = node.get("parent_node_id")
            if parent is not None:
                assert parent in node_ids, f"Node {node['node_id']} points to missing parent {parent}"

        for tree in run["trees"]:
            parent_node = tree.get("parent_node_id")
            if parent_node is not None:
                assert parent_node in node_ids, f"Tree {tree['tree_id']} points to missing parent node {parent_node}"
            root_node = tree.get("root_node_id")
            if root_node is not None:
                assert root_node in node_ids, f"Tree {tree['tree_id']} points to missing root node {root_node}"

        saved_files = [p for p in _snapshot_runs() if p not in before]
        assert saved_files, "run_explore should persist a JSON file in runs/"
        loaded = json.loads(saved_files[0].read_text(encoding="utf-8"))
        assert loaded["run_id"] == run["run_id"]
    finally:
        _cleanup_new_runs(before)


# ---------------------------------------------------------------------------
# 7. Server HTTP Smoke Test & Path Traversal Rejection
# ---------------------------------------------------------------------------


def test_server_http_smoke_and_path_traversal() -> None:
    import time

    from sidr import server

    port = _find_free_port()
    httpd = server.create_server("127.0.0.1", port)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        # Wait briefly for server socket to accept connections
        deadline = time.time() + 3.0
        ready = False
        while time.time() < deadline:
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                conn.request("GET", "/api/health")
                resp = conn.getresponse()
                body = resp.read().decode("utf-8")
                conn.close()
                if resp.status == 200:
                    health = json.loads(body)
                    assert health.get("ok") is True
                    assert isinstance(health.get("providers"), list)
                    ready = True
                    break
            except OSError:
                time.sleep(0.1)
        assert ready, "sidr.server failed to respond to GET /api/health"

        # GET /
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", "/")
        resp = conn.getresponse()
        html = resp.read().decode("utf-8", errors="replace")
        conn.close()
        assert resp.status == 200
        assert "sidr-rsi" in html.lower()

        # GET /api/datasets
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", "/api/datasets")
        resp = conn.getresponse()
        datasets_payload = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 200
        assert "math" in datasets_payload and "sql" in datasets_payload

        # GET /api/runs
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", "/api/runs")
        resp = conn.getresponse()
        runs_payload = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 200
        assert isinstance(runs_payload, list) or isinstance(runs_payload.get("runs"), list)

        # Path traversal attacks MUST be strictly rejected with 400/403/404 and never leak README.md
        traversal_paths = [
            "/api/runs/../../README.md",
            "/api/runs/%2e%2e/%2e%2e/README.md",
            "/api/runs/..%2f..%2fREADME.md",
            "/api/runs/..%5c..%5cREADME.md",
            "/api/runs/%252e%252e%252fREADME.md",
            "/api/runs/.env.json",
            "/api/runs/README.md",
        ]
        for bad_path in traversal_paths:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.putrequest("GET", bad_path)
            conn.endheaders()
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            conn.close()
            assert resp.status in (400, 403, 404), (
                f"Path traversal {bad_path!r} returned unexpected HTTP {resp.status}"
            )
            assert "Recursive Hypothesis-Tree" not in body, (
                f"Path traversal {bad_path!r} leaked README.md content!"
            )
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# 8. Secret Hygiene Check
# ---------------------------------------------------------------------------


def test_no_hardcoded_api_keys() -> None:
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
            for match in pat.finditer(content):
                findings.append(f"{path.relative_to(ROOT)}: matches secret pattern {pat.pattern!r}")
    assert not findings, f"Potential hardcoded API keys found:\n" + "\n".join(findings)
