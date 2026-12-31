"""CLI entrypoint for sidr-rsi backtests, 2021->2026 chain backtests, exploration, and dashboard server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sidr.backtest import run_backtest
from sidr.chain_backtest import run_chain_backtest
from sidr.council import DEFAULT_PRUNE_THRESHOLD
from sidr.tree_engine import run_explore


def _print_backtest_summary(run_dict: dict) -> None:
    print(f"\n=== sidr-rsi Backtest: {run_dict['run_id']} ===")
    print(f"Provider: {run_dict['provider']} | Model: {run_dict['model_used']}")
    for domain, res in run_dict["results"].items():
        print(f"\n[{domain.upper()}] {res['title']}")
        header = f"{'Method':<28} {'AUC':>6} {'R@K':>6} {'P@K':>6} {'FPrune':>7} {'DEPass':>7} {'Regret':>7}"
        print(header)
        print("-" * len(header))
        order = [
            "random",
            "flat_single_llm_blinded",
            "flat_single_llm_unblinded",
            "sidr_rsi_blinded",
            "sidr_rsi_unblinded",
        ]
        for key in order:
            b = res["baselines"].get(key)
            if not b:
                continue
            print(
                f"{key:<28} {b['pairwise_auc']:>6.3f} {b['recall_at_k']:>6.3f} {b['precision_at_k']:>6.3f} "
                f"{b['false_prune_rate']:>7.3f} {b['dead_end_pass_rate']:>7.3f} {b['pareto_regret']:>7.2f}"
            )
        gap = res["hindsight_leak_gap"]
        if gap["sidr_auc_gap"] is not None:
            print(
                f"Hindsight Leak Gap (Unblinded - Blinded): "
                f"Sidr AUC={gap['sidr_auc_gap']:+.4f}, Sidr R@K={gap['sidr_recall_gap']:+.4f} | "
                f"Flat AUC={gap['flat_auc_gap']:+.4f}, Flat R@K={gap['flat_recall_gap']:+.4f}"
            )
    print(f"\nUsage: {run_dict['usage']}")


def _print_explore_summary(run_dict: dict) -> None:
    print(f"\n=== sidr-rsi Explore Forest: {run_dict['run_id']} ===")
    print(f"Goal: {run_dict['goal']}")
    print(f"Provider: {run_dict['provider']} | Model: {run_dict['model_used']}")
    print(
        f"Trees spawned: {len(run_dict['trees'])} | Nodes: {len(run_dict['nodes'])} | "
        f"Dead ends (incl. seeded): {len(run_dict['dead_ends'])}"
    )
    print("\nTop Survivors:")
    for s in run_dict["top_survivors"]:
        spawn = f" -> spawned {s['spawned_tree_id']}" if s.get("spawned_tree_id") else ""
        print(
            f"  [{s['node_id']} @ {s['tree_id']} d={s['depth_level']}] V={s['consensus_v']:.2f} "
            f"({s['params_b']:.1f}B) {s['title']}{spawn}"
        )
    print(f"\nUsage: {run_dict['usage']}")


def _print_chain_summary(run_dict: dict) -> None:
    print(f"\n=== sidr-rsi 2021->2026 Chain Backtest: {run_dict['run_id']} ===")
    print(f"Provider: {run_dict['provider']} | Model: {run_dict['model_used']}")
    for domain, res in run_dict["results"].items():
        print(f"\n[{domain.upper()}] {res['title']} ({res['span']})")
        header = f"{'Condition':<18} {'Disc%':>6} {'NodeR':>6} {'Order':>6} {'DEAvd':>6} {'Prune':>6} {'Nodes':>6} {'DEHit':>6}"
        print(header)
        print("-" * len(header))
        for cond in ("chain_blinded", "chain_unblinded"):
            m = res["conditions"][cond]["metrics"]
            print(
                f"{cond:<18} {m['milestone_discovery_rate']:>6.3f} {m['milestone_node_recall']:>6.3f} "
                f"{m['dependency_order_accuracy']:>6.3f} {m['dead_end_avoidance_rate']:>6.3f} "
                f"{m['prune_rate']:>6.3f} {m['nodes_generated']:>6d} {m['dead_ends_hit']:>6d}"
            )
        mg = res["memorization_gap"]
        print(
            f"Memorization Gap (Unblinded - Blinded): "
            f"Disc={mg['discovery_rate_gap']:+.4f}, NodeR={mg['node_recall_gap']:+.4f}, "
            f"Order={mg['order_accuracy_gap']:+.4f}, DEAvd={mg['dead_end_avoidance_gap']:+.4f}"
        )
    print(f"\nUsage: {run_dict['usage']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="sidr-rsi: Recursive Hypothesis-Tree Research Engine")
    parser.add_argument("--domain", default="all", choices=["math", "sql", "all"], help="Domain(s)")
    parser.add_argument("--mode", default="both", choices=["blinded", "unblinded", "both"], help="Blinding mode")
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "groq", "openrouter", "gemini", "nvidia", "openai", "anthropic", "ollama", "offline"],
        help="LLM provider (auto probes configured keys in order; offline uses deterministic heuristic)",
    )
    parser.add_argument("--env-file", default=None, help="Optional path to .env file with API keys")
    parser.add_argument("--chain-backtest", action="store_true", help="Run 2021->2026 reverse-engineered chain backtest")
    parser.add_argument("--chain-depth", type=int, default=3, help="Recursion depth for --chain-backtest")
    parser.add_argument("--explore", default=None, help="Run recursive exploration for the given goal string")
    parser.add_argument("--max-depth", type=int, default=2, help="Max recursion depth for --explore")
    parser.add_argument("--branch-factor", type=int, default=3, help="Mutations per tree node")
    parser.add_argument("--seed-top", type=int, default=2, help="Top survivors that spawn child trees")
    parser.add_argument("--prune-threshold", type=float, default=DEFAULT_PRUNE_THRESHOLD, help="Council consensus prune floor")
    parser.add_argument("--seed-dead-ends", dest="seed_dead_ends", action="store_true", default=True, help="Pre-seed known dead ends in --explore")
    parser.add_argument("--no-seed-dead-ends", dest="seed_dead_ends", action="store_false", help="Disable pre-seeding known dead ends")
    parser.add_argument(
        "--selector",
        default="hybrid",
        choices=["consensus", "fuzzy", "game", "genetic", "hybrid"],
        help="Survivor selection algorithm",
    )
    parser.add_argument(
        "--rubric-weights",
        default=None,
        help="Custom rubric weights, e.g. 'validity=0.35,verifiability=0.25,efficiency=0.25,novelty=0.15'",
    )
    parser.add_argument(
        "--seed-hypotheses",
        default=None,
        help="User-injected root/seed hypotheses (JSON list or semicolon-separated string) for --explore",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for selection and Monte Carlo baseline")
    parser.add_argument("--separate-votes", action="store_true", help="Issue 5 separate HTTP calls per council evaluation")
    parser.add_argument("--runs-dir", default=None, help="Override output directory for run JSON files")
    parser.add_argument("--serve", action="store_true", help="Start local web dashboard server")
    parser.add_argument("--port", type=int, default=8765, help="Port for --serve")
    args = parser.parse_args(argv)

    if args.serve:
        from sidr.server import serve

        serve(port=args.port)
        return 0

    runs_dir = Path(args.runs_dir) if args.runs_dir else None
    out_dir = runs_dir or (Path(__file__).resolve().parent / "runs")

    if args.chain_backtest:
        run_dict = run_chain_backtest(
            domains=args.domain,
            chain_depth=args.chain_depth,
            branch_factor=args.branch_factor,
            seed_top=args.seed_top,
            prune_threshold=args.prune_threshold,
            provider=args.provider,
            env_file=args.env_file,
            runs_dir=runs_dir,
            selector=args.selector,
            seed=args.seed,
            rubric_weights=args.rubric_weights,
        )
        _print_chain_summary(run_dict)
        print(f"Saved: {out_dir / f'chain_backtest_{run_dict['run_id']}.json'}")
        return 0

    if args.explore:
        run = run_explore(
            goal=args.explore,
            max_depth=args.max_depth,
            branch_factor=args.branch_factor,
            seed_top=args.seed_top,
            provider=args.provider,
            env_file=args.env_file,
            runs_dir=runs_dir,
            min_consensus=args.prune_threshold,
            separate_votes=args.separate_votes,
            seed_dead_ends=args.seed_dead_ends,
            selector=args.selector,
            seed=args.seed,
            rubric_weights=args.rubric_weights,
            seed_hypotheses=args.seed_hypotheses,
        )
        _print_explore_summary(run.to_dict())
        print(f"Saved: {out_dir / f'explore_{run.run_id}.json'}")
        return 0

    run = run_backtest(
        domains=args.domain,
        mode=args.mode,
        provider=args.provider,
        env_file=args.env_file,
        runs_dir=runs_dir,
        seed=args.seed,
        separate_votes=args.separate_votes,
    )
    _print_backtest_summary(run.to_dict())
    print(f"Saved: {out_dir / f'backtest_{run.run_id}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
