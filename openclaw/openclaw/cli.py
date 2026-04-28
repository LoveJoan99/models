"""Command line entry: python -m openclaw.cli ..."""
import argparse
import sys

from .config import RunConfig
from .orchestrator import Orchestrator


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="openclaw", description="Self-learning ML orchestrator")
    p.add_argument("requirement", help="natural-language goal, e.g. 'classify iris with >0.95 accuracy'")
    p.add_argument("--dataset", default="iris", help="dataset hint passed to fetch_data")
    p.add_argument("--target-metric", default="accuracy")
    p.add_argument("--target-value", type=float, default=0.95)
    p.add_argument("--max-iterations", type=int, default=8)
    p.add_argument("--planner", default="claude", choices=["claude", "mock"])
    p.add_argument("--planner-model", default="claude-opus-4-7")
    p.add_argument("--workspace", default="./.openclaw_runs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    cfg = RunConfig(
        requirement=args.requirement,
        target_metric=args.target_metric,
        target_value=args.target_value,
        max_iterations=args.max_iterations,
        planner=args.planner,
        planner_model=args.planner_model,
        workspace=args.workspace,
        seed=args.seed,
        verbose=not args.quiet,
        extra={"dataset_hint": args.dataset},
    )
    result = Orchestrator(cfg).run()
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
