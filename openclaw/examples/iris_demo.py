"""End-to-end demo. Runs offline with --planner mock; pass --planner claude to use the LLM."""
import argparse
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from openclaw import RunConfig, Orchestrator


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--planner", default="mock", choices=["claude", "mock"])
    p.add_argument("--dataset", default="iris", choices=["iris", "wine", "breast_cancer", "digits"])
    p.add_argument("--target", type=float, default=0.95)
    p.add_argument("--max-iterations", type=int, default=8)
    args = p.parse_args()

    cfg = RunConfig(
        requirement=f"Build a classifier on the {args.dataset} dataset with {args.target:.2f} accuracy.",
        target_metric="accuracy",
        target_value=args.target,
        max_iterations=args.max_iterations,
        planner=args.planner,
        extra={"dataset_hint": args.dataset},
    )
    result = Orchestrator(cfg).run()

    print("\n========== RESULT ==========")
    print(f"summary:      {result.summary}")
    print(f"iterations:   {result.iterations}")
    print(f"best metrics: {result.best_metrics}")


if __name__ == "__main__":
    main()
