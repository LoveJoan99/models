"""Smoke test: run the full loop end-to-end with the mock planner."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from openclaw import RunConfig, Orchestrator


def test_iris_mock_loop_reaches_target():
    cfg = RunConfig(
        requirement="classify iris",
        target_metric="accuracy",
        target_value=0.90,
        max_iterations=8,
        planner="mock",
        verbose=False,
        workspace="./.openclaw_test_runs",
        extra={"dataset_hint": "iris"},
    )
    result = Orchestrator(cfg).run()
    assert result.ok, "expected at least one evaluation"
    assert result.best_metrics.get("accuracy", 0) >= 0.90, result.best_metrics


def test_breast_cancer_mock_loop():
    cfg = RunConfig(
        requirement="classify breast cancer",
        target_metric="accuracy",
        target_value=0.95,
        max_iterations=10,
        planner="mock",
        verbose=False,
        workspace="./.openclaw_test_runs",
        extra={"dataset_hint": "breast_cancer"},
    )
    result = Orchestrator(cfg).run()
    assert result.ok
    assert result.best_metrics.get("accuracy", 0) >= 0.90


if __name__ == "__main__":
    test_iris_mock_loop_reaches_target()
    test_breast_cancer_mock_loop()
    print("smoke ok")
