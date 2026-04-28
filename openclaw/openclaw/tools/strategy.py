"""Strategy refinement: turn eval signals into concrete next actions.

This module exists so the planner has a deterministic fallback when the LLM
is unavailable, and so heuristics (which work well on small tabular problems)
can be reused without re-prompting.
"""
from typing import Any

from .base import ToolResult, ToolContext, tool


# Hyperparameter ladders — visited left-to-right per model_type.
LADDERS: dict[str, list[dict[str, Any]]] = {
    "logreg": [
        {"C": 1.0},
        {"C": 0.1},
        {"C": 10.0},
        {"C": 1.0, "class_weight": "balanced"},
    ],
    "random_forest": [
        {"n_estimators": 100},
        {"n_estimators": 300, "max_depth": 8},
        {"n_estimators": 500, "max_depth": None, "min_samples_split": 4},
        {"n_estimators": 800, "max_features": "sqrt", "class_weight": "balanced"},
    ],
    "gbdt": [
        {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3},
        {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 4},
    ],
    "svm": [
        {"C": 1.0, "kernel": "rbf"},
        {"C": 10.0, "kernel": "rbf", "gamma": "scale"},
        {"C": 1.0, "kernel": "linear"},
    ],
    "knn": [
        {"n_neighbors": 5},
        {"n_neighbors": 3, "weights": "distance"},
        {"n_neighbors": 7, "weights": "distance"},
    ],
}


@tool(
    name="propose_strategy",
    description=(
        "Heuristic strategy generator. Given current evaluation metrics and "
        "a record of tried (model_type, hyperparams) combos, suggest the next "
        "model_type + hyperparams. Used as a fallback when the LLM planner is "
        "not available or wants a deterministic suggestion."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "tried": {"type": "array", "items": {"type": "object"}},
            "current_metric": {"type": "number"},
            "target_metric": {"type": "number"},
        },
    },
)
def propose_strategy(
    ctx: ToolContext,
    tried: list[dict] | None = None,
    current_metric: float | None = None,
    target_metric: float | None = None,
) -> ToolResult:
    tried = tried or []
    tried_keys = {(t.get("model_type"), _key(t.get("hyperparams") or {})) for t in tried}

    order = ["logreg", "random_forest", "gbdt", "svm", "knn"]
    for model_type in order:
        for hp in LADDERS[model_type]:
            if (model_type, _key(hp)) not in tried_keys:
                return ToolResult(
                    ok=True,
                    data={"model_type": model_type, "hyperparams": hp},
                    notes=f"propose {model_type} {hp}",
                )
    return ToolResult(ok=False, error="ladder exhausted; consider widening the search space")


def _key(d: dict) -> tuple:
    return tuple(sorted((k, str(v)) for k, v in d.items()))
