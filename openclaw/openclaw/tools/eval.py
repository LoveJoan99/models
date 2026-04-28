"""Evaluation tools — the core driver of the self-learning loop."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)

from .base import ToolResult, ToolContext, tool


@tool(
    name="evaluate_model",
    description=(
        "Evaluate the currently trained model on the test split. "
        "Returns accuracy, macro-F1, precision, recall, confusion matrix, "
        "and a per-class breakdown. The orchestrator uses these to decide "
        "whether to keep iterating."
    ),
    input_schema={"type": "object", "properties": {}},
)
def evaluate_model(ctx: ToolContext) -> ToolResult:
    if ctx.model is None or ctx.dataset is None:
        return ToolResult(ok=False, error="no trained model or dataset; train first")

    X_te, y_te = ctx.dataset["X_test"], ctx.dataset["y_test"]
    y_pred = ctx.model.predict(X_te)

    metrics = {
        "accuracy": float(accuracy_score(y_te, y_pred)),
        "macro_f1": float(f1_score(y_te, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_te, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_te, y_pred, average="macro", zero_division=0)),
    }
    cm = confusion_matrix(y_te, y_pred).tolist()
    report = classification_report(y_te, y_pred, zero_division=0, output_dict=True)

    weakest = _weakest_class(report, ctx.dataset.get("label_names") or [])
    notes = (
        f"acc={metrics['accuracy']:.4f} macroF1={metrics['macro_f1']:.4f} "
        f"weakest_class={weakest}"
    )
    ctx.last_eval = {"metrics": metrics, "confusion_matrix": cm, "report": report, "weakest_class": weakest}
    return ToolResult(ok=True, metrics=metrics, notes=notes, data={"confusion_matrix": cm, "weakest_class": weakest})


def _weakest_class(report: dict, label_names: list[str]) -> dict:
    worst_label, worst_f1 = None, 1.1
    for k, v in report.items():
        if not isinstance(v, dict) or "f1-score" not in v or k in ("accuracy", "macro avg", "weighted avg"):
            continue
        if v["f1-score"] < worst_f1:
            worst_f1, worst_label = v["f1-score"], k
    name = str(worst_label) if worst_label is not None else None
    try:
        idx = int(worst_label)
        if 0 <= idx < len(label_names):
            name = str(label_names[idx])
    except (TypeError, ValueError):
        pass
    support = report.get(worst_label, {}).get("support")
    return {
        "label": name,
        "f1": float(worst_f1) if worst_label is not None else None,
        "support": int(support) if support is not None else None,
    }
