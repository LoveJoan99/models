"""Data tools: pull and preprocess.

Backed by sklearn's bundled datasets so the demo runs offline. Add new
loaders here for real data sources (DB, S3, HuggingFace, etc.).
"""
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .base import ToolResult, ToolContext, tool


_LOADERS = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
    "digits": load_digits,
}


@tool(
    name="fetch_data",
    description=(
        "Load a labeled tabular dataset and split into train/test. "
        "Currently supports: iris, wine, breast_cancer, digits."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "dataset": {"type": "string", "enum": list(_LOADERS.keys())},
            "test_size": {"type": "number", "default": 0.2},
        },
        "required": ["dataset"],
    },
)
def fetch_data(ctx: ToolContext, dataset: str, test_size: float = 0.2) -> ToolResult:
    if dataset not in _LOADERS:
        return ToolResult(ok=False, error=f"unknown dataset: {dataset}")
    bundle = _LOADERS[dataset]()
    X, y = bundle.data, bundle.target
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=ctx.seed, stratify=y
    )
    ctx.dataset = {
        "name": dataset,
        "X_train": X_tr, "y_train": y_tr,
        "X_test": X_te, "y_test": y_te,
        "feature_names": list(getattr(bundle, "feature_names", [])),
        "label_names": list(getattr(bundle, "target_names", [])),
        "scaled": False,
    }
    return ToolResult(
        ok=True,
        notes=f"loaded {dataset}: train={X_tr.shape}, test={X_te.shape}, classes={len(set(y))}",
        metrics={"n_train": int(X_tr.shape[0]), "n_test": int(X_te.shape[0]), "n_features": int(X_tr.shape[1])},
    )


@tool(
    name="preprocess_data",
    description="Apply preprocessing to the loaded dataset. Currently supports z-score standardization.",
    input_schema={
        "type": "object",
        "properties": {
            "method": {"type": "string", "enum": ["standardize"], "default": "standardize"},
        },
    },
)
def preprocess_data(ctx: ToolContext, method: str = "standardize") -> ToolResult:
    if ctx.dataset is None:
        return ToolResult(ok=False, error="no dataset loaded; call fetch_data first")
    if ctx.dataset.get("scaled"):
        return ToolResult(ok=True, notes="already standardized; skipped")
    if method == "standardize":
        scaler = StandardScaler()
        ctx.dataset["X_train"] = scaler.fit_transform(ctx.dataset["X_train"])
        ctx.dataset["X_test"] = scaler.transform(ctx.dataset["X_test"])
        ctx.dataset["scaled"] = True
        return ToolResult(ok=True, notes="standardized features (zero mean, unit variance)")
    return ToolResult(ok=False, error=f"unsupported method: {method}")
