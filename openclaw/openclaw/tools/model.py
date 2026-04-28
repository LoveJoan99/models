"""Model training tools."""
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from .base import ToolResult, ToolContext, tool


def _build(model_type: str, hyperparams: dict, seed: int):
    hp = dict(hyperparams or {})
    if model_type == "logreg":
        return LogisticRegression(max_iter=hp.pop("max_iter", 1000), random_state=seed, **hp)
    if model_type == "random_forest":
        return RandomForestClassifier(random_state=seed, **hp)
    if model_type == "gbdt":
        return GradientBoostingClassifier(random_state=seed, **hp)
    if model_type == "svm":
        return SVC(probability=True, random_state=seed, **hp)
    if model_type == "knn":
        return KNeighborsClassifier(**hp)
    raise ValueError(f"unsupported model_type: {model_type}")


@tool(
    name="train_model",
    description=(
        "Train a classifier on the currently loaded dataset. "
        "model_type is one of: logreg, random_forest, gbdt, svm, knn. "
        "hyperparams is a dict of model-specific kwargs (e.g. n_estimators, C, max_depth)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "model_type": {
                "type": "string",
                "enum": ["logreg", "random_forest", "gbdt", "svm", "knn"],
            },
            "hyperparams": {"type": "object"},
        },
        "required": ["model_type"],
    },
)
def train_model(ctx: ToolContext, model_type: str, hyperparams: dict | None = None) -> ToolResult:
    if ctx.dataset is None:
        return ToolResult(ok=False, error="no dataset loaded; call fetch_data first")
    model = _build(model_type, hyperparams or {}, ctx.seed)
    model.fit(ctx.dataset["X_train"], ctx.dataset["y_train"])
    train_acc = float(model.score(ctx.dataset["X_train"], ctx.dataset["y_train"]))
    ctx.model = model
    return ToolResult(
        ok=True,
        notes=f"trained {model_type} with {hyperparams or {}}",
        metrics={"train_accuracy": train_acc},
    )
