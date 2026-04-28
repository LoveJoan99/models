from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class ToolResult:
    ok: bool
    data: Any = None
    error: Optional[str] = None
    metrics: dict = field(default_factory=dict)
    notes: str = ""

    def to_summary(self) -> str:
        if not self.ok:
            return f"ERROR: {self.error}"
        parts = []
        if self.metrics:
            parts.append("metrics=" + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.metrics.items()))
        if self.notes:
            parts.append(self.notes)
        if not parts and self.data is not None:
            parts.append(f"data={type(self.data).__name__}")
        return " | ".join(parts) or "ok"


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., ToolResult]

    def run(self, ctx: "ToolContext", **kwargs) -> ToolResult:
        try:
            return self.fn(ctx, **kwargs)
        except Exception as e:  # surface errors to the planner instead of crashing the loop
            return ToolResult(ok=False, error=f"{type(e).__name__}: {e}")

    def to_anthropic_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


class ToolContext:
    """Shared mutable state passed into every tool call.

    Tools read/write the dataset, fitted model, and last evaluation here so
    the planner can chain steps without shipping numpy arrays through the LLM.
    """

    def __init__(self, workspace: str, seed: int = 42):
        self.workspace = workspace
        self.seed = seed
        self.dataset: Optional[dict] = None  # {X_train, y_train, X_test, y_test, feature_names, label_names}
        self.model = None
        self.last_eval: dict = {}
        self.history: list[dict] = []


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def anthropic_schemas(self) -> list[dict]:
        return [t.to_anthropic_schema() for t in self.all()]


default_registry = ToolRegistry()


def tool(name: str, description: str, input_schema: dict, registry: ToolRegistry = default_registry):
    def deco(fn: Callable[..., ToolResult]) -> Tool:
        t = Tool(name=name, description=description, input_schema=input_schema, fn=fn)
        registry.register(t)
        return t
    return deco
