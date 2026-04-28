from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RunConfig:
    requirement: str
    target_metric: str = "accuracy"
    target_value: float = 0.95
    max_iterations: int = 6
    planner: str = "claude"
    planner_model: str = "claude-opus-4-7"
    workspace: str = "./.openclaw_runs"
    seed: int = 42
    verbose: bool = True
    extra: dict = field(default_factory=dict)

    @property
    def use_mock(self) -> bool:
        return self.planner == "mock"
