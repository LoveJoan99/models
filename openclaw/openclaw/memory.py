import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional


@dataclass
class Experiment:
    iteration: int
    plan: str
    action: str
    args: dict
    metrics: dict = field(default_factory=dict)
    notes: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


class ExperimentMemory:
    """In-process + on-disk log of every action the agent has taken.

    The orchestrator reads it to (a) feed the planner past evidence and
    (b) decide whether the loop has converged.
    """

    def __init__(self, workspace: str):
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.path = self.workspace / "experiments.jsonl"
        self.entries: list[Experiment] = []

    def add(self, exp: Experiment) -> None:
        self.entries.append(exp)
        with self.path.open("a") as f:
            f.write(json.dumps(exp.to_dict()) + "\n")

    def best(self, metric: str) -> Optional[Experiment]:
        scored = [e for e in self.entries if metric in e.metrics]
        if not scored:
            return None
        return max(scored, key=lambda e: e.metrics[metric])

    def summary(self, metric: str, last_n: int = 6) -> str:
        if not self.entries:
            return "(no prior experiments)"
        rows = []
        for e in self.entries[-last_n:]:
            score = e.metrics.get(metric)
            score_s = f"{score:.4f}" if isinstance(score, (int, float)) else "n/a"
            rows.append(
                f"  iter={e.iteration} action={e.action} args={_short(e.args)} {metric}={score_s}"
            )
        return "\n".join(rows)


def _short(d: dict, limit: int = 120) -> str:
    s = json.dumps(d, default=str, ensure_ascii=False)
    return s if len(s) <= limit else s[: limit - 3] + "..."
