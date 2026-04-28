"""Self-learning loop.

The orchestrator wires:
  user requirement
    -> planner picks a tool (decomposed step)
    -> tool runs, mutates ToolContext, returns metrics
    -> memory logs the experiment
    -> loop until target metric or budget hit, then return best result

Why the prompt is structured key=value and not free-form: the mock planner
parses it deterministically, and Claude handles it equally well — same prompt,
two backends.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .config import RunConfig
from .memory import Experiment, ExperimentMemory
from .planner import Planner
from .tools import default_registry
from .tools.base import ToolContext


@dataclass
class RunResult:
    ok: bool
    iterations: int
    best_metrics: dict
    summary: str
    history: list[dict]


class Orchestrator:
    def __init__(self, cfg: RunConfig, registry=default_registry):
        self.cfg = cfg
        self.registry = registry
        self.memory = ExperimentMemory(cfg.workspace)
        self.planner = Planner(cfg)
        self.ctx = ToolContext(workspace=cfg.workspace, seed=cfg.seed)
        self._tried: list[dict] = []  # for the mock planner's ladder & dedup

    def run(self) -> RunResult:
        self._log(f"requirement: {self.cfg.requirement}")
        self._log(f"target: {self.cfg.target_metric} >= {self.cfg.target_value}")

        last_action = ""
        for it in range(self.cfg.max_iterations):
            prompt = self._build_prompt(it, last_action)
            step = self.planner.step(prompt, self.registry.anthropic_schemas())
            self._log(f"\n--- iter {it} ---")
            if step.thought:
                self._log(f"plan: {step.thought}")

            if step.action == "finish":
                self._log(f"finish: {step.final_answer}")
                return self._finalize(it, step.final_answer or "finished")

            if step.action != "tool_call" or not step.tool_name:
                self._log(f"unrecognized step: {step}; finishing")
                return self._finalize(it, "planner returned no actionable step")

            tool = self.registry.get(step.tool_name)
            args = step.tool_args or {}
            self._log(f"tool: {tool.name} args={_short(args)}")
            result = tool.run(self.ctx, **args)
            self._log(f"=> {result.to_summary()}")

            if step.tool_name == "train_model":
                self._tried.append({
                    "model_type": args.get("model_type"),
                    "hyperparams": args.get("hyperparams") or {},
                })

            self.memory.add(Experiment(
                iteration=it,
                plan=step.thought,
                action=step.tool_name,
                args=args,
                metrics=dict(result.metrics),
                notes=result.notes if result.ok else (result.error or ""),
            ))
            last_action = step.tool_name

            if self._target_reached():
                return self._finalize(it, "target metric reached")

        return self._finalize(self.cfg.max_iterations - 1, "iteration budget exhausted")

    # ------------------------------------------------------------------

    def _build_prompt(self, iteration: int, last_action: str) -> str:
        ds = self.ctx.dataset or {}
        last_eval = self.ctx.last_eval or {}
        best = self.memory.best(self.cfg.target_metric)
        best_val = best.metrics.get(self.cfg.target_metric, 0.0) if best else 0.0
        lines = [
            "# openclaw self-learning state",
            f"requirement: {self.cfg.requirement}",
            f"target_metric={self.cfg.target_metric}",
            f"target_value={self.cfg.target_value}",
            f"iteration={iteration}",
            f"max_iterations={self.cfg.max_iterations}",
            f"dataset_hint={self.cfg.extra.get('dataset_hint', 'iris')}",
            f"dataset_loaded={'true' if ds else 'false'}",
            f"dataset_name={ds.get('name', '')}",
            f"scaled={'true' if ds.get('scaled') else 'false'}",
            f"last_action={last_action}",
            f"best_metric={best_val}",
            f"last_eval_metrics={json.dumps(last_eval.get('metrics', {}))}",
            f"weakest_class={json.dumps(last_eval.get('weakest_class', {}))}",
            f"tried_combos={json.dumps(self._tried)}",
            "",
            "history (last 6):",
            self.memory.summary(self.cfg.target_metric, last_n=6),
            "",
            "Pick exactly ONE tool to call next. After train_model you MUST call evaluate_model. "
            "If best_metric >= target_value, call `finish`.",
        ]
        return "\n".join(lines)

    def _target_reached(self) -> bool:
        last = self.ctx.last_eval.get("metrics", {})
        v = last.get(self.cfg.target_metric)
        return isinstance(v, (int, float)) and v >= self.cfg.target_value

    def _finalize(self, iteration: int, summary: str) -> RunResult:
        best = self.memory.best(self.cfg.target_metric)
        best_metrics = best.metrics if best else {}
        self._log(
            f"\n=== done after {iteration + 1} iterations === "
            f"best {self.cfg.target_metric}={best_metrics.get(self.cfg.target_metric, 'n/a')}"
        )
        return RunResult(
            ok=bool(best_metrics),
            iterations=iteration + 1,
            best_metrics=best_metrics,
            summary=summary,
            history=[e.to_dict() for e in self.memory.entries],
        )

    def _log(self, msg: str) -> None:
        if self.cfg.verbose:
            print(msg)


def _short(d: dict, limit: int = 120) -> str:
    s = json.dumps(d, default=str, ensure_ascii=False)
    return s if len(s) <= limit else s[: limit - 3] + "..."
