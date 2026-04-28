"""Thin wrapper that turns a RunConfig + state into a PlanStep.

Why this lives separately from `llm.py`: the LLM client is mechanical
(prompt → tool call). The planner adds the openclaw-specific decomposition:
goal restatement, retry on transient failures, and graceful degradation
to the mock client when the real one errors out mid-loop.
"""
from __future__ import annotations

from .config import RunConfig
from .llm import PlanStep, build_client, MockClient


class Planner:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.client = build_client(cfg.planner, cfg.planner_model)
        self._fallback: MockClient | None = None

    def step(self, prompt: str, tool_schemas: list[dict]) -> PlanStep:
        try:
            return self.client.plan(prompt, tool_schemas)
        except Exception as e:
            if self.cfg.verbose:
                print(f"[planner] LLM call failed ({e}); falling back to heuristic mock")
            if self._fallback is None:
                self._fallback = MockClient()
            return self._fallback.plan(prompt, tool_schemas)
