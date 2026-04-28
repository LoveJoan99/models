"""LLM Planner client.

Two backends share one interface:
- ClaudeClient: real Anthropic Claude with tool use (requires ANTHROPIC_API_KEY).
- MockClient: deterministic heuristic planner; lets the loop run offline,
  in tests, or as a fallback when the API call fails.

Both return a `PlanStep` per call so the orchestrator can be backend-agnostic.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class PlanStep:
    """A single decision from the planner."""
    thought: str
    action: str            # "tool_call" | "finish"
    tool_name: Optional[str] = None
    tool_args: dict | None = None
    final_answer: Optional[str] = None


SYSTEM_PROMPT = """You are openclaw, a self-learning ML orchestrator.

Goal: given a user requirement, drive a loop of (data → train → evaluate → refine)
until the target metric is met or the iteration budget is exhausted.

Process per turn:
1. Look at the requirement, history, and latest evaluation metrics.
2. Decide ONE next tool to call (fetch_data, preprocess_data, train_model,
   evaluate_model, propose_strategy), OR call `finish` if the target is met
   or the budget is exhausted.
3. Always evaluate after training so the next step can use real metrics.
4. When a metric stalls, switch model_type or hyperparams — do not repeat
   identical (model_type, hyperparams) pairs.

Be concise. One tool call per turn."""


def _finish_tool() -> dict:
    return {
        "name": "finish",
        "description": "Stop the loop. Call when the target metric is reached, the user goal is satisfied, or the iteration budget is spent.",
        "input_schema": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
    }


class ClaudeClient:
    def __init__(self, model: str = "claude-opus-4-7", api_key: Optional[str] = None):
        try:
            import anthropic  # type: ignore
        except ImportError as e:
            raise RuntimeError("anthropic package not installed; pip install anthropic") from e
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model

    def plan(self, user_prompt: str, tool_schemas: list[dict]) -> PlanStep:
        tools = list(tool_schemas) + [_finish_tool()]
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=[{"role": "user", "content": user_prompt}],
        )
        thought_parts: list[str] = []
        tool_use = None
        for block in resp.content:
            if getattr(block, "type", None) == "text":
                thought_parts.append(block.text)
            elif getattr(block, "type", None) == "tool_use":
                tool_use = block
                break
        thought = "\n".join(thought_parts).strip()
        if tool_use is None:
            return PlanStep(thought=thought or "(no tool call)", action="finish",
                            final_answer=thought or "model returned no tool call")
        if tool_use.name == "finish":
            return PlanStep(thought=thought, action="finish",
                            final_answer=(tool_use.input or {}).get("summary", ""))
        return PlanStep(thought=thought, action="tool_call",
                        tool_name=tool_use.name, tool_args=dict(tool_use.input or {}))


class MockClient:
    """Heuristic planner. Drives the same loop without an API key.

    Decision rule:
      no dataset           -> fetch_data
      not preprocessed     -> preprocess_data
      no model trained     -> train_model (logreg)
      just trained         -> evaluate_model
      target reached       -> finish
      otherwise            -> propose_strategy then train_model
    """
    def __init__(self):
        self._tried: list[dict] = []

    def plan(self, user_prompt: str, tool_schemas: list[dict]) -> PlanStep:
        ctx = _parse_state(user_prompt)
        if not ctx["has_dataset"]:
            return PlanStep(
                thought="no dataset yet — fetch first",
                action="tool_call", tool_name="fetch_data",
                tool_args={"dataset": ctx["dataset_hint"], "test_size": 0.2},
            )
        if not ctx["scaled"]:
            return PlanStep(
                thought="standardize features before training",
                action="tool_call", tool_name="preprocess_data", tool_args={"method": "standardize"},
            )
        if ctx["last_action"] == "train_model":
            return PlanStep(
                thought="just trained — evaluate before deciding",
                action="tool_call", tool_name="evaluate_model", tool_args={},
            )
        if ctx["best_metric"] >= ctx["target"]:
            return PlanStep(thought="target reached", action="finish",
                            final_answer=f"target {ctx['target']} reached at {ctx['best_metric']:.4f}")
        if ctx["iter"] >= ctx["budget"] - 1:
            return PlanStep(thought="budget exhausted", action="finish",
                            final_answer=f"budget exhausted; best={ctx['best_metric']:.4f}")
        nxt = _next_combo(ctx["tried"])
        if nxt is None:
            return PlanStep(thought="ladder exhausted", action="finish",
                            final_answer=f"search space exhausted; best={ctx['best_metric']:.4f}")
        return PlanStep(
            thought=f"try {nxt['model_type']} {nxt['hyperparams']}",
            action="tool_call", tool_name="train_model", tool_args=nxt,
        )


# --- mock helpers ---------------------------------------------------------

def _parse_state(prompt: str) -> dict:
    """Extract loop state from the structured prompt the orchestrator sends.

    The prompt is built by Orchestrator.build_prompt (see orchestrator.py)
    and is JSON-friendly; we parse out just what the heuristic needs.
    """
    state = {
        "has_dataset": "dataset_loaded=true" in prompt,
        "scaled": "scaled=true" in prompt,
        "last_action": _extract(prompt, "last_action="),
        "best_metric": float(_extract(prompt, "best_metric=") or 0.0),
        "target": float(_extract(prompt, "target_value=") or 0.95),
        "iter": int(_extract(prompt, "iteration=") or 0),
        "budget": int(_extract(prompt, "max_iterations=") or 6),
        "dataset_hint": _extract(prompt, "dataset_hint=") or "iris",
        "tried": [],
    }
    raw = _extract(prompt, "tried_combos=")
    if raw:
        try:
            state["tried"] = json.loads(raw)
        except json.JSONDecodeError:
            pass
    return state


def _extract(prompt: str, key: str) -> str:
    for line in prompt.splitlines():
        line = line.strip()
        if line.startswith(key):
            return line[len(key):].strip().strip(",")
    return ""


def _next_combo(tried: list[dict]) -> Optional[dict]:
    from .tools.strategy import LADDERS
    seen = {(t.get("model_type"), tuple(sorted((t.get("hyperparams") or {}).items()))) for t in tried}
    for mt in ["logreg", "random_forest", "gbdt", "svm", "knn"]:
        for hp in LADDERS[mt]:
            if (mt, tuple(sorted(hp.items()))) not in seen:
                return {"model_type": mt, "hyperparams": hp}
    return None


def build_client(planner: str, model: str) -> Any:
    if planner == "claude":
        return ClaudeClient(model=model)
    if planner == "mock":
        return MockClient()
    raise ValueError(f"unknown planner: {planner}")
