# openclaw

Self-learning ML orchestrator. You write a natural-language requirement; an LLM
planner decomposes it, calls data / model / eval tools, and keeps iterating
on the strategy until the evaluation metric clears your target.

```
requirement
   │
   ▼
┌──────────┐    pick next tool     ┌──────────────┐
│ Planner  │ ─────────────────────▶│   Tools      │
│ (Claude) │                       │ data / model │
└──────────┘ ◀────metrics──────── │  / eval /    │
   ▲                               │  strategy    │
   │                               └──────┬───────┘
   │                                      │
   └────── ExperimentMemory ◀──────────────┘
```

## Loop

1. **Plan** — Claude reads the requirement + history + last metrics, returns one tool call.
2. **Act** — orchestrator runs the tool, mutates a shared `ToolContext`.
3. **Reflect** — `evaluate_model` writes accuracy / macro-F1 / weakest class to memory.
4. **Refine** — planner uses those metrics to switch model_type or hyperparams.
5. **Stop** — when the target metric is hit or the iteration budget is spent.

## Install

```bash
pip install -r openclaw/requirements.txt
```

## Run

Offline (heuristic planner, no API key):

```bash
python -m openclaw.cli "classify iris with >=0.95 accuracy" \
  --planner mock --dataset iris --target-value 0.95
```

With Claude (set `ANTHROPIC_API_KEY` first):

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python -m openclaw.cli "classify breast cancer with >=0.97 accuracy" \
  --planner claude --dataset breast_cancer --target-value 0.97
```

Or via the demo script:

```bash
python examples/iris_demo.py --planner mock --dataset wine --target 0.95
```

## Adding tools

Drop a file in `openclaw/tools/` and decorate the function with `@tool(...)`. Importing
the module registers it on `default_registry`, which the orchestrator already exposes
to the planner. Tools must return a `ToolResult`; metrics returned end up in memory.

```python
from openclaw.tools.base import ToolResult, ToolContext, tool

@tool(
    name="fetch_from_warehouse",
    description="Pull labelled data from the prod warehouse",
    input_schema={
        "type": "object",
        "properties": {"table": {"type": "string"}},
        "required": ["table"],
    },
)
def fetch_from_warehouse(ctx: ToolContext, table: str) -> ToolResult:
    ...
```

## Layout

```
openclaw/
  openclaw/
    config.py          # RunConfig dataclass
    memory.py          # ExperimentMemory (jsonl-backed)
    llm.py             # ClaudeClient + MockClient (same interface)
    planner.py         # client wrapper + LLM-failure fallback
    orchestrator.py    # the self-learning loop
    cli.py             # python -m openclaw.cli ...
    tools/
      base.py          # Tool, ToolContext, ToolRegistry, @tool decorator
      data.py          # fetch_data, preprocess_data
      model.py         # train_model (sklearn classifiers)
      eval.py          # evaluate_model
      strategy.py      # propose_strategy + ladders for the heuristic
  examples/iris_demo.py
  tests/test_smoke.py
```

## Extending

- **Replace sklearn models** with PyTorch/TF: implement a new training tool that fits
  on `ctx.dataset` and stores the trained model in `ctx.model`. Anything with a `.predict`
  method works with the existing eval tool.
- **Add real data sources**: register a new `fetch_*` tool that populates `ctx.dataset`
  with the same dict shape (`X_train`, `y_train`, `X_test`, `y_test`, ...).
- **Add custom metrics**: extend `evaluate_model` (or write a sibling tool) that writes
  more keys into `ToolResult.metrics`. Set `target_metric` in `RunConfig` to that key.
