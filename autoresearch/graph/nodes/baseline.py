"""Baseline entry node.

When the run starts without a pre-supplied `baseline_code`, this node drives the
ReAct baseline-generator agent to produce one before the improve loop begins.
This lets a single `RemoteGraph` invocation do baseline + improve in one call
(the langgraph-dev server has no separate baseline endpoint).

When `baseline_code` is already populated (e.g. the CLI generated it, or the
user supplied `--baseline`), this node is a pass-through.

All candidate execution inside the ReAct agent routes through the same evaluator
switch (`AUTORESEARCH_SANDBOX_URL`) as the improve loop, so baseline generation
also runs in the sandbox when one is configured.
"""

from __future__ import annotations

from autoresearch.graph.context import RunContext


def baseline_node(ctx: RunContext):
    def _baseline(state: dict) -> dict:
        existing = state.get("baseline_code")
        if existing:
            return {}

        from baseline_agent import generate_baseline

        dataset_path = state.get("dataset_path") or ""
        task_description = state.get("task_description") or ""
        if not dataset_path:
            raise ValueError(
                "baseline_node: empty baseline_code and no dataset_path in state; "
                "cannot generate a baseline."
            )

        code = generate_baseline(
            config=ctx.config,
            dataset_path=dataset_path,
            task_description=task_description,
            output_dir=ctx.run_dir,
        )
        return {"baseline_code": code}

    return _baseline
