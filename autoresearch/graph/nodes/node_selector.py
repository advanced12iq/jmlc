"""node_selector node — picks the next frontier node to expand."""

from __future__ import annotations

from collections.abc import Callable

from autoresearch.graph.context import RunContext
from autoresearch.graph.state import AutoresearchState
from autoresearch.search.factory import make_node_selector
from schemas.shared import BudgetUsage, Candidate


def _solution_to_candidate(sol, *, parent_candidate: Candidate | None = None) -> Candidate:
    """Wrap a Solution's assembled code into a Candidate for operator consumption."""
    parent_hash = parent_candidate.code_hash if parent_candidate is not None else None
    iteration = (parent_candidate.iteration if parent_candidate is not None else 0) + 1
    return Candidate(
        code=sol.assembled_code(),
        parent_hash=parent_hash,
        iteration=iteration,
    )


def make_node_selector_node(ctx: RunContext) -> Callable[[AutoresearchState], dict]:
    selector = make_node_selector(ctx.config.search, llm=ctx.llm)

    def _node(state: AutoresearchState) -> dict:
        tree = state["tree"]
        task_spec = state["task_spec"]
        assert task_spec is not None, "node_selector called before task_spec is set"

        budget_used = state.get("budget_used") or BudgetUsage()
        direction = task_spec.target_direction

        # Build available_operators list for LLM selector context.
        ops = ctx.config.operators
        available_ops = ["improve"]
        if ops.enable_debug:
            available_ops.append("debug")
        if ops.enable_ensemble:
            available_ops.append("ensemble")
        if ops.enable_calibrate:
            available_ops.append("calibrate")
        if ops.enable_hpo and ctx.config.feature_flags.get("use_hpo", True):
            available_ops.append("hpo")

        node_id, operator_hint = selector.select(
            tree,
            budget_used,
            direction=direction,
            task_spec=task_spec,
            available_operators=available_ops,
        )
        sol = tree.nodes[node_id]

        best_candidate = state.get("best")
        candidate = _solution_to_candidate(sol, parent_candidate=best_candidate)

        update: dict = {
            "frontier_node_id": node_id,
            "selected_parent_candidate": candidate,
            "selected_parent_solution": sol,
            "selected_parent_score": sol.score,
            "selector_operator_hint": operator_hint,
        }
        return update

    return _node
