"""controller node — heuristic routing between improve / debug / ensemble / done.

The node itself handles the rollback when debug_streak >= max_debug_streak.
The `route` function is a pure routing function used as a conditional edge.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from autoresearch.config import AutoresearchConfig
from autoresearch.graph.context import RunContext
from autoresearch.graph.state import AutoresearchState
from schemas.shared import Budget, BudgetUsage


def _budget_exhausted(budget: Budget, used: BudgetUsage) -> bool:
    return used.iterations >= budget.max_iterations or used.wall_seconds >= budget.max_wall_seconds


def make_route(config: AutoresearchConfig) -> Callable[[AutoresearchState], str]:
    """Return a route function closed over config (used as LangGraph conditional edge)."""

    ops = config.operators

    def route(state: AutoresearchState) -> Literal["improve", "debug", "ensemble", "done"]:
        budget = state["budget"]
        used = state.get("budget_used") or BudgetUsage()

        if _budget_exhausted(budget, used):
            return "done"

        last_eval = state.get("last_evaluation")
        streak = state.get("debug_streak") or 0
        it = state.get("iteration_count") or 0
        traces = state.get("traces") or []
        n_succ = sum(1 for t in traces if t.success)

        # Debug branch: last eval failed and we haven't hit the streak cap.
        if ops.enable_debug and last_eval is not None and not last_eval.ok:
            if streak < ops.max_debug_streak:
                return "debug"
            # Streak cap reached — controller_node will rollback, then improve.
            return "improve"

        # Ensemble branch: periodic trigger with enough successful solutions.
        if (
            ops.enable_ensemble
            and it > 0
            and it % ops.ensemble_period == 0
            and n_succ >= ops.min_for_ensemble
        ):
            return "ensemble"

        return "improve"

    return route


def controller_node(ctx: RunContext) -> Callable[[AutoresearchState], dict]:
    ops = ctx.config.operators

    def _node(state: AutoresearchState) -> dict:
        streak = state.get("debug_streak") or 0

        # Rollback: if debug exhausted its streak, restore best as working candidate.
        if ops.enable_debug and streak >= ops.max_debug_streak:
            best = state.get("best")
            return {
                "debug_streak": 0,
                "last_working_candidate": best,
            }

        return {}

    return _node
