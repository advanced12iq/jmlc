"""operator_selector node — chooses which operator to run on the selected node.

Replaces controller_node + make_route from Phase 2. Sets state["next_action"]
which is read by the conditional edge in build.py.

Action values: "improve" | "debug" | "ensemble" | "reselect" | "done"
"""

from __future__ import annotations

from collections.abc import Callable

from autoresearch.graph.context import RunContext
from autoresearch.graph.state import AutoresearchState
from schemas.shared import Budget, BudgetUsage


def _budget_exhausted(budget: Budget, used: BudgetUsage, n_full_evals: int) -> bool:
    if used.iterations >= budget.max_iterations:
        return True
    if used.wall_seconds >= budget.max_wall_seconds:
        return True
    if budget.max_full_evals is not None and n_full_evals >= budget.max_full_evals:
        return True
    return False


def make_operator_selector_node(ctx: RunContext) -> Callable[[AutoresearchState], dict]:
    ops = ctx.config.operators

    def _node(state: AutoresearchState) -> dict:
        budget = state["budget"]
        used = state.get("budget_used") or BudgetUsage()
        n_full = state.get("n_full_evals") or 0
        streak = state.get("debug_streak") or 0
        it = state.get("iteration_count") or 0
        traces = state.get("traces") or []
        n_succ = sum(1 for t in traces if t.success)
        frontier_node_id = state.get("frontier_node_id")
        tree = state.get("tree")

        update: dict = {}

        # ── budget exhausted ─────────────────────────────────────────────
        if _budget_exhausted(budget, used, n_full):
            update["next_action"] = "done"
            return update

        # ── early stopping (optional) ────────────────────────────────────
        early_stop = ctx.config.search.early_stop_no_improve_iters
        if early_stop is not None and it > early_stop:
            recent = traces[-early_stop:]
            if recent and not any(t.success for t in recent):
                update["next_action"] = "done"
                return update

        last_eval = state.get("last_evaluation")

        # ── debug trigger ────────────────────────────────────────────────
        if ops.enable_debug and last_eval is not None and not last_eval.ok:
            if streak < ops.max_debug_streak:
                update["next_action"] = "debug"
                return update
            # streak cap: rollback + proceed to improve
            best = state.get("best")
            update["debug_streak"] = 0
            update["last_working_candidate"] = best
            # fall through to normal selection below

        # ── calibrate trigger (runs once after each successful ensemble) ────
        if ops.enable_calibrate and state.get("calibrate_pending"):
            update["next_action"] = "calibrate"
            return update

        # ── LLM selector hint ────────────────────────────────────────────
        # Honour the hint from the LLM-based node selector when present.
        # Budget/debug/done veto above already handled; remaining cases are safe.
        hint = state.get("selector_operator_hint")
        if hint:
            _hint_enabled = {
                "improve": True,
                "debug": ops.enable_debug,
                "ensemble": ops.enable_ensemble,
                "calibrate": ops.enable_calibrate,
                "hpo": ops.enable_hpo and ctx.config.feature_flags.get("use_hpo", True),
            }
            if _hint_enabled.get(hint, False):
                update["next_action"] = hint
                update["selector_operator_hint"] = None  # consume the hint
                return update

        # ── HPO trigger ──────────────────────────────────────────────────
        if (
            ops.enable_hpo
            and ctx.config.feature_flags.get("use_hpo", True)
            and it > 0
            and it % ops.hpo_period == 0
            and n_succ >= 1
        ):
            update["next_action"] = "hpo"
            return update

        # ── ensemble trigger ─────────────────────────────────────────────
        if (
            ops.enable_ensemble
            and it > 0
            and it % ops.ensemble_period == 0
            and n_succ >= ops.min_for_ensemble
        ):
            update["next_action"] = "ensemble"
            return update

        # ── round-robin / reselect ───────────────────────────────────────
        # If all enabled operators have already been applied to this node → reselect.
        if tree is not None and frontier_node_id is not None:
            applied = tree.applied_operators(frontier_node_id)
            needed = ["improve"]
            if ops.enable_debug:
                needed.append("debug")
            if ops.enable_ensemble:
                needed.append("ensemble")
            if ops.enable_calibrate:
                needed.append("calibrate")
            if ops.enable_hpo and ctx.config.feature_flags.get("use_hpo", True):
                needed.append("hpo")
            if all(op in applied for op in needed):
                update["next_action"] = "reselect"
                return update

        update["next_action"] = "improve"
        return update

    return _node
