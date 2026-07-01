"""evaluator node — score the current candidate; promote to best if improved."""

from __future__ import annotations

from collections.abc import Callable

from autoresearch.graph.context import RunContext
from autoresearch.graph.state import AutoresearchState


def evaluator_node(ctx: RunContext) -> Callable[[AutoresearchState], dict]:
    use_dual = ctx.config.feature_flags.get("use_dual_mode", False)
    dual = None
    if use_dual:
        from autoresearch.evaluator.dual_mode import DualModeEvaluator
        dc = ctx.config.evaluator_dual
        dual = DualModeEvaluator(
            ctx.evaluator,
            fast_threshold_percentile=dc.fast_threshold_percentile,
            K_pending=dc.K_pending,
        )

    def _node(state: AutoresearchState) -> dict:
        candidate = state["current_candidate"]
        assert candidate is not None
        task_spec = state["task_spec"]
        assert task_spec is not None

        update: dict = {}

        # ── dual-mode eval ───────────────────────────────────────────────
        if dual is not None:
            fast_result = dual.screen(candidate.code)
            update["last_fast_score"] = fast_result.score if fast_result.ok else None
            update["n_fast_evals"] = (state.get("n_fast_evals") or 0) + 1

            frontier = state.get("tree")
            if frontier is not None:
                frontier_scores = [
                    sol.score
                    for sol in frontier.nodes.values()
                    if sol.score is not None and frontier.eval_status.get(sol.solution_id) == "full"
                ]
            else:
                frontier_scores = []

            if not fast_result.ok or not dual.should_promote(
                fast_result, frontier_scores, task_spec.target_direction
            ):
                # discarded — use fast result as current_eval, tree will mark discarded
                update["current_eval"] = fast_result
                update["last_eval_mode"] = "fast"
                return update

            eval_result = dual.confirm(candidate.code)
            update["n_full_evals"] = (state.get("n_full_evals") or 0) + 1
            update["last_eval_mode"] = "full"
        else:
            eval_result = ctx.evaluator.evaluate(
                candidate.code, mode=ctx.config.evaluator_mode
            )
            if ctx.config.evaluator_mode == "full":
                update["n_full_evals"] = (state.get("n_full_evals") or 0) + 1
            else:
                update["n_fast_evals"] = (state.get("n_fast_evals") or 0) + 1
            update["last_eval_mode"] = ctx.config.evaluator_mode

        update["current_eval"] = eval_result

        if not eval_result.ok:
            return update

        # Promote to global best if improved.
        old_best_score = state.get("best_score")
        if task_spec.target_direction == "maximize":
            improved = old_best_score is None or eval_result.score > old_best_score
        else:
            improved = old_best_score is None or eval_result.score < old_best_score

        if improved:
            update["best"] = candidate
            update["best_score"] = eval_result.score
            update["best_score_ci"] = (eval_result.ci_lo, eval_result.ci_hi)
            update["best_eval"] = eval_result
            current_sol = state.get("current_solution")
            if current_sol is not None:
                update["best_solution"] = current_sol

        return update

    return _node
