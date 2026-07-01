"""operator_hpo node — LLM-driven hyperparameter optimisation."""

from __future__ import annotations

from collections.abc import Callable

from autoresearch.graph.context import RunContext
from autoresearch.graph.state import AutoresearchState
from autoresearch.operators.hpo import hpo_result
from schemas.shared import BudgetUsage, Candidate


def operator_hpo_node(ctx: RunContext) -> Callable[[AutoresearchState], dict]:
    def _node(state: AutoresearchState) -> dict:
        task_spec = state["task_spec"]
        assert task_spec is not None

        parent = state.get("selected_parent_candidate") or state.get("best")
        if parent is None:
            return {"last_operator": "hpo"}

        parent_score = state.get("selected_parent_score") or state.get("best_score") or 0.0

        budget = state["budget"]
        budget_used: BudgetUsage = state.get("budget_used") or BudgetUsage()
        time_remaining_s = max(0.0, budget.max_wall_seconds - budget_used.wall_seconds)

        tagged_llm = ctx.llm.with_config(
            {
                "run_name": "operator_hpo",
                "tags": ["operator=hpo"],
            }
        )

        result = hpo_result(
            parent=parent,
            parent_score=parent_score,
            task_spec=task_spec,
            llm=tagged_llm,
            time_remaining_s=time_remaining_s,
            eval_timeout_seconds=ctx.config.eval_timeout_seconds,
            dataset_path=state.get("dataset_path", "") or "",
        )

        iteration = (parent.iteration if parent else 0) + 1
        new_candidate = Candidate(
            code=result.new_code,
            parent_hash=parent.code_hash,
            iteration=iteration,
        )
        ctx.artifact_writer.write_candidate(new_candidate)
        ctx.artifact_writer.write_rationale(new_candidate.code_hash, result.rationale)

        return {
            "current_candidate": new_candidate,
            "parent_score_at_improve": parent_score,
            "last_operator": "hpo",
            "last_operator_result": result,
            "selected_parent_candidate": None,
        }

    return _node
