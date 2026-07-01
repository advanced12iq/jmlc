"""operator_debug node — wraps the pure `debug` function."""

from __future__ import annotations

from collections.abc import Callable

from autoresearch.graph.context import RunContext
from autoresearch.graph.state import AutoresearchState
from autoresearch.operators.debug import debug
from schemas.shared import Candidate


def operator_debug_node(ctx: RunContext) -> Callable[[AutoresearchState], dict]:
    def _node(state: AutoresearchState) -> dict:
        # Phase 3: prefer the tree-selected parent over global best.
        parent = state.get("selected_parent_candidate") or state.get("best")
        assert parent is not None, "debug node called before baseline is set"

        last_eval = state.get("last_evaluation")
        stderr = last_eval.stderr if last_eval else ""

        task_spec = state["task_spec"]
        assert task_spec is not None

        tagged_llm = ctx.llm.with_config(
            {"run_name": "operator_debug", "tags": ["operator=debug"]}
        )

        result = debug(
            parent=parent,
            stderr=stderr,
            task_spec=task_spec,
            llm=tagged_llm,
            dataset_path=state.get("dataset_path", "") or "",
        )

        ctx.artifact_writer.write_candidate(
            Candidate(
                code=result.new_code,
                parent_hash=parent.code_hash,
                iteration=parent.iteration + 1,
            )
        )

        new_candidate = Candidate(
            code=result.new_code,
            parent_hash=parent.code_hash,
            iteration=parent.iteration + 1,
        )
        ctx.artifact_writer.write_rationale(new_candidate.code_hash, result.rationale)

        streak = state.get("debug_streak") or 0

        return {
            "current_candidate": new_candidate,
            "parent_score_at_improve": (
                state.get("selected_parent_score")
                if state.get("selected_parent_score") is not None
                else state.get("best_score")
            ),
            "last_operator": "debug",
            "last_operator_result": result,
            "debug_streak": streak + 1,
        }

    return _node
