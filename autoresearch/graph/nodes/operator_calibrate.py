"""operator_calibrate node — applies post-hoc calibration / target transforms."""

from __future__ import annotations

from collections.abc import Callable

from autoresearch.graph.context import RunContext
from autoresearch.graph.state import AutoresearchState
from autoresearch.operators.calibrate import calibrate
from schemas.shared import Candidate


def operator_calibrate_node(ctx: RunContext) -> Callable[[AutoresearchState], dict]:
    def _node(state: AutoresearchState) -> dict:
        task_spec = state["task_spec"]
        assert task_spec is not None

        parent = state.get("best")
        if parent is None:
            return {"last_operator": "calibrate", "calibrate_pending": False}

        parent_score = state.get("best_score") or 0.0

        knowledge_context = ""
        knowledge_hits = 0
        if ctx.knowledge_store is not None and ctx.config.feature_flags.get("use_knowledge"):
            items = ctx.knowledge_store.retrieve(module=None, top_k=ctx.config.memory.top_k_per_prompt)
            knowledge_context = ctx.knowledge_store.format_for_prompt(items)
            knowledge_hits = len(items)

        tagged_llm = ctx.llm.with_config(
            {
                "run_name": "operator_calibrate",
                "tags": ["operator=calibrate", f"knowledge_hits={knowledge_hits}"],
            }
        )

        result = calibrate(
            parent=parent,
            parent_score=parent_score,
            task_spec=task_spec,
            llm=tagged_llm,
            knowledge_context=knowledge_context,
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
            "last_operator": "calibrate",
            "last_operator_result": result,
            "last_knowledge_hits": knowledge_hits,
            "calibrate_pending": False,
        }

    return _node
