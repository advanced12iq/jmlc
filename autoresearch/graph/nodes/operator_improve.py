"""operator_improve node — wraps the pure `improve` / `improve_module` functions."""

from __future__ import annotations

from collections.abc import Callable

from autoresearch.graph.context import RunContext
from autoresearch.graph.state import AutoresearchState
from autoresearch.operators.improve import (
    collect_ancestor_attempts,
    collect_sibling_attempts,
    improve_module_result,
    improve_result,
)
from schemas.shared import Candidate


def operator_improve_node(ctx: RunContext) -> Callable[[AutoresearchState], dict]:
    def _node(state: AutoresearchState) -> dict:
        # Phase 3: prefer the tree-selected parent over the global best.
        parent = state.get("selected_parent_candidate") or state["best"]
        assert parent is not None, "improve node called before baseline is set"
        _sp = state.get("selected_parent_score")
        parent_score = _sp if _sp is not None else state.get("best_score")
        assert parent_score is not None

        task_spec = state["task_spec"]
        assert task_spec is not None

        selected_module = state.get("selected_module_name")
        best_solution = state.get("selected_parent_solution") or state.get("best_solution")
        recent_traces = list(state.get("traces") or [])

        use_modular = (
            ctx.config.operators.enable_modular
            and best_solution is not None
            and best_solution.is_modular
            and selected_module is not None
        )

        # Phase 4: retrieve knowledge context when store is available.
        knowledge_context = ""
        knowledge_hits = 0
        if ctx.knowledge_store is not None and ctx.config.feature_flags.get("use_knowledge"):
            items = ctx.knowledge_store.retrieve(
                module=selected_module,
                top_k=ctx.config.memory.top_k_per_prompt,
            )
            knowledge_context = ctx.knowledge_store.format_for_prompt(items)
            knowledge_hits = len(items)
            for item in items:
                ctx.knowledge_store._items[item.item_id] = item.model_copy(
                    update={"times_referenced": item.times_referenced + 1}
                )

        # Phase 5: collect prior attempts on this parent when use_sibling_history is on.
        sibling_atts: list[dict] | None = None
        ancestor_atts: list[dict] | None = None
        if ctx.config.feature_flags.get("use_sibling_history"):
            tree = state.get("tree")
            parent_sol_id = best_solution.solution_id if best_solution is not None else None
            sibling_atts = collect_sibling_attempts(tree, parent_sol_id)
            ancestor_atts = collect_ancestor_attempts(tree, parent_sol_id)

        # `improve` benefits from higher sampling diversity (0.7) — empirically
        # the default 0.3 collapsed the operator into identity-baseline returns.
        # Other operators (debug, calibrate) stay on the global default.
        improve_llm = ctx.llm.bind(temperature=0.7)

        dataset_path = state.get("dataset_path", "") or ""

        if use_modular:
            tagged_llm = improve_llm.with_config(
                {
                    "run_name": "operator_improve_module",
                    "tags": [
                        "operator=improve",
                        f"module={selected_module}",
                        f"knowledge_hits={knowledge_hits}",
                    ],
                }
            )
            result, new_solution = improve_module_result(
                parent=parent,
                parent_solution=best_solution,
                selected_module=selected_module,
                parent_score=parent_score,
                task_spec=task_spec,
                recent_traces=recent_traces,
                llm=tagged_llm,
                knowledge_context=knowledge_context,
                sibling_attempts=sibling_atts,
                ancestor_attempts=ancestor_atts,
                dataset_path=dataset_path,
            )
        else:
            tagged_llm = improve_llm.with_config(
                {
                    "run_name": "operator_improve",
                    "tags": ["operator=improve", f"knowledge_hits={knowledge_hits}"],
                }
            )
            result = improve_result(
                parent=parent,
                parent_score=parent_score,
                task_spec=task_spec,
                recent_traces=recent_traces,
                llm=tagged_llm,
                knowledge_context=knowledge_context,
                sibling_attempts=sibling_atts,
                ancestor_attempts=ancestor_atts,
                dataset_path=dataset_path,
            )
            new_solution = None

        candidate = Candidate(
            code=result.new_code,
            parent_hash=parent.code_hash,
            iteration=parent.iteration + 1,
        )
        ctx.artifact_writer.write_candidate(candidate)
        ctx.artifact_writer.write_rationale(candidate.code_hash, result.rationale)

        return {
            "current_candidate": candidate,
            "current_solution": new_solution,
            "parent_score_at_improve": parent_score,
            "last_operator": result.operator_name,
            "last_operator_result": result,
            "debug_streak": 0,
            "last_knowledge_hits": knowledge_hits,
            # Clear selected_parent fields so memory_update can tell which iteration this was.
            "selected_parent_candidate": None,
        }

    return _node
