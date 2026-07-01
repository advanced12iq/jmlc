"""memory_update node — append trace, increment budget, update tree, push scores."""

from __future__ import annotations

from collections.abc import Callable

from autoresearch.graph.context import RunContext
from autoresearch.graph.state import AutoresearchState
from autoresearch.observability.langfuse_callback import push_iteration_score
from autoresearch.state.solution import Solution
from schemas.shared import BudgetUsage, Trace


def memory_update_node(ctx: RunContext) -> Callable[[AutoresearchState], dict]:
    def _node(state: AutoresearchState) -> dict:
        candidate = state["current_candidate"]
        eval_result = state["current_eval"]
        assert candidate is not None and eval_result is not None

        parent_score = state.get("parent_score_at_improve")
        task_spec = state["task_spec"]
        last_eval_mode = state.get("last_eval_mode") or "full"
        last_fast_score = state.get("last_fast_score")

        if parent_score is None or not eval_result.ok:
            delta = None
            success = False
        else:
            delta = eval_result.score - parent_score
            if task_spec and task_spec.target_direction == "minimize":
                success = delta < 0
            else:
                success = delta > 0

        op_result = state.get("last_operator_result")
        tokens_in = 0
        tokens_out = 0
        operator_name = state.get("last_operator") or "improve"
        error_type: str | None = None
        if op_result is not None:
            tokens_in = op_result.tokens_in
            tokens_out = op_result.tokens_out
            if op_result.error:
                error_type = op_result.error[:120]
        if error_type is None and not eval_result.ok:
            # Eval failure: pull error from stderr (covers timeout / parse / runtime errors).
            stderr = getattr(eval_result, "stderr", None)
            if stderr:
                error_type = stderr.strip()[:120]

        # Phase 3: tree node identity
        current_sol = state.get("current_solution")
        frontier_node_id = state.get("frontier_node_id")
        tree = state.get("tree")

        # If no Solution was produced (debug/ensemble whole-file), create one for the tree.
        if current_sol is None and frontier_node_id is not None:
            current_sol = Solution(
                modules={},
                glue_code=candidate.code,
                parent_id=frontier_node_id,
            )

        # Set score on solution before adding to tree.
        if current_sol is not None:
            current_sol.score = eval_result.score if eval_result.ok else None
            current_sol.score_ci = (
                (eval_result.ci_lo, eval_result.ci_hi) if eval_result.ok else None
            )
            if current_sol.parent_id is None and frontier_node_id is not None:
                current_sol.parent_id = frontier_node_id
            # Phase 5: stamp rationale and operator_used onto the node so the LLM
            # selector and sibling-history prompts can surface this information.
            if op_result is not None and op_result.rationale and not current_sol.rationale:
                current_sol.rationale = op_result.rationale
            if not current_sol.operator_used:
                current_sol.operator_used = operator_name

        last_knowledge_hits = state.get("last_knowledge_hits") or 0

        trace = Trace(
            iteration=candidate.iteration,
            parent_hash=candidate.parent_hash,
            child_hash=candidate.code_hash,
            parent_score=parent_score,
            child_score=eval_result.score if eval_result.ok else float("nan"),
            child_score_ci=(eval_result.ci_lo, eval_result.ci_hi),
            delta=delta,
            success=success,
            wall_seconds=eval_result.wall_seconds,
            llm_tokens=(tokens_in, tokens_out),
            operator=operator_name,
            error_type=error_type,
            node_id=current_sol.solution_id if current_sol is not None else None,
            parent_node_id=frontier_node_id,
            eval_mode=last_eval_mode,
            fast_score=last_fast_score,
            knowledge_hits_in_context=last_knowledge_hits,
        )

        ctx.artifact_writer.append_trace(trace)

        prior_traces = list(state.get("traces") or [])
        used = state.get("budget_used") or BudgetUsage()
        # debug fixes errors, not a productive search step — don't burn iteration budget.
        iter_increment = 0 if operator_name == "debug" else 1
        new_used = BudgetUsage(
            iterations=used.iterations + iter_increment,
            wall_seconds=used.wall_seconds + eval_result.wall_seconds,
            llm_input_tokens=used.llm_input_tokens + tokens_in,
            llm_output_tokens=used.llm_output_tokens + tokens_out,
        )

        # ── tree update ──────────────────────────────────────────────────
        if tree is not None and current_sol is not None:
            try:
                tree.add_node(current_sol, wall_seconds=eval_result.wall_seconds)
            except ValueError:
                # parent_id not in tree (can happen if tree was re-initialized) — skip
                pass
            else:
                eval_status = "full" if eval_result.ok and last_eval_mode == "full" else (
                    "fast" if last_eval_mode == "fast" and not eval_result.ok else (
                        "discarded" if not eval_result.ok else "full"
                    )
                )
                if last_eval_mode == "fast" and not eval_result.ok:
                    eval_status = "discarded"
                elif last_eval_mode == "fast":
                    eval_status = "fast"
                else:
                    eval_status = "full" if eval_result.ok else "discarded"
                tree.mark_eval_status(current_sol.solution_id, eval_status)

            if frontier_node_id is not None:
                tree.record_operator(frontier_node_id, operator_name)

        # ── Langfuse scores ──────────────────────────────────────────────
        push_iteration_score(
            ctx.langfuse_handler,
            name="child_score",
            value=float(trace.child_score) if eval_result.ok else 0.0,
            comment=f"iter={candidate.iteration}",
        )
        if delta is not None:
            push_iteration_score(
                ctx.langfuse_handler,
                name="delta",
                value=float(delta),
                comment=f"iter={candidate.iteration}",
            )
            push_iteration_score(
                ctx.langfuse_handler,
                name=f"{operator_name}_delta",
                value=float(delta),
                comment=f"iter={candidate.iteration}",
            )
        best_so_far = state.get("best_score")
        if best_so_far is not None:
            push_iteration_score(
                ctx.langfuse_handler,
                name="best_so_far",
                value=float(best_so_far),
                comment=f"iter={candidate.iteration}",
            )
        push_iteration_score(
            ctx.langfuse_handler,
            name="operator_used",
            value=1.0,
            comment=operator_name,
        )

        # Phase 2: per-module scores.
        selected_module = state.get("selected_module_name")
        if selected_module is not None:
            push_iteration_score(
                ctx.langfuse_handler,
                name="module_used",
                value=1.0,
                comment=selected_module,
            )
            if delta is not None:
                push_iteration_score(
                    ctx.langfuse_handler,
                    name="delta_by_module",
                    value=float(delta),
                    comment=selected_module,
                )

        # Phase 3: tree observability scores.
        if tree is not None:
            push_iteration_score(
                ctx.langfuse_handler,
                name="tree_depth",
                value=float(tree.max_depth),
                comment=f"iter={candidate.iteration}",
            )
            push_iteration_score(
                ctx.langfuse_handler,
                name="tree_width",
                value=float(len(tree.get_frontier(task_spec.target_direction if task_spec else "maximize"))),
                comment=f"iter={candidate.iteration}",
            )
        n_fast = state.get("n_fast_evals") or 0
        n_full = state.get("n_full_evals") or 0
        if n_fast + n_full > 0:
            push_iteration_score(
                ctx.langfuse_handler,
                name="fast_to_full_ratio",
                value=n_fast / (n_fast + n_full),
                comment=f"iter={candidate.iteration}",
            )

        # Phase 4: knowledge extraction and Langfuse scores.
        iteration_count = new_used.iterations
        if ctx.knowledge_store is not None and ctx.config.feature_flags.get("use_knowledge"):
            # GC stale items.
            ctx.knowledge_store.maybe_gc(
                iteration_count,
                ctx.config.memory.soft_delete_after_stale_iters,
                ctx.config.memory.soft_delete_conf_threshold,
            )

            # Run extractor every K iterations.
            extract_period = ctx.config.memory.extract_every_n_iter
            if iteration_count > 0 and iteration_count % extract_period == 0:
                from autoresearch.memory.knowledge_extractor import extract_knowledge
                all_traces = list(state.get("traces") or []) + [trace]
                n_last = ctx.config.memory.last_n_traces_for_extractor
                recent = all_traces[-n_last:]
                task_spec_obj = state.get("task_spec")
                if task_spec_obj is not None:
                    _extraction_error: str | None = None
                    try:
                        extraction = extract_knowledge(
                            recent_traces=recent,
                            store=ctx.knowledge_store,
                            iteration=iteration_count,
                            llm=ctx.llm,
                            task_spec=task_spec_obj,
                            tree=state.get("tree"),
                            last_n_codes=ctx.config.memory.last_n_codes_for_extractor,
                        )
                        for item in extraction.new_items:
                            added = ctx.knowledge_store.add(item)
                            if added:
                                ctx.artifact_writer.append_knowledge_item(item)
                        for item_id, new_conf in extraction.updated_confidences.items():
                            ctx.knowledge_store.update_confidence(item_id, new_conf, iteration_count)
                        for item_id in extraction.stale_item_ids:
                            ctx.knowledge_store.soft_delete(item_id)
                    except Exception as _exc:
                        import sys
                        print(
                            f"[knowledge] extraction failed at iter={iteration_count}: {_exc}",
                            file=sys.stderr,
                        )

            # Always persist current snapshot to disk (cheap JSON write, enables postfact analysis).
            try:
                ctx.artifact_writer.write_knowledge_snapshot(
                    ctx.knowledge_store.snapshot_to_json()
                )
            except Exception:
                pass

            # Langfuse knowledge scores.
            ks_size = len(ctx.knowledge_store)
            push_iteration_score(
                ctx.langfuse_handler,
                name="knowledge_size",
                value=float(ks_size),
                comment=f"iter={candidate.iteration}",
            )
            active_items = [i for i in ctx.knowledge_store._items.values() if not i.soft_deleted]
            if active_items:
                mean_conf = sum(i.confidence for i in active_items) / len(active_items)
                push_iteration_score(
                    ctx.langfuse_handler,
                    name="mean_knowledge_confidence",
                    value=mean_conf,
                    comment=f"iter={candidate.iteration}",
                )
            push_iteration_score(
                ctx.langfuse_handler,
                name="knowledge_items_in_context",
                value=float(last_knowledge_hits),
                comment=f"iter={candidate.iteration}",
            )

        update: dict = {
            "traces": prior_traces + [trace],
            "budget_used": new_used,
            "iteration_count": new_used.iterations,
            "current_candidate": None,
            "current_solution": None,
            "current_eval": None,
            "parent_score_at_improve": None,
            "last_operator_result": None,
            "last_evaluation": eval_result,
            "last_fast_score": None,
            "last_eval_mode": None,
            "selected_parent_candidate": None,
            "selected_parent_solution": None,
            "selected_parent_score": None,
            "last_knowledge_hits": 0,
            "selector_operator_hint": None,
        }

        if tree is not None:
            update["tree"] = tree

        if eval_result.ok and candidate is not None:
            update["last_working_candidate"] = candidate

        return update

    return _node
