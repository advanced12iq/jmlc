"""task_inference node — extract TaskSpec + evaluate the baseline once."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from autoresearch.graph.context import RunContext
from autoresearch.graph.state import AutoresearchState
from autoresearch.state.tree import SolutionTree
from autoresearch.task_inference.dataset_profile import build_dataset_profile
from autoresearch.task_inference.extractor import extract_task_spec
from schemas.shared import BudgetUsage, Candidate


def task_inference_node(ctx: RunContext) -> Callable[[AutoresearchState], dict]:
    def _node(state: AutoresearchState) -> dict:
        baseline_code = state["baseline_code"]
        task_spec = extract_task_spec(baseline_code, ctx.llm)

        # Dataset path now flows through state (set by initial_state). Build the
        # profile by anchoring on its parent dir; build_dataset_profile already
        # extracts the DATA_PATH literal from the baseline code as a fallback.
        dataset_path_str = state.get("dataset_path") or ""
        if dataset_path_str:
            anchor_dir = Path(dataset_path_str).resolve().parent
        else:
            anchor_dir = Path.cwd()
        profile = build_dataset_profile(
            baseline_code,
            anchor_dir,
            target_column=task_spec.target_column,
        )
        # Always overwrite — prevents LLM-hallucinated text from structured-output extraction
        # from leaking into prompts when the real profile is unavailable.
        task_spec = task_spec.model_copy(update={"dataset_profile": profile})

        baseline = Candidate(code=baseline_code, iteration=0, parent_hash=None)
        ctx.artifact_writer.write_candidate(baseline)

        t0 = time.perf_counter()
        eval_result = ctx.evaluator.evaluate(baseline_code, mode=ctx.config.evaluator_mode)
        wall = time.perf_counter() - t0

        if not eval_result.ok:
            raise RuntimeError(
                f"Baseline evaluation failed: {eval_result.stderr[:1000]}"
            )

        budget_used = state.get("budget_used") or BudgetUsage()
        budget_used = BudgetUsage(
            iterations=budget_used.iterations,
            wall_seconds=budget_used.wall_seconds + wall,
            llm_input_tokens=budget_used.llm_input_tokens,
            llm_output_tokens=budget_used.llm_output_tokens,
        )

        update: dict = {
            "task_spec": task_spec,
            "best": baseline,
            "best_score": eval_result.score,
            "best_score_ci": (eval_result.ci_lo, eval_result.ci_hi),
            "best_eval": eval_result,
            "traces": list(state.get("traces") or []),
            "budget_used": budget_used,
            "best_solution": None,
            "current_solution": None,
            "selected_module_name": None,
            "module_selector_index": 0,
            # Phase 3 eval counters
            "n_fast_evals": 0,
            "n_full_evals": 1 if ctx.config.evaluator_mode == "full" else 0,
        }

        # Phase 2: split baseline into modules when modular mode is enabled.
        initial_sol = None
        if ctx.config.operators.enable_modular:
            from autoresearch.state.parser import parse
            from autoresearch.task_inference.module_splitter import split_into_modules

            initial_sol = parse(baseline_code)
            if not initial_sol.modules:
                initial_sol = split_into_modules(
                    baseline_code,
                    ctx.llm,
                    granularity=ctx.config.operators.module_granularity,
                )
            update["best_solution"] = initial_sol
        else:
            from autoresearch.state.parser import parse
            initial_sol = parse(baseline_code)

        # Phase 3: initialise the solution tree with the baseline as root.
        initial_sol.score = eval_result.score
        initial_sol.score_ci = (eval_result.ci_lo, eval_result.ci_hi)

        tree = SolutionTree()
        tree.add_root(initial_sol)
        update["tree"] = tree
        update["frontier_node_id"] = None

        ctx.artifact_writer.write_baseline(
            {
                "node_id": tree.root_id,
                "code_hash": baseline.code_hash,
                "score": eval_result.score,
                "score_ci": [eval_result.ci_lo, eval_result.ci_hi],
                "eval_mode": ctx.config.evaluator_mode,
                "operator": "baseline",
                "success": True,
            }
        )

        # Phase 4: seed knowledge store from wisdom when both flags are on.
        if (
            ctx.knowledge_store is not None
            and ctx.config.feature_flags.get("use_wisdom")
            and ctx.config.memory.wisdom_path is not None
        ):
            from autoresearch.memory.wisdom import WisdomStore
            try:
                wisdom_store = WisdomStore.load(ctx.config.memory.wisdom_path)
                relevant = wisdom_store.retrieve(task_spec)
                seeded = wisdom_store.to_knowledge_items(relevant, iteration=0)
                for item in seeded:
                    ctx.knowledge_store.add(item)
            except Exception:
                pass  # wisdom loading failure is non-fatal

        return update

    return _node
