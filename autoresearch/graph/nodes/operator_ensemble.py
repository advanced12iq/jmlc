"""operator_ensemble node — wraps the pure `ensemble` function."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from autoresearch.graph.context import RunContext
from autoresearch.graph.state import AutoresearchState
from autoresearch.operators.ensemble import ensemble
from schemas.shared import Candidate, Trace


def _load_candidate_code(run_dir: Path, code_hash: str, fallback_code: str) -> str:
    """Read candidate source from disk; fall back to in-memory code on error."""
    try:
        return (run_dir / "candidates" / f"{code_hash}.py").read_text(encoding="utf-8")
    except OSError:
        return fallback_code


def _select_top_n(
    traces: list[Trace],
    run_dir: Path,
    top_n: int,
    direction: str,
) -> tuple[list[Candidate], list[float]]:
    """Return top-N successful traces as (Candidate, score) pairs sorted best-first."""
    successful = [t for t in traces if t.success and t.child_score is not None]
    reverse = direction != "minimize"
    successful.sort(key=lambda t: t.child_score, reverse=reverse)
    top = successful[:top_n]

    candidates: list[Candidate] = []
    scores: list[float] = []
    for t in top:
        code = _load_candidate_code(run_dir, t.child_hash, "")
        if code:
            candidates.append(
                Candidate(code=code, parent_hash=t.parent_hash, iteration=t.iteration)
            )
            scores.append(t.child_score)
    return candidates, scores


def operator_ensemble_node(ctx: RunContext) -> Callable[[AutoresearchState], dict]:
    def _node(state: AutoresearchState) -> dict:
        task_spec = state["task_spec"]
        assert task_spec is not None

        top_n = ctx.config.operators.ensemble_top_n
        min_solutions = ctx.config.operators.min_for_ensemble

        traces = list(state.get("traces") or [])
        top_candidates, top_scores = _select_top_n(
            traces, ctx.run_dir, top_n=top_n, direction=task_spec.target_direction
        )

        # Phase 4: retrieve knowledge context when store is available.
        knowledge_context = ""
        knowledge_hits = 0
        if ctx.knowledge_store is not None and ctx.config.feature_flags.get("use_knowledge"):
            items = ctx.knowledge_store.retrieve(module=None, top_k=ctx.config.memory.top_k_per_prompt)
            knowledge_context = ctx.knowledge_store.format_for_prompt(items)
            knowledge_hits = len(items)

        tagged_llm = ctx.llm.with_config(
            {
                "run_name": "operator_ensemble",
                "tags": ["operator=ensemble", f"knowledge_hits={knowledge_hits}"],
            }
        )

        result = ensemble(
            top_candidates=top_candidates,
            top_scores=top_scores,
            task_spec=task_spec,
            llm=tagged_llm,
            min_solutions=min_solutions,
            knowledge_context=knowledge_context,
            dataset_path=state.get("dataset_path", "") or "",
        )

        if result.error == "insufficient_solutions":
            return {
                "last_operator": "ensemble",
                "last_operator_result": result,
                "last_knowledge_hits": 0,
                "calibrate_pending": False,
            }

        best = state.get("best")
        parent_hash = best.code_hash if best else None
        iteration = (best.iteration if best else 0) + 1

        new_candidate = Candidate(
            code=result.new_code,
            parent_hash=parent_hash,
            iteration=iteration,
        )
        ctx.artifact_writer.write_candidate(new_candidate)
        ctx.artifact_writer.write_rationale(new_candidate.code_hash, result.rationale)

        return {
            "current_candidate": new_candidate,
            "parent_score_at_improve": state.get("best_score"),
            "last_operator": "ensemble",
            "last_operator_result": result,
            "last_knowledge_hits": knowledge_hits,
            "calibrate_pending": True,
        }

    return _node
