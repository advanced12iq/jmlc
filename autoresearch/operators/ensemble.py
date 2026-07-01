"""Pure `ensemble` operator — no LangGraph dependency.

Combines top-N solutions into a new candidate. Returns immediately with
error="insufficient_solutions" if fewer than min_solutions candidates are
provided (the node wrapper handles this by falling back to improve).
"""

from __future__ import annotations

import time

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable

from autoresearch.llm.prompts import ENSEMBLE_PROMPT
from autoresearch.operators.improve import _content_to_text, parse_rationale_and_code
from schemas.shared import Candidate, OperatorResult, TaskSpec


def ensemble(
    *,
    top_candidates: list[Candidate],
    top_scores: list[float],
    task_spec: TaskSpec,
    llm: Runnable,
    min_solutions: int = 2,
    knowledge_context: str = "",
    dataset_path: str = "",
) -> OperatorResult:
    if len(top_candidates) < min_solutions:
        return OperatorResult(
            new_code="",
            operator_name="ensemble",
            parent_solution_ids=[c.code_hash for c in top_candidates],
            tokens_in=0,
            tokens_out=0,
            wall_time_s=0.0,
            error="insufficient_solutions",
        )

    solution_blocks = []
    for i, (cand, score) in enumerate(zip(top_candidates, top_scores), start=1):
        solution_blocks.append(
            f"## Solution {i}  (score={score:.4f})\n```python\n{cand.code}\n```"
        )
    solutions_text = "\n\n".join(solution_blocks)

    prompt = ENSEMBLE_PROMPT.format(
        task=task_spec.model_dump_json(exclude={"dataset_profile"}),
        dataset_profile=task_spec.dataset_profile or "(profile unavailable)",
        dataset_path=dataset_path or "(unknown — keep DATA_PATH unchanged)",
        knowledge_context=knowledge_context or "(no relevant findings yet)",
        n=len(top_candidates),
        solutions=solutions_text,
    )

    tokens_in = 0
    tokens_out = 0
    t0 = time.perf_counter()

    try:
        response = llm.invoke(prompt)
        wall = time.perf_counter() - t0

        if isinstance(response, BaseMessage):
            text = _content_to_text(response.content)
            usage = getattr(response, "usage_metadata", None)
            if usage:
                tokens_in = usage.get("input_tokens", 0) or 0
                tokens_out = usage.get("output_tokens", 0) or 0
        else:
            text = _content_to_text(response)

        rationale, new_code = parse_rationale_and_code(text)
        if not new_code:
            new_code = top_candidates[0].code

    except Exception as exc:
        wall = time.perf_counter() - t0
        return OperatorResult(
            new_code=top_candidates[0].code if top_candidates else "",
            operator_name="ensemble",
            parent_solution_ids=[c.code_hash for c in top_candidates],
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            wall_time_s=wall,
            error=repr(exc),
        )

    return OperatorResult(
        new_code=new_code,
        operator_name="ensemble",
        parent_solution_ids=[c.code_hash for c in top_candidates],
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        wall_time_s=wall,
        rationale=rationale,
    )
