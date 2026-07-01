"""Pure `hpo` operator — LLM-driven hyperparameter optimisation.

The LLM is given the current pipeline, remaining wall-clock budget, and the
hard evaluation timeout.  It may either (A) directly edit hyperparameter
literals or (B) write a self-bounded search loop.  No model-class or
feature-engineering changes are permitted by the prompt.
"""

from __future__ import annotations

import time

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable

from autoresearch.llm.prompts import HPO_PROMPT
from autoresearch.operators.improve import _content_to_text, parse_rationale_and_code
from schemas.shared import Candidate, OperatorResult, TaskSpec


def hpo_result(
    *,
    parent: Candidate,
    parent_score: float,
    task_spec: TaskSpec,
    llm: Runnable,
    time_remaining_s: float,
    eval_timeout_seconds: float,
    dataset_path: str = "",
) -> OperatorResult:
    # Give the inner search loop at most 80 % of the remaining budget, capped
    # at (eval_timeout_seconds - 30 s safety margin).
    hpo_deadline_s = min(time_remaining_s * 0.8, max(0.0, eval_timeout_seconds - 30))

    prompt = HPO_PROMPT.format(
        task=task_spec.model_dump_json(exclude={"dataset_profile"}),
        dataset_profile=task_spec.dataset_profile or "(profile unavailable)",
        parent_score=parent_score,
        direction=task_spec.target_direction,
        parent_code=parent.code,
        dataset_path=dataset_path or "(unknown — keep DATA_PATH unchanged)",
        time_remaining_s=time_remaining_s,
        eval_timeout_seconds=eval_timeout_seconds,
        hpo_deadline_s=hpo_deadline_s,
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
            new_code = parent.code

    except Exception as exc:
        wall = time.perf_counter() - t0
        return OperatorResult(
            new_code=parent.code,
            operator_name="hpo",
            parent_solution_ids=[parent.code_hash],
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            wall_time_s=wall,
            error=repr(exc),
        )

    return OperatorResult(
        new_code=new_code,
        operator_name="hpo",
        parent_solution_ids=[parent.code_hash],
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        wall_time_s=wall,
        rationale=rationale,
    )
