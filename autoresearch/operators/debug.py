"""Pure `debug` operator — no LangGraph dependency.

Receives a broken candidate (with its stderr) and asks the LLM to fix it.
"""

from __future__ import annotations

import time

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable

from autoresearch.llm.prompts import DEBUG_PROMPT
from autoresearch.operators.improve import _content_to_text, parse_rationale_and_code
from schemas.shared import Candidate, OperatorResult, TaskSpec


def debug(
    *,
    parent: Candidate,
    stderr: str,
    task_spec: TaskSpec,
    llm: Runnable,
    dataset_path: str = "",
) -> OperatorResult:
    prompt = DEBUG_PROMPT.format(
        task=task_spec.model_dump_json(exclude={"dataset_profile"}),
        broken_code=parent.code,
        stderr=stderr or "(no stderr captured)",
        dataset_path=dataset_path or "(unknown — keep DATA_PATH unchanged)",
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
            operator_name="debug",
            parent_solution_ids=[parent.code_hash],
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            wall_time_s=wall,
            error=repr(exc),
        )

    return OperatorResult(
        new_code=new_code,
        operator_name="debug",
        parent_solution_ids=[parent.code_hash],
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        wall_time_s=wall,
        rationale=rationale,
    )
