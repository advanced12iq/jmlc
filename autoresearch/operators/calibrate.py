"""Pure `calibrate` operator — applies post-hoc calibration / target transforms.

Takes a single parent pipeline (typically the best ensemble result) and wraps
it with calibration (Platt/isotonic for classification) or a target transform
(log1p/Yeo-Johnson for regression). No model architecture or FE changes.
"""

from __future__ import annotations

import time

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable

from autoresearch.llm.prompts import CALIBRATE_PROMPT
from autoresearch.operators.improve import _content_to_text, parse_rationale_and_code
from schemas.shared import Candidate, OperatorResult, TaskSpec


def calibrate(
    *,
    parent: Candidate,
    parent_score: float,
    task_spec: TaskSpec,
    llm: Runnable,
    knowledge_context: str = "",
    dataset_path: str = "",
) -> OperatorResult:
    prompt = CALIBRATE_PROMPT.format(
        task=task_spec.model_dump_json(exclude={"dataset_profile"}),
        dataset_profile=task_spec.dataset_profile or "(profile unavailable)",
        parent_score=parent_score,
        direction=task_spec.target_direction,
        parent_code=parent.code,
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
            operator_name="calibrate",
            parent_solution_ids=[parent.code_hash],
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            wall_time_s=wall,
            error=repr(exc),
        )

    return OperatorResult(
        new_code=new_code,
        operator_name="calibrate",
        parent_solution_ids=[parent.code_hash],
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        wall_time_s=wall,
        rationale=rationale,
    )
