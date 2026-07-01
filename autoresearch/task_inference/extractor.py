"""LLM-driven extraction of a TaskSpec from baseline code."""

from __future__ import annotations

from langchain_core.runnables import Runnable

from autoresearch.llm.prompts import TASK_INFERENCE_PROMPT
from schemas.shared import TaskSpec


def extract_task_spec(code: str, llm: Runnable, *, callbacks=None) -> TaskSpec:
    """Single structured-output call. Raises on failure — caller decides retry.

    Pass `callbacks=[handler]` to make this call a child of an existing trace
    (e.g., the validator's outer span).
    """
    chain = llm.with_structured_output(TaskSpec)
    invoke_cfg = {"callbacks": callbacks} if callbacks else None
    result = chain.invoke(TASK_INFERENCE_PROMPT.format(code=code), config=invoke_cfg)
    if not isinstance(result, TaskSpec):
        result = TaskSpec.model_validate(result)
    return result
