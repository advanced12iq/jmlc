"""LLM-driven annotation of baseline code with module markers.

Falls back to whole-file mode (single Solution with empty modules)
if the LLM produces no valid markers.
"""

from __future__ import annotations

from langchain_core.runnables import Runnable

from autoresearch.llm.prompts import GRANULARITY_INSTRUCTIONS, MODULE_SPLIT_PROMPT
from autoresearch.state.parser import parse
from autoresearch.state.solution import Solution


def split_into_modules(
    code: str,
    llm: Runnable,
    *,
    granularity: str = "coarse",
    callbacks=None,
) -> Solution:
    """Ask the LLM to annotate code with module markers, then parse.

    Never raises: on any failure, returns a whole-file Solution.
    """
    from langchain_core.messages import BaseMessage

    from autoresearch.operators.improve import _content_to_text, strip_code_fence

    granularity_instruction = GRANULARITY_INSTRUCTIONS.get(
        granularity, GRANULARITY_INSTRUCTIONS["coarse"]
    )

    try:
        prompt = MODULE_SPLIT_PROMPT.format(
            code=code,
            granularity_instruction=granularity_instruction,
        )
        invoke_cfg = {"callbacks": callbacks} if callbacks else None
        if invoke_cfg:
            response = llm.invoke(prompt, config=invoke_cfg)
        else:
            response = llm.invoke(prompt)

        if isinstance(response, BaseMessage):
            text = _content_to_text(response.content)
        else:
            text = _content_to_text(response)

        annotated = strip_code_fence(text)
        if not annotated:
            raise ValueError("LLM returned empty response")

        sol = parse(annotated)
        if not sol.modules:
            raise ValueError("No module markers in LLM output")

        return sol

    except Exception:
        # Fallback: whole-file mode.
        return parse(code)
