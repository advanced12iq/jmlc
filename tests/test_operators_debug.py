"""Unit tests for the pure `debug` operator."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable

from autoresearch.operators.debug import debug
from schemas.shared import Candidate, TaskSpec

_TASK = TaskSpec(
    task_type="binary_classification",
    metric="roc_auc",
    target_direction="maximize",
    dataset_id=None,
    n_classes=2,
)

_BROKEN_CANDIDATE = Candidate(
    code="import pandas as pd\nprint('oops'  # syntax error",
    iteration=1,
)


class _FixStubLLM(Runnable):
    """Returns a valid-looking fixed code block."""

    def invoke(self, input, config=None, **kwargs):
        return AIMessage(content="```python\n# fixed\nprint('ok')\n```")

    def with_config(self, config):
        return self


class _RaisingLLM(Runnable):
    """Always raises."""

    def invoke(self, input, config=None, **kwargs):
        raise RuntimeError("llm unavailable")

    def with_config(self, config):
        return self


def test_debug_happy_path():
    result = debug(
        parent=_BROKEN_CANDIDATE,
        stderr="SyntaxError: unexpected EOF",
        task_spec=_TASK,
        llm=_FixStubLLM(),
    )
    assert result.operator_name == "debug"
    assert result.error is None
    assert result.new_code.strip() == "# fixed\nprint('ok')"
    assert result.parent_solution_ids == [_BROKEN_CANDIDATE.code_hash]
    assert isinstance(result.tokens_in, int)
    assert isinstance(result.tokens_out, int)
    assert result.wall_time_s >= 0.0


def test_debug_empty_stderr():
    result = debug(
        parent=_BROKEN_CANDIDATE,
        stderr="",
        task_spec=_TASK,
        llm=_FixStubLLM(),
    )
    assert result.error is None
    assert result.new_code != ""


def test_debug_captures_llm_error():
    result = debug(
        parent=_BROKEN_CANDIDATE,
        stderr="some error",
        task_spec=_TASK,
        llm=_RaisingLLM(),
    )
    assert result.operator_name == "debug"
    assert result.error is not None
    assert "RuntimeError" in result.error
    # Falls back to parent code.
    assert result.new_code == _BROKEN_CANDIDATE.code


def test_debug_fallback_on_empty_response():
    class _EmptyLLM(Runnable):
        def invoke(self, input, config=None, **kwargs):
            return AIMessage(content="")

        def with_config(self, config):
            return self

    result = debug(
        parent=_BROKEN_CANDIDATE,
        stderr="error",
        task_spec=_TASK,
        llm=_EmptyLLM(),
    )
    assert result.new_code == _BROKEN_CANDIDATE.code
