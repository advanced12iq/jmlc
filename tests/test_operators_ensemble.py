"""Unit tests for the pure `ensemble` operator."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable

from autoresearch.operators.ensemble import ensemble
from schemas.shared import Candidate, TaskSpec

_TASK = TaskSpec(
    task_type="binary_classification",
    metric="roc_auc",
    target_direction="maximize",
    dataset_id=None,
    n_classes=2,
)


def _make_candidates(n: int) -> list[Candidate]:
    return [Candidate(code=f"# solution {i}\nprint({i})", iteration=i) for i in range(n)]


class _EnsembleStubLLM(Runnable):
    def invoke(self, input, config=None, **kwargs):
        return AIMessage(content="```python\n# combined solution\nprint('ensemble')\n```")

    def with_config(self, config):
        return self


def test_ensemble_insufficient_solutions():
    result = ensemble(
        top_candidates=_make_candidates(1),
        top_scores=[0.8],
        task_spec=_TASK,
        llm=_EnsembleStubLLM(),
        min_solutions=2,
    )
    assert result.operator_name == "ensemble"
    assert result.error == "insufficient_solutions"
    assert result.new_code == ""
    assert result.tokens_in == 0
    assert result.tokens_out == 0


def test_ensemble_happy_path():
    candidates = _make_candidates(3)
    scores = [0.7, 0.75, 0.8]
    result = ensemble(
        top_candidates=candidates,
        top_scores=scores,
        task_spec=_TASK,
        llm=_EnsembleStubLLM(),
        min_solutions=2,
    )
    assert result.operator_name == "ensemble"
    assert result.error is None
    assert result.new_code.strip() == "# combined solution\nprint('ensemble')"
    assert len(result.parent_solution_ids) == 3
    for c in candidates:
        assert c.code_hash in result.parent_solution_ids


def test_ensemble_zero_candidates():
    result = ensemble(
        top_candidates=[],
        top_scores=[],
        task_spec=_TASK,
        llm=_EnsembleStubLLM(),
        min_solutions=2,
    )
    assert result.error == "insufficient_solutions"


def test_ensemble_captures_llm_error():
    class _RaisingLLM(Runnable):
        def invoke(self, input, config=None, **kwargs):
            raise ValueError("timeout")

        def with_config(self, config):
            return self

    candidates = _make_candidates(3)
    result = ensemble(
        top_candidates=candidates,
        top_scores=[0.7, 0.75, 0.8],
        task_spec=_TASK,
        llm=_RaisingLLM(),
        min_solutions=2,
    )
    assert result.error is not None
    assert "ValueError" in result.error
