"""Pure-logic test for the improve operator (no LangGraph)."""

from __future__ import annotations

from autoresearch.operators.improve import improve, strip_code_fence, summarize_traces
from schemas.shared import Candidate, TaskSpec, Trace


def test_strip_code_fence_with_python_tag():
    text = "noise\n```python\nprint('x')\n```\nmore noise"
    assert strip_code_fence(text) == "print('x')"


def test_strip_code_fence_without_tag():
    text = "noise\n```\nprint('x')\n```\nmore"
    assert strip_code_fence(text) == "print('x')"


def test_strip_code_fence_no_block_returns_raw():
    assert strip_code_fence("hello") == "hello"
    assert strip_code_fence("") == ""


def test_summarize_traces_empty():
    assert "no prior" in summarize_traces([])


def test_improve_uses_stub_llm(static_stub_llm):
    parent = Candidate(code="print('parent')\n", iteration=0)
    spec = TaskSpec(
        task_type="binary_classification",
        metric="roc_auc",
        target_direction="maximize",
        dataset_id=None,
        n_classes=2,
        feature_count=None,
    )
    child = improve(
        parent=parent,
        parent_score=0.5,
        task_spec=spec,
        recent_traces=[],
        llm=static_stub_llm,
    )
    assert child.iteration == 1
    assert child.parent_hash == parent.code_hash
    assert child.code != parent.code
    assert "iter" in child.code
