"""Shared test fixtures: static-stub LLM and dummy evaluator."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda

# Ensure repo root is importable as `autoresearch`, `schemas`, etc.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.evaluator.base import EvalResult  # noqa: E402
from schemas.shared import TaskSpec  # noqa: E402


class _StructuredOutputRunnable(Runnable):
    """Runnable that returns the canned object regardless of input."""

    def __init__(self, output_obj: Any):
        self._output = output_obj

    def invoke(self, input: Any, config: dict | None = None, **kwargs) -> Any:
        return self._output


class StaticStubLLM(Runnable):
    """Static-stub LLM:
    - `.with_structured_output(TaskSpec)` returns a canned binary_classification spec.
    - Plain `.invoke(prompt)` returns an AIMessage containing a code block
      that is the prompt's parent code with `# iter N` appended.
    """

    def __init__(self):
        self._iter_counter = 0

    def with_structured_output(self, schema):
        return _StructuredOutputRunnable(
            TaskSpec(
                task_type="binary_classification",
                metric="roc_auc",
                target_direction="maximize",
                dataset_id=None,
                n_classes=2,
                feature_count=None,
                notes="canned-stub",
            )
        )

    def invoke(self, input: Any, config: dict | None = None, **kwargs) -> Any:
        self._iter_counter += 1
        prompt = str(input)
        # Extract a parent_code chunk if present in the prompt; otherwise fabricate one.
        marker = "```python"
        start = prompt.find(marker)
        if start >= 0:
            end = prompt.find("```", start + len(marker))
            parent_code = prompt[start + len(marker) : end].strip() if end > 0 else ""
        else:
            parent_code = "# stub parent\nprint('stub')"
        new_code = parent_code + f"\n# iter {self._iter_counter}\n"
        return AIMessage(content=f"```python\n{new_code}\n```")

    def with_config(self, config):
        return self


class DummyEvaluator:
    """Returns deterministic increasing scores so the loop has an improvement signal."""

    def __init__(self, scores: list[float] | None = None):
        self._scores = list(scores or [0.50, 0.55, 0.60, 0.65, 0.70])
        self._call = 0

    def evaluate(self, code: str, *, mode: str = "full") -> EvalResult:
        score = self._scores[min(self._call, len(self._scores) - 1)]
        self._call += 1
        return EvalResult(
            score=score,
            ci_lo=score - 0.01,
            ci_hi=score + 0.01,
            fold_scores=[score],
            wall_seconds=0.01,
            stderr="",
            ok=True,
        )


class FailingThenRecoveringEvaluator:
    """Returns ok=False on the second call, then ok=True with increasing scores.

    Used to exercise the debug branch in smoke tests.
    """

    def __init__(self):
        self._scores = [0.50, 0.55, 0.60, 0.65, 0.70, 0.72, 0.74, 0.76, 0.78]
        self._call = 0

    def evaluate(self, code: str, *, mode: str = "full") -> EvalResult:
        call = self._call
        self._call += 1
        if call == 1:  # second call fails (after baseline succeeds)
            return EvalResult(
                score=0.0, ci_lo=0.0, ci_hi=0.0,
                fold_scores=[0.0], wall_seconds=0.01,
                stderr="RuntimeError: intentional failure for smoke test",
                ok=False,
            )
        score = self._scores[min(call, len(self._scores) - 1)]
        return EvalResult(
            score=score, ci_lo=score - 0.01, ci_hi=score + 0.01,
            fold_scores=[score], wall_seconds=0.01, stderr="", ok=True,
        )


@pytest.fixture
def static_stub_llm() -> StaticStubLLM:
    return StaticStubLLM()


@pytest.fixture
def dummy_evaluator() -> DummyEvaluator:
    return DummyEvaluator()


@pytest.fixture
def failing_then_recovering_evaluator() -> FailingThenRecoveringEvaluator:
    return FailingThenRecoveringEvaluator()


@pytest.fixture
def tmp_artifact_dir(tmp_path) -> Path:
    return tmp_path / "results"
