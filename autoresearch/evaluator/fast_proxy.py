"""Adapter forcing `mode="fast"` for the underlying evaluator.

Used when feature flag `use_fast_proxy=True` is set. Off by default in Phase 0,
but provided so calibration experiments (E0.2) can exercise both code paths
through the same Evaluator interface.
"""

from __future__ import annotations

from typing import Literal

from autoresearch.evaluator.base import EvalResult, Evaluator


class FastProxyEvaluator:
    def __init__(self, inner: Evaluator):
        self.inner = inner

    def evaluate(
        self,
        code: str,
        *,
        mode: Literal["fast", "full"] = "fast",
    ) -> EvalResult:
        # Ignore requested mode — always fast.
        return self.inner.evaluate(code, mode="fast")
