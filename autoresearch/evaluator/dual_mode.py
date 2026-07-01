"""DualModeEvaluator — fast screening then conditional full evaluation."""

from __future__ import annotations

import statistics
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from autoresearch.evaluator.base import EvalResult, Evaluator


class DualModeEvaluator:
    """Wraps an Evaluator: runs fast eval first, promotes to full only if promising.

    Used inside evaluator_node when feature_flags["use_dual_mode"] is True.
    """

    def __init__(
        self,
        inner: Evaluator,
        *,
        fast_threshold_percentile: float = 0.5,
        K_pending: int = 5,
    ) -> None:
        self.inner = inner
        self.fast_threshold_percentile = fast_threshold_percentile
        self.K_pending = K_pending

    def screen(self, code: str) -> EvalResult:
        return self.inner.evaluate(code, mode="fast")

    def confirm(self, code: str) -> EvalResult:
        return self.inner.evaluate(code, mode="full")

    def should_promote(
        self,
        fast_result: EvalResult,
        frontier_scores: list[float],
        direction: str,
    ) -> bool:
        """Return True if fast_result is promising enough to warrant full eval."""
        if len(frontier_scores) < self.K_pending:
            return True  # warmup: always promote until we have enough reference points

        try:
            percentile_idx = max(
                0, min(99, int(self.fast_threshold_percentile * 100) - 1)
            )
            quantiles = statistics.quantiles(frontier_scores, n=100)
            threshold = quantiles[percentile_idx]
        except statistics.StatisticsError:
            return True  # not enough data to compute quantile — promote

        if direction == "maximize":
            return fast_result.score >= threshold
        return fast_result.score <= threshold
