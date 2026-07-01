"""SOTA reference scores and gap-closure metric for experiment reporting."""

from __future__ import annotations

SOTA_SCORES: dict[str, float] = {
    "sberbank-housing": 0.2381,  # RMSE, lower-is-better (TabRed leaderboard)
}

SOTA = SOTA_SCORES["sberbank-housing"]


def gap_closure(baseline: float, best: float, sota: float) -> float:
    """Normalised improvement metric: gap_closure = (best - baseline) / (sota - baseline).

    Direction-agnostic: numerator and denominator share sign for lower-is-better tasks,
    so the ratio is positive when improving.

    Returns:
        0.0  — agent score equals baseline (no improvement).
        1.0  — agent score equals SOTA.
        > 0  — improvement over baseline.
        < 0  — regression below baseline.
        nan  — baseline equals SOTA (degenerate).
    """
    denom = sota - baseline
    if denom == 0.0:
        return float("nan")
    return (best - baseline) / denom
