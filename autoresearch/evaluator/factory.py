"""Single source of truth for building the *base* evaluator.

When `AUTORESEARCH_SANDBOX_URL` is set, candidate code is executed remotely in
the sandbox container (`HttpEvaluator`); otherwise it runs locally via
`SubprocessEvaluator`. Both the improve graph (`graph.build._default_evaluator`)
and the baseline ReAct agent (`baseline_agent.tools`) go through here so the
sandbox switch is honoured everywhere.

Note: this returns the *base* evaluator only. Optional wrappers (FastProxy /
DualMode) are layered on top by the caller.
"""

from __future__ import annotations

import os

from autoresearch.evaluator.base import Evaluator


def sandbox_url() -> str | None:
    """Return the configured sandbox base URL, or None for local execution."""
    url = os.environ.get("AUTORESEARCH_SANDBOX_URL", "").strip()
    return url or None


def make_base_evaluator(
    *,
    k_folds: int = 5,
    timeout_seconds: float = 300.0,
) -> Evaluator:
    """Return an HttpEvaluator when a sandbox is configured, else a local one."""
    url = sandbox_url()
    if url is not None:
        from autoresearch.evaluator.http_runner import HttpEvaluator

        return HttpEvaluator(url, k_folds=k_folds, timeout_seconds=timeout_seconds)

    from autoresearch.evaluator.subprocess_runner import SubprocessEvaluator

    return SubprocessEvaluator(k_folds=k_folds, timeout_seconds=timeout_seconds)
