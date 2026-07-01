"""HTTP evaluator client — ships candidate code to the sandbox microservice.

Implements the same `Evaluator` Protocol as `SubprocessEvaluator`, but instead
of running the candidate locally it POSTs the code to a sandbox service
(`POST {base_url}/evaluate`) that executes it in an isolated container and
returns an `EvalResult` payload.

Selected automatically by `autoresearch.evaluator.factory.make_base_evaluator`
when the `AUTORESEARCH_SANDBOX_URL` env var is set.
"""

from __future__ import annotations

from typing import Literal

import httpx

from autoresearch.evaluator.base import EvalResult


class HttpEvaluator:
    """Evaluator that delegates execution to a remote sandbox service."""

    def __init__(
        self,
        base_url: str,
        *,
        k_folds: int = 5,
        timeout_seconds: float = 300.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.k_folds = k_folds
        self.timeout_seconds = timeout_seconds
        # Allow the sandbox the full eval budget plus a network/startup buffer.
        self._http_timeout = timeout_seconds + 30.0

    def evaluate(
        self,
        code: str,
        *,
        mode: Literal["fast", "full"] = "full",
    ) -> EvalResult:
        try:
            resp = httpx.post(
                f"{self.base_url}/evaluate",
                json={
                    "code": code,
                    "mode": mode,
                    "k_folds": self.k_folds,
                    "timeout_seconds": self.timeout_seconds,
                },
                timeout=self._http_timeout,
            )
            resp.raise_for_status()
            return EvalResult.model_validate(resp.json())
        except Exception as exc:  # noqa: BLE001 — any transport/parse failure is a failed eval
            return EvalResult(
                score=float("nan"),
                ci_lo=float("nan"),
                ci_hi=float("nan"),
                fold_scores=[],
                wall_seconds=0.0,
                stderr=f"SANDBOX ERROR ({self.base_url}): {exc!r}",
                ok=False,
            )
