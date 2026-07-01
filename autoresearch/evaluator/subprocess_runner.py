"""Generic subprocess-based evaluator. Knows nothing about CatBoost or TabArena —
it just runs an arbitrary Python file and parses a final JSON line from stdout.

Contract for baseline_code (see experiments/baselines/README.md):
- Hardcodes its dataset path as a top-level `DATA_PATH = "..."` literal.
- Reads env var `AUTORESEARCH_EVAL_MODE` ("fast" | "full").
- In `full` mode, reads `AUTORESEARCH_K_FOLDS` (default 5).
- Ends with a single line: `print(json.dumps({"score": <float>, "fold_scores": [<floats>]}))`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Literal

from autoresearch.evaluator.base import EvalResult


def _bootstrap_ci(scores: list[float], confidence: float = 0.95) -> tuple[float, float]:
    if len(scores) < 2:
        s = scores[0] if scores else 0.0
        return (s, s)
    try:
        import numpy as np
        from scipy.stats import bootstrap

        res = bootstrap(
            (np.array(scores),),
            statistic=np.mean,
            confidence_level=confidence,
            n_resamples=1000,
            method="percentile",
            random_state=0,
        )
        return (float(res.confidence_interval.low), float(res.confidence_interval.high))
    except Exception:
        m = sum(scores) / len(scores)
        # Fall back: half-range CI
        delta = max(scores) - min(scores)
        return (m - delta / 2, m + delta / 2)


class SubprocessEvaluator:
    """Runs `baseline_code` in a subprocess.

    The baseline is expected to hardcode its dataset path as a `DATA_PATH = "..."`
    literal at module scope. Only `AUTORESEARCH_EVAL_MODE` and
    `AUTORESEARCH_K_FOLDS` are passed through the environment to control the
    evaluation protocol (fast 80/20 split vs full k-fold CV).
    """

    def __init__(
        self,
        *,
        k_folds: int = 5,
        timeout_seconds: float = 300.0,
        extra_env: dict[str, str] | None = None,
    ):
        self.k_folds = k_folds
        self.timeout_seconds = timeout_seconds
        self.extra_env = extra_env or {}

    def evaluate(
        self,
        code: str,
        *,
        mode: Literal["fast", "full"] = "full",
    ) -> EvalResult:
        env = os.environ.copy()
        env["AUTORESEARCH_EVAL_MODE"] = mode
        env["AUTORESEARCH_K_FOLDS"] = str(self.k_folds)
        env.update(self.extra_env)

        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "candidate.py"
            script.write_text(code, encoding="utf-8")
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, str(script)],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=self.timeout_seconds,
                    cwd=td,
                )
            except subprocess.TimeoutExpired as exc:
                return EvalResult(
                    score=float("nan"),
                    ci_lo=float("nan"),
                    ci_hi=float("nan"),
                    fold_scores=[],
                    wall_seconds=time.perf_counter() - t0,
                    stderr=f"TIMEOUT after {self.timeout_seconds}s: {exc}",
                    ok=False,
                )
            wall = time.perf_counter() - t0

            if proc.returncode != 0:
                return EvalResult(
                    score=float("nan"),
                    ci_lo=float("nan"),
                    ci_hi=float("nan"),
                    fold_scores=[],
                    wall_seconds=wall,
                    stderr=proc.stderr[-4000:],
                    ok=False,
                )

            # Last non-empty stdout line is expected to be the JSON result.
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
            if not lines:
                return EvalResult(
                    score=float("nan"),
                    ci_lo=float("nan"),
                    ci_hi=float("nan"),
                    fold_scores=[],
                    wall_seconds=wall,
                    stderr=f"No output. stderr={proc.stderr[-2000:]}",
                    ok=False,
                )
            try:
                payload = json.loads(lines[-1])
                score = float(payload["score"])
                folds = [float(x) for x in payload.get("fold_scores", [score])]
            except (json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
                return EvalResult(
                    score=float("nan"),
                    ci_lo=float("nan"),
                    ci_hi=float("nan"),
                    fold_scores=[],
                    wall_seconds=wall,
                    stderr=f"Parse error: {exc}. Last line: {lines[-1][:500]}",
                    ok=False,
                )

            if mode == "fast" or len(folds) < 2:
                ci_lo, ci_hi = score, score
            else:
                ci_lo, ci_hi = _bootstrap_ci(folds)

            return EvalResult(
                score=score,
                ci_lo=ci_lo,
                ci_hi=ci_hi,
                fold_scores=folds,
                wall_seconds=wall,
                stderr=proc.stderr[-2000:] if proc.stderr else "",
                ok=True,
            )
