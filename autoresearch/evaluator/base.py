from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel


class EvalResult(BaseModel):
    score: float
    ci_lo: float
    ci_hi: float
    fold_scores: list[float]
    wall_seconds: float
    stderr: str = ""
    ok: bool = True


class Evaluator(Protocol):
    def evaluate(
        self,
        code: str,
        *,
        mode: Literal["fast", "full"] = "full",
    ) -> EvalResult: ...
