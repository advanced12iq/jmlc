"""Eval sandbox service.

A minimal FastAPI app that runs LLM-generated candidate code in isolation and
returns the score. It reuses the project's `SubprocessEvaluator` (same execution
contract as local runs) so there is a single source of truth for evaluation.

Security posture (enforced by the container, see docker/sandbox.Dockerfile +
docker-compose.yml): runs as a non-root user, datasets mounted read-only, no
secrets in the environment, no published ports (reachable only from the backend
over the internal network), and CPU/memory/pids limits.
"""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from autoresearch.evaluator.subprocess_runner import SubprocessEvaluator

app = FastAPI(title="autoresearch-sandbox", version="1.0.0")


class EvalRequest(BaseModel):
    code: str
    mode: Literal["fast", "full"] = "full"
    k_folds: int = 5
    timeout_seconds: float = 300.0


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/evaluate")
def evaluate(req: EvalRequest) -> dict:
    evaluator = SubprocessEvaluator(
        k_folds=req.k_folds,
        timeout_seconds=req.timeout_seconds,
    )
    result = evaluator.evaluate(req.code, mode=req.mode)
    return result.model_dump()
