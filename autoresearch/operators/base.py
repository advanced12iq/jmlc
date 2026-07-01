from __future__ import annotations

from typing import Protocol

from langchain_core.runnables import Runnable

from schemas.shared import Candidate, TaskSpec, Trace


class Operator(Protocol):
    name: str

    def apply(
        self,
        *,
        parent: Candidate,
        parent_score: float,
        task_spec: TaskSpec,
        recent_traces: list[Trace],
        llm: Runnable,
    ) -> Candidate: ...
