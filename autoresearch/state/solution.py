"""Modular solution representation for Phase 2."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, Field


class Solution(BaseModel):
    """Modular representation of a candidate solution.

    modules: per-module code blocks, keyed by module name.
             Empty dict means whole-file mode (code lives in glue_code).
    glue_code: everything before the first module marker (imports, constants,
               main block) — or the entire file when modules is empty.
    """

    modules: dict[str, str]
    glue_code: str
    score: float | None = None
    score_ci: tuple[float, float] | None = None
    solution_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    parent_id: str | None = None
    # Phase 5: rationale captured from the operator that produced this Solution.
    # Used to feed history of prior attempts into the next improve prompt.
    rationale: str = ""
    # Phase 5: name of the operator that produced this node (set by memory_update).
    operator_used: str = ""

    def assembled_code(self) -> str:
        from autoresearch.state.serializer import serialize
        return serialize(self)

    @property
    def module_names(self) -> list[str]:
        return list(self.modules.keys())

    @property
    def is_modular(self) -> bool:
        return bool(self.modules)
