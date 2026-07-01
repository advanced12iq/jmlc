"""NodeSelector Protocol for Phase 3 search policies."""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from autoresearch.state.tree import SolutionTree
from schemas.shared import BudgetUsage


@runtime_checkable
class NodeSelector(Protocol):
    def select(
        self,
        tree: SolutionTree,
        budget_used: BudgetUsage,
        *,
        direction: Literal["maximize", "minimize"],
        **kwargs: object,
    ) -> tuple[str, str | None]: ...
