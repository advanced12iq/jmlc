"""BeamSelector: round-robin expansion over top-K frontier nodes."""

from __future__ import annotations

from typing import Literal

from autoresearch.state.tree import SolutionTree
from schemas.shared import BudgetUsage


class BeamSelector:
    """Cycles through the top-K nodes by score in round-robin order."""

    def __init__(self, k: int = 2) -> None:
        self.k = k
        self._rr_index: int = 0

    def select(
        self,
        tree: SolutionTree,
        budget_used: BudgetUsage,
        *,
        direction: Literal["maximize", "minimize"],
        **_kwargs: object,
    ) -> tuple[str, str | None]:
        frontier = tree.get_frontier(direction)
        if not frontier:
            if tree.root_id is not None:
                return tree.root_id, None
            raise ValueError("Tree is empty — cannot select a node")
        beam = frontier[: self.k]
        chosen = beam[self._rr_index % len(beam)]
        self._rr_index += 1
        return chosen, None
