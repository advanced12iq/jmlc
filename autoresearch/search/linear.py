"""LinearSelector: always expand the globally best full-eval node.

Replicates Phase 2 behavior — improve from best-so-far at every step.
Used as the baseline for E3.1/E3.8 comparisons.
"""

from __future__ import annotations

from typing import Literal

from autoresearch.state.tree import SolutionTree
from schemas.shared import BudgetUsage


class LinearSelector:
    """Always selects the globally best full-eval node (greedy / Phase 2 compatible)."""

    def select(
        self,
        tree: SolutionTree,
        budget_used: BudgetUsage,
        *,
        direction: Literal["maximize", "minimize"],
        **_kwargs: object,
    ) -> tuple[str, str | None]:
        best = tree.best_node(direction)
        if best is not None:
            return best.solution_id, None
        if tree.root_id is not None:
            return tree.root_id, None
        raise ValueError("Tree is empty — cannot select a node")
