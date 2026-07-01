"""TreeSelector: UCB-style node selection (exploit score + explore unexpanded)."""

from __future__ import annotations

import math
from typing import Literal

from autoresearch.state.tree import SolutionTree
from schemas.shared import BudgetUsage


class TreeSelector:
    """UCB1-style selection: s_norm + c * sqrt(log(N+1) / max(1, n_children))."""

    def __init__(self, c: float = math.sqrt(2)) -> None:
        self.c = c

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
        if len(frontier) == 1:
            return frontier[0], None

        scores = [
            tree.nodes[sid].score
            for sid in frontier
            if tree.nodes[sid].score is not None
        ]
        if not scores:
            return frontier[0]

        min_s, max_s = min(scores), max(scores)
        score_range = max_s - min_s or 1.0

        N_total = max(1, budget_used.iterations)
        best_id = frontier[0]
        best_ucb = float("-inf")

        for sid in frontier:
            node = tree.nodes[sid]
            raw = node.score if node.score is not None else min_s
            if direction == "maximize":
                s_norm = (raw - min_s) / score_range
            else:
                s_norm = (max_s - raw) / score_range

            visits = max(1, len(tree.children.get(sid, [])))
            ucb = s_norm + self.c * math.sqrt(math.log(N_total + 1) / visits)
            if ucb > best_ucb:
                best_ucb = ucb
                best_id = sid

        return best_id, None
