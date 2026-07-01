"""CostAwareSelector: UCB with a cost penalty based on mean child wall time."""

from __future__ import annotations

import math
from typing import Literal

from autoresearch.state.tree import SolutionTree
from schemas.shared import BudgetUsage


class CostAwareSelector:
    """UCB1 minus lambda_cost * (mean_child_wall_seconds / max_wall_seconds)."""

    def __init__(self, c: float = math.sqrt(2), lambda_cost: float = 1.0) -> None:
        self.c = c
        self.lambda_cost = lambda_cost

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

        all_costs = [v for v in tree.node_wall_seconds.values() if v > 0]
        max_cost = max(all_costs) if all_costs else 1.0

        N_total = max(1, budget_used.iterations)
        best_id = frontier[0]
        best_val = float("-inf")

        for sid in frontier:
            node = tree.nodes[sid]
            raw = node.score if node.score is not None else min_s
            if direction == "maximize":
                s_norm = (raw - min_s) / score_range
            else:
                s_norm = (max_s - raw) / score_range

            visits = max(1, len(tree.children.get(sid, [])))
            exploration = self.c * math.sqrt(math.log(N_total + 1) / visits)

            child_costs = [
                tree.node_wall_seconds.get(cid, 0.0)
                for cid in tree.children.get(sid, [])
            ]
            mean_cost = (sum(child_costs) / len(child_costs)) if child_costs else 0.0
            cost_penalty = self.lambda_cost * (mean_cost / max_cost)

            val = s_norm + exploration - cost_penalty
            if val > best_val:
                best_val = val
                best_id = sid

        return best_id, None
