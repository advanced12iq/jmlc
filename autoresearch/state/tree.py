"""SolutionTree — in-memory tree of Solutions for Phase 3 search policies."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from autoresearch.state.solution import Solution


class SolutionTree(BaseModel):
    """Tree of Solutions built during the autoresearch run.

    Nodes are never deleted or overwritten after insertion (immutable contract).
    Only eval_status and operators_applied are updated after add_node.
    """

    nodes: dict[str, Solution] = Field(default_factory=dict)
    children: dict[str, list[str]] = Field(default_factory=dict)
    root_id: str | None = None
    operators_applied: dict[str, list[str]] = Field(default_factory=dict)
    eval_status: dict[str, Literal["fast", "full", "discarded"]] = Field(
        default_factory=dict
    )
    insertion_order: list[str] = Field(default_factory=list)
    node_wall_seconds: dict[str, float] = Field(default_factory=dict)

    def add_root(self, sol: Solution) -> None:
        """Add the baseline solution as the tree root (always full-eval status)."""
        self.nodes[sol.solution_id] = sol
        self.children[sol.solution_id] = []
        self.eval_status[sol.solution_id] = "full"
        self.insertion_order.append(sol.solution_id)
        self.root_id = sol.solution_id

    def add_node(self, sol: Solution, *, wall_seconds: float = 0.0) -> None:
        """Add a new Solution as a child of sol.parent_id."""
        if sol.parent_id is None or sol.parent_id not in self.nodes:
            raise ValueError(
                f"parent_id={sol.parent_id!r} not in tree nodes"
            )
        self.nodes[sol.solution_id] = sol
        self.children.setdefault(sol.parent_id, []).append(sol.solution_id)
        self.children.setdefault(sol.solution_id, [])
        self.insertion_order.append(sol.solution_id)
        self.node_wall_seconds[sol.solution_id] = wall_seconds

    def mark_eval_status(
        self, solution_id: str, status: Literal["fast", "full", "discarded"]
    ) -> None:
        self.eval_status[solution_id] = status

    def record_operator(self, solution_id: str, operator_name: str) -> None:
        self.operators_applied.setdefault(solution_id, []).append(operator_name)

    def applied_operators(self, solution_id: str) -> list[str]:
        return list(self.operators_applied.get(solution_id, []))

    def get_frontier(
        self, direction: Literal["maximize", "minimize"]
    ) -> list[str]:
        """Return ids of full-eval nodes sorted best-first."""
        full_ids = [
            sid for sid, status in self.eval_status.items() if status == "full"
        ]
        if direction == "maximize":
            return sorted(
                full_ids,
                key=lambda sid: (
                    self.nodes[sid].score
                    if self.nodes[sid].score is not None
                    else float("-inf")
                ),
                reverse=True,
            )
        return sorted(
            full_ids,
            key=lambda sid: (
                self.nodes[sid].score
                if self.nodes[sid].score is not None
                else float("inf")
            ),
        )

    def best_node(
        self, direction: Literal["maximize", "minimize"]
    ) -> Solution | None:
        frontier = self.get_frontier(direction)
        return self.nodes[frontier[0]] if frontier else None

    def path_to_root(self, solution_id: str) -> list[str]:
        path: list[str] = []
        current: str | None = solution_id
        seen: set[str] = set()
        while current is not None and current not in seen:
            path.append(current)
            seen.add(current)
            sol = self.nodes.get(current)
            current = sol.parent_id if sol is not None else None
        return path

    def last_full_node_id(self) -> str | None:
        """Most recently inserted node with eval_status='full'. Used by LinearSelector."""
        for sid in reversed(self.insertion_order):
            if self.eval_status.get(sid) == "full":
                return sid
        return self.root_id

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def max_depth(self) -> int:
        if self.root_id is None:
            return 0
        max_d = 0
        stack: list[tuple[str, int]] = [(self.root_id, 0)]
        while stack:
            node_id, depth = stack.pop()
            max_d = max(max_d, depth)
            for child_id in self.children.get(node_id, []):
                stack.append((child_id, depth + 1))
        return max_d

    @property
    def branching_factor(self) -> float:
        if not self.nodes:
            return 0.0
        internal = [nid for nid, ch in self.children.items() if ch]
        if not internal:
            return 0.0
        return sum(len(self.children[nid]) for nid in internal) / len(internal)
