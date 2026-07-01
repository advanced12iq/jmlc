"""LLMSelector: uses an LLM call to pick the next node and operator hint.

The LLM receives the task spec, dataset profile, and a textual rendering of the
SolutionTree, then returns a JSON object with node_id and operator fields.
Includes a robust fallback: if the LLM response cannot be parsed, returns the
best-scoring frontier node with operator hint None.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Literal

from langchain_core.messages import BaseMessage

from autoresearch.llm.prompts import LLM_SELECTOR_PROMPT
from autoresearch.operators.improve import _content_to_text
from autoresearch.state.tree import SolutionTree
from schemas.shared import BudgetUsage

if TYPE_CHECKING:
    from schemas.shared import TaskSpec


_VALID_OPERATORS = {"improve", "debug", "ensemble", "hpo", "calibrate"}


def _render_tree(
    tree: SolutionTree,
    direction: Literal["maximize", "minimize"],
    *,
    max_chars: int = 8000,
    include_code: bool = False,
) -> str:
    """Render the tree as a textual list of nodes for the LLM prompt."""
    if not tree.nodes:
        return "(empty tree — no nodes yet)"

    lines: list[str] = []

    def _depth(sid: str) -> int:
        d = 0
        node = tree.nodes.get(sid)
        while node is not None and node.parent_id is not None and node.parent_id in tree.nodes:
            d += 1
            node = tree.nodes.get(node.parent_id)
        return d

    for sid in tree.insertion_order:
        node = tree.nodes.get(sid)
        if node is None:
            continue
        depth = _depth(sid)
        score_str = f"{node.score:.4f}" if node.score is not None else "N/A"
        parent_node = tree.nodes.get(node.parent_id) if node.parent_id else None
        if parent_node is not None and parent_node.score is not None and node.score is not None:
            delta = node.score - parent_node.score
            delta_str = f"{delta:+.4f}"
        else:
            delta_str = "N/A"
        op = node.operator_used or "unknown"
        rationale = node.rationale[:200].replace("\n", " ") if node.rationale else "(no rationale)"
        status = tree.eval_status.get(sid, "unknown")
        line = (
            f"[{sid[:12]}] depth={depth} op={op} score={score_str} Δ={delta_str}"
            f" status={status} — \"{rationale}\""
        )
        if include_code:
            code_preview = "\n".join(node.assembled_code().splitlines()[:30])
            line += f"\n```python\n{code_preview}\n```"
        lines.append(line)

    text = "\n".join(lines)
    if len(text) > max_chars:
        # Keep root + full-eval frontier + their parents; truncate everything else.
        frontier = tree.get_frontier(direction)
        frontier_set = set(frontier)
        parent_set: set[str] = set()
        for fid in frontier:
            n = tree.nodes.get(fid)
            if n and n.parent_id:
                parent_set.add(n.parent_id)
        root_id = tree.root_id or ""
        priority = {root_id} | frontier_set | parent_set
        kept = [sid for sid in tree.insertion_order if sid in priority]
        trimmed = []
        for sid in kept:
            node = tree.nodes.get(sid)
            if node is None:
                continue
            score_str = f"{node.score:.4f}" if node.score is not None else "N/A"
            parent_node = tree.nodes.get(node.parent_id) if node.parent_id else None
            if parent_node and parent_node.score is not None and node.score is not None:
                delta_str = f"{node.score - parent_node.score:+.4f}"
            else:
                delta_str = "N/A"
            rationale = node.rationale[:200].replace("\n", " ") if node.rationale else "(no rationale)"
            trimmed.append(
                f"[{sid[:12]}] depth={_depth(sid)} op={node.operator_used or 'unknown'}"
                f" score={score_str} Δ={delta_str} — \"{rationale}\""
            )
        text = "\n".join(trimmed)
    return text or "(no nodes available)"


def parse_selector_response(
    text: str,
    tree: SolutionTree,
    direction: Literal["maximize", "minimize"],
    available_operators: list[str],
) -> tuple[str, str | None]:
    """Parse JSON from LLM response; fallback to best node + None on failure."""
    fallback_node: str | None = None
    best = tree.best_node(direction)
    if best is not None:
        fallback_node = best.solution_id
    elif tree.root_id is not None:
        fallback_node = tree.root_id

    if fallback_node is None:
        raise ValueError("Tree is empty — cannot select a node")

    # Try to extract JSON from the response.
    try:
        # Strip markdown fences if any.
        cleaned = re.sub(r"```[a-z]*\n?", "", text).strip()
        # Find the first {...} block.
        m = re.search(r"\{[^{}]+\}", cleaned, re.DOTALL)
        if m:
            data = json.loads(m.group())
        else:
            data = json.loads(cleaned)

        node_id_short = str(data.get("node_id", ""))
        # Support both full IDs and the 12-char prefixes shown in the prompt.
        matched_node_id = None
        for sid in tree.nodes:
            if sid == node_id_short or sid.startswith(node_id_short):
                matched_node_id = sid
                break
        if matched_node_id is None:
            matched_node_id = fallback_node

        operator = str(data.get("operator", "")).strip()
        if operator not in _VALID_OPERATORS or operator not in available_operators:
            operator = None  # type: ignore[assignment]

        return matched_node_id, operator or None

    except Exception:
        return fallback_node, None


class LLMSelector:
    """Selects the next node AND operator hint by querying the LLM with a tree summary."""

    def __init__(
        self,
        *,
        llm,
        include_code: bool = False,
        max_tree_chars: int = 8000,
    ) -> None:
        self.llm = llm
        self.include_code = include_code
        self.max_tree_chars = max_tree_chars

    def select(
        self,
        tree: SolutionTree,
        budget_used: BudgetUsage,
        *,
        direction: Literal["maximize", "minimize"],
        task_spec: TaskSpec | None = None,
        available_operators: list[str] | None = None,
        **_kwargs: object,
    ) -> tuple[str, str | None]:
        if self.llm is None:
            # Degenerate fallback when no LLM is provided (tests / dry-run).
            best = tree.best_node(direction)
            node_id = best.solution_id if best else (tree.root_id or "")
            return node_id, None

        ops = available_operators or ["improve"]
        tree_text = _render_tree(
            tree, direction,
            max_chars=self.max_tree_chars,
            include_code=self.include_code,
        )

        task_json = "(task spec unavailable)"
        dataset_profile = "(dataset profile unavailable)"
        if task_spec is not None:
            task_json = task_spec.model_dump_json(exclude={"dataset_profile"})
            dataset_profile = task_spec.dataset_profile or "(profile unavailable)"

        prompt = LLM_SELECTOR_PROMPT.format(
            task=task_json,
            dataset_profile=dataset_profile,
            direction=direction,
            tree=tree_text,
            available_operators=", ".join(ops),
        )

        response = self.llm.invoke(prompt)
        if isinstance(response, BaseMessage):
            text = _content_to_text(response.content)
        else:
            text = _content_to_text(response)

        return parse_selector_response(text, tree, direction, ops)
