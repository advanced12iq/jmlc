"""Reconstruct a render-friendly TreeSnapshot from the streamed graph state.

The backend runs entirely server-side; the frontend receives the full graph
state (including the serialized SolutionTree) over HTTP via the LangGraph SDK and
rebuilds a read-only view here. No filesystem / checkpoint access.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Node:
    node_id: str
    parent_id: str | None
    score: float | None
    delta: float | None
    operator: str
    eval_mode: str | None  # "fast" | "full" | "discarded" | None
    rationale: str
    code_hash: str
    iteration: int
    success: bool
    code: str = ""


@dataclass
class TreeSnapshot:
    nodes: dict[str, Node] = field(default_factory=dict)
    children: dict[str, list[str]] = field(default_factory=dict)
    root_id: str | None = None
    baseline_id: str | None = None
    best_node_id: str | None = None
    best_score: float | None = None
    iterations_seen: int = 0
    next_iter_index: int = 1
    event_log: list[str] = field(default_factory=list)


def _assemble_code(sol: dict) -> str:
    """Mirror autoresearch.state.serializer.serialize for a Solution dict."""
    modules = sol.get("modules") or {}
    glue = sol.get("glue_code") or ""
    if not modules:
        return glue
    parts = [glue]
    for name, content in modules.items():
        parts.append(f"# == MODULE: {name} ==\n{content}")
    return "".join(parts)


def snapshot_from_state(values: dict[str, Any]) -> TreeSnapshot:
    """Build a TreeSnapshot from the graph state `values` dict."""
    snap = TreeSnapshot()
    tree = values.get("tree")
    if not isinstance(tree, dict) or not tree.get("nodes"):
        return snap

    nodes: dict = tree.get("nodes", {})
    children: dict = tree.get("children", {})
    eval_status: dict = tree.get("eval_status", {})
    order: list = tree.get("insertion_order") or list(nodes.keys())
    root_id = tree.get("root_id")
    index_of = {sid: i for i, sid in enumerate(order)}

    for sid, sol in nodes.items():
        is_root = sid == root_id
        score = sol.get("score")
        snap.nodes[sid] = Node(
            node_id=sid,
            parent_id=sol.get("parent_id"),
            score=score,
            delta=None,  # filled below
            operator=sol.get("operator_used") or ("baseline" if is_root else ""),
            eval_mode=eval_status.get(sid),
            rationale=sol.get("rationale") or "",
            code_hash=sid,
            iteration=0 if is_root else index_of.get(sid, 0),
            success=score is not None,
            code=_assemble_code(sol),
        )

    snap.children = {k: list(v) for k, v in children.items()}
    snap.root_id = root_id
    snap.baseline_id = root_id

    # Deltas vs parent.
    for node in snap.nodes.values():
        parent = snap.nodes.get(node.parent_id) if node.parent_id else None
        if parent and parent.score is not None and node.score is not None:
            node.delta = node.score - parent.score

    # Best = highest-scoring full-eval node (fallback to state's best_score).
    full = [
        (sid, n.score)
        for sid, n in snap.nodes.items()
        if n.eval_mode == "full" and n.score is not None
    ]
    if full:
        bid, bsc = max(full, key=lambda x: x[1])
        snap.best_node_id, snap.best_score = bid, bsc
    else:
        bs = values.get("best_score")
        snap.best_score = bs if isinstance(bs, (int, float)) else None

    snap.iterations_seen = sum(1 for sid in snap.nodes if sid != root_id)
    snap.next_iter_index = snap.iterations_seen + 1

    for tr in values.get("traces") or []:
        if not isinstance(tr, dict):
            continue
        op = tr.get("operator", "")
        d = tr.get("delta")
        d_str = f"{d:+.4f}" if isinstance(d, (int, float)) else "?"
        it = tr.get("iteration", "?")
        snap.event_log.append(f"iter {it:>2} · {op:<8} · d={d_str}")

    return snap


def compute_diff(parent_code: str, child_code: str) -> str:
    lines_a = parent_code.splitlines(keepends=True)
    lines_b = child_code.splitlines(keepends=True)
    diff = difflib.unified_diff(lines_a, lines_b, fromfile="parent.py", tofile="candidate.py")
    return "".join(diff)
