"""Interactive SolutionTree visualization using streamlit-agraph."""
from __future__ import annotations

import streamlit as st

from frontend.state_loader import TreeSnapshot

try:
    from streamlit_agraph import Config, Edge, Node, agraph
    _AGRAPH_AVAILABLE = True
except ImportError:
    _AGRAPH_AVAILABLE = False


def _score_to_color(score: float | None, best: float | None, min_score: float | None) -> str:
    """Linear interpolation: low score → warm orange, high score → teal/green."""
    if score is None or best is None:
        return "#aaaaaa"
    lo = min_score if min_score is not None else score
    hi = best
    if hi == lo:
        t = 1.0
    else:
        t = max(0.0, min(1.0, (score - lo) / (hi - lo)))
    # orange (#f4a261) → teal (#2a9d8f)
    r = int(244 + t * (42 - 244))
    g = int(162 + t * (157 - 162))
    b = int(97 + t * (143 - 97))
    return f"#{r:02x}{g:02x}{b:02x}"


def render_tree(snap: TreeSnapshot) -> str | None:
    """Render the SolutionTree with streamlit-agraph. Returns selected node_id or None."""
    if not _AGRAPH_AVAILABLE:
        st.warning(
            "Пакет streamlit-agraph не установлен. "
            "Запустите: `pip install streamlit-agraph`"
        )
        _render_text_fallback(snap)
        return None

    if snap.root_id is None:
        st.caption("Дерево появится после первой итерации.")
        return None

    # Compute score range for color mapping
    full_scores = [
        n.score for n in snap.nodes.values()
        if n.eval_mode != "fast" and n.score is not None
    ]
    min_score = min(full_scores) if full_scores else None

    nodes = []
    edges = []

    for node_id, node in snap.nodes.items():
        is_baseline = node_id == snap.baseline_id
        is_best = node_id == snap.best_node_id

        if is_baseline:
            color = "#f9c74f"  # gold
            label = "baseline"
            size = 22
        else:
            color = _score_to_color(node.score, snap.best_score, min_score)
            score_str = f"{node.score:.3f}" if node.score is not None else "?"
            label = f"i{node.iteration}\n{score_str}"
            size = 20 if is_best else 16

        # Failed nodes get reddish tint
        if not node.success and not is_baseline:
            color = "#e63946"

        node_cfg = {
            "id": node_id,
            "label": label,
            "color": color,
            "size": size,
            "shape": "dot",
        }
        if is_best:
            node_cfg["font"] = {"bold": True}

        nodes.append(Node(**node_cfg))

        if node.parent_id is not None:
            edges.append(Edge(source=node.parent_id, target=node_id))

    config = Config(
        width=700,
        height=500,
        directed=True,
        hierarchical=True,
        physics=False,
        nodeHighlightBehavior=True,
    )

    selected = agraph(nodes=nodes, edges=edges, config=config)

    # agraph returns the clicked node id or None
    if selected:
        return selected
    return None


def _render_text_fallback(snap: TreeSnapshot) -> None:
    """Simple text fallback when streamlit-agraph is unavailable."""
    if not snap.nodes:
        return
    lines = []
    for node_id, node in snap.nodes.items():
        score_str = f"{node.score:.4f}" if node.score is not None else "?"
        marker = " ★" if node_id == snap.best_node_id else ""
        prefix = "baseline" if node_id == snap.baseline_id else f"iter {node.iteration:>2}"
        lines.append(f"{prefix:<8} | {node.operator:<8} | score={score_str}{marker} | id={node_id[:8]}")
    st.code("\n".join(lines), language=None)
