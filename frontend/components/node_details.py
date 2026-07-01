"""Node detail panel: score, rationale, diff, code (all from streamed state)."""
from __future__ import annotations

import streamlit as st

from frontend.state_loader import Node, TreeSnapshot, compute_diff


def render_node_details(node: Node | None, snap: TreeSnapshot) -> None:
    if node is None:
        st.caption("Нажмите на узел дерева, чтобы увидеть детали.")
        return

    is_best = node.node_id == snap.best_node_id
    best_mark = " ★" if is_best else ""
    st.subheader(f"Узел `{node.node_id[:8]}`{best_mark} · iter {node.iteration}")

    # Metrics row
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        score_str = f"{node.score:.4f}" if node.score is not None else "—"
        st.metric("Скор", score_str)
    with mc2:
        delta_str = f"{node.delta:+.4f}" if node.delta is not None else "—"
        st.metric("Δ к родителю", delta_str)
    with mc3:
        mode_label = node.eval_mode or "—"
        success_label = "✓" if node.success else "✗"
        st.markdown(f"**Оператор:** `{node.operator}`  \n**Режим:** `{mode_label}` {success_label}")

    # Rationale
    with st.expander("Обоснование", expanded=bool(node.rationale)):
        if node.rationale:
            st.markdown(node.rationale)
        else:
            st.caption("Обоснование недоступно.")

    # Diff vs parent
    if node.parent_id is not None:
        parent_node = snap.nodes.get(node.parent_id)
        with st.expander("Изменения от родителя"):
            if parent_node is not None and (parent_node.code or node.code):
                diff_text = compute_diff(parent_node.code, node.code)
                if diff_text.strip():
                    st.code(diff_text, language="diff")
                else:
                    st.caption("Изменений нет (код совпадает с родителем).")
            else:
                st.caption("Код родителя недоступен.")

    # Full candidate code
    with st.expander("Код кандидата"):
        if node.code:
            st.code(node.code, language="python")
            st.download_button(
                label="Скачать .py",
                data=node.code,
                file_name=f"candidate_{node.node_id[:8]}.py",
                mime="text/x-python",
            )
        else:
            st.caption("Код недоступен.")
