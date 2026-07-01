"""Autoresearch Streamlit UI (remote backend).

Drives a `langgraph dev` backend over HTTP via the LangGraph SDK and renders the
solution tree from the streamed graph state. Launch: streamlit run frontend/app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.components.node_details import render_node_details
from frontend.components.progress import render_progress
from frontend.components.sidebar import render_sidebar
from frontend.components.tree_view import render_tree
from frontend.runner import (
    BACKEND_URL,
    RunHandle,
    backend_online,
    final_code_from_values,
    start_run,
    stop_run,
)
from frontend.state_loader import TreeSnapshot, snapshot_from_state

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Autoresearch",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    "<style>#MainMenu, footer, header {visibility: hidden;}</style>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults: dict = {
        "handle": None,
        "snap": TreeSnapshot(),
        "selected_node_id": None,
        "final_code": None,
        "finalized": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()

handle: RunHandle | None = st.session_state["handle"]
snap: TreeSnapshot = st.session_state["snap"]

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
is_running = handle is not None and handle.is_running()
sidebar_state = render_sidebar(is_running=is_running)

st.sidebar.markdown("---")
if backend_online():
    st.sidebar.caption(f"Backend: ок ({BACKEND_URL})")
else:
    st.sidebar.caption(f"Backend: недоступен ({BACKEND_URL})")

col_start, col_stop = st.sidebar.columns(2)
with col_start:
    start_clicked = st.button(
        "▶ Старт",
        disabled=is_running or not sidebar_state.dataset_path or not sidebar_state.task.strip(),
        use_container_width=True,
    )
with col_stop:
    stop_clicked = st.button(
        "■ Стоп",
        disabled=not is_running,
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# Handle button clicks
# ---------------------------------------------------------------------------
if start_clicked and not is_running:
    st.session_state["snap"] = TreeSnapshot()
    st.session_state["selected_node_id"] = None
    st.session_state["final_code"] = None
    st.session_state["finalized"] = False

    new_handle = start_run(
        dataset_path=sidebar_state.dataset_path,
        task=sidebar_state.task.strip(),
        max_iterations=sidebar_state.max_iterations,
        max_wall_seconds=sidebar_state.max_wall_seconds,
        llm_model=sidebar_state.llm_model,
        config_overrides=sidebar_state.advanced,
        baseline_code=sidebar_state.baseline_code,
    )
    st.session_state["handle"] = new_handle
    handle = new_handle
    is_running = True
    st.rerun()

if stop_clicked and handle is not None:
    stop_run(handle)
    st.session_state["handle"] = handle
    st.rerun()

# ---------------------------------------------------------------------------
# On completion, pull the final state once so the page renders the final tree.
# ---------------------------------------------------------------------------
if handle is not None and not is_running and not st.session_state["finalized"]:
    values = handle.fetch_values()
    if values:
        st.session_state["snap"] = snapshot_from_state(values)
        snap = st.session_state["snap"]
        final = final_code_from_values(values)
        if final:
            st.session_state["final_code"] = final
    st.session_state["finalized"] = True

# ---------------------------------------------------------------------------
# Progress section
# ---------------------------------------------------------------------------
render_progress(snap, handle, sidebar_state.max_iterations)

st.divider()

# ---------------------------------------------------------------------------
# Tree + node details
# ---------------------------------------------------------------------------
st.markdown("#### Дерево решений")
sel = render_tree(snap)
if sel:
    st.session_state["selected_node_id"] = sel

st.markdown("#### Детали узла")
selected_id: str | None = st.session_state.get("selected_node_id")
selected_node = snap.nodes.get(selected_id) if selected_id else None
if snap.nodes:
    render_node_details(selected_node, snap)
else:
    st.caption("Запустите пайплайн, чтобы увидеть детали.")

# ---------------------------------------------------------------------------
# Completed run: show final.py
# ---------------------------------------------------------------------------
if handle is not None and not is_running:
    rc = handle.returncode()
    if rc == 0:
        st.success("Пайплайн завершён.")
        final_code = st.session_state.get("final_code")
        if final_code:
            with st.expander("final.py — лучшее решение", expanded=False):
                st.code(final_code, language="python")
                st.download_button(
                    "Скачать final.py",
                    data=final_code,
                    file_name="final.py",
                    mime="text/x-python",
                )
    elif rc is not None:
        st.error(f"Пайплайн завершился с ошибкой (статус: {handle.status}).")

# ---------------------------------------------------------------------------
# Auto-refresh while running
# ---------------------------------------------------------------------------
if handle is not None and is_running:
    values = handle.fetch_values()
    if values:
        st.session_state["snap"] = snapshot_from_state(values)
        final = final_code_from_values(values)
        if final:
            st.session_state["final_code"] = final

    time.sleep(1.0)
    st.rerun()
