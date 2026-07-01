"""Progress block: iteration counter, score chart, event feed."""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from frontend.state_loader import TreeSnapshot


def render_progress(
    snap: TreeSnapshot,
    handle,  # RunHandle | None
    max_iter: int,
) -> None:
    is_running = handle is not None and handle.is_running()
    rc = handle.returncode() if handle is not None else None

    # --- Status row ---
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Итерация", f"{snap.iterations_seen} / {max_iter}")
    with c2:
        score_str = f"{snap.best_score:.4f}" if snap.best_score is not None else "—"
        st.metric("Лучший скор", score_str)
    with c3:
        if handle is None:
            st.markdown("*Ожидание запуска*")
        elif is_running:
            elapsed = int(time.time() - handle.started_at)
            last_op = _last_operator(snap)
            st.markdown(f":green[● работает]  `{last_op}` · {elapsed}с")
        elif rc == 0:
            st.markdown(":blue[● завершён]")
        else:
            st.markdown(f":red[● ошибка (exit {rc})]")

    # --- Progress bar ---
    progress_val = min(snap.iterations_seen / max_iter, 1.0) if max_iter > 0 else 0.0
    st.progress(progress_val)

    # --- Empty state while baseline is being prepared ---
    has_baseline = snap.baseline_id is not None
    if snap.iterations_seen == 0 and is_running and not has_baseline:
        st.info("Baseline-агент готовит начальное решение… (30–90 секунд)")
        return

    if snap.iterations_seen == 0 and not has_baseline:
        return

    # --- Score chart + event feed ---
    col_chart, col_feed = st.columns(2)

    with col_chart:
        score_data = _build_score_df(snap)
        if not score_data.empty:
            st.line_chart(score_data, x="iteration", y="best_score", height=200)

    with col_feed:
        log = snap.event_log[-10:]
        if log:
            st.code("\n".join(log), language=None)
        else:
            st.caption("Нет событий")


def _last_operator(snap: TreeSnapshot) -> str:
    if not snap.event_log:
        return "—"
    last = snap.event_log[-1]
    # format: "iter  2 · improve   · Δ=..."
    parts = last.split("*") if "*" in last else last.split("·")
    if len(parts) >= 2:
        return parts[1].strip()
    return "—"


def _build_score_df(snap: TreeSnapshot) -> pd.DataFrame:
    """Build a DataFrame with best_score_so_far per iteration (cummax over full-eval nodes)."""
    rows: list[tuple[int, float]] = []
    for node in snap.nodes.values():
        if node.eval_mode != "fast" and node.score is not None:
            rows.append((node.iteration, node.score))
    if not rows:
        return pd.DataFrame()

    rows_sorted = sorted(rows, key=lambda x: x[0])
    best = float("-inf")
    result = []
    for it, sc in rows_sorted:
        best = max(best, sc)
        result.append({"iteration": it, "best_score": best})

    return pd.DataFrame(result)
