"""Sidebar: dataset selector, task input, config, run controls."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from frontend.runner import load_default_config

ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "datasets"
UPLOADS_DIR = DATASETS_DIR / "uploads"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB


@dataclass
class SidebarState:
    dataset_path: str | None
    task: str
    max_iterations: int
    max_wall_seconds: int
    llm_model: str
    advanced: dict
    baseline_code: str | None


def scan_datasets() -> list[tuple[str, str]]:
    """Return list of (label, path_str) for datasets in datasets/."""
    result = []
    if not DATASETS_DIR.exists():
        return result
    for subdir in sorted(DATASETS_DIR.iterdir()):
        if subdir.name == "uploads" or not subdir.is_dir():
            continue
        for ext in ("*.csv", "*.parquet"):
            files = list(subdir.glob(ext))
            if files:
                f = files[0]
                result.append((f"{subdir.name}/{f.name}", str(f.resolve())))
                break
    return result


def _sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", name)


def _default_config() -> dict:
    if "_default_cfg" not in st.session_state:
        st.session_state["_default_cfg"] = load_default_config()
    return st.session_state["_default_cfg"]


def _cfg(cfg: dict, section: str, field: str, fallback: Any = None) -> Any:
    value = cfg.get(section, {})
    if isinstance(value, dict):
        return value.get(field, fallback)
    return fallback


def _select(label: str, options: list[str], value: str, key: str) -> str:
    index = options.index(value) if value in options else 0
    return st.selectbox(label, options, index=index, key=key)


def _int_input(
    label: str,
    value: Any,
    key: str,
    min_value: int | None = None,
    max_value: int | None = None,
    step: int = 1,
) -> int:
    kwargs: dict[str, Any] = {"value": int(value), "step": step, "key": key}
    if min_value is not None:
        kwargs["min_value"] = min_value
    if max_value is not None:
        kwargs["max_value"] = max_value
    return int(st.number_input(label, **kwargs))


def _float_input(
    label: str,
    value: Any,
    key: str,
    min_value: float | None = None,
    max_value: float | None = None,
    step: float = 0.1,
    format: str | None = None,
) -> float:
    kwargs: dict[str, Any] = {"value": float(value), "step": step, "key": key}
    if min_value is not None:
        kwargs["min_value"] = min_value
    if max_value is not None:
        kwargs["max_value"] = max_value
    if format is not None:
        kwargs["format"] = format
    return float(st.number_input(label, **kwargs))


def _render_baseline_input() -> str | None:
    baseline_code: str | None = None
    with st.sidebar.expander("Свой baseline (опционально)"):
        source = st.radio(
            "Источник",
            ["Файл", "Текст"],
            horizontal=True,
            key="baseline_source",
        )
        if source == "Файл":
            uploaded = st.file_uploader(".py", type=["py"], key="baseline_file")
            if uploaded is not None:
                baseline_code = uploaded.getvalue().decode("utf-8")
        else:
            text = st.text_area("Код baseline.py", height=200, key="baseline_text")
            baseline_code = text or None
    return baseline_code


def _render_advanced() -> dict:
    defaults = _default_config()

    with st.sidebar.expander("Расширенные настройки"):
        st.markdown("**LLM**")
        llm = {
            "provider": _select(
                "provider",
                ["openai", "gigachat"],
                _cfg(defaults, "llm", "provider", "openai"),
                "adv_llm_provider",
            ),
            "timeout": _int_input(
                "timeout",
                _cfg(defaults, "llm", "timeout", 120),
                "adv_llm_timeout",
                min_value=1,
            ),
            "temperature": _float_input(
                "temperature",
                _cfg(defaults, "llm", "temperature", 0.3),
                "adv_llm_temperature",
                min_value=0.0,
                max_value=2.0,
                step=0.1,
                format="%.2f",
            ),
        }

        st.markdown("**Evaluator**")
        evaluator = _select("evaluator", ["catboost"], defaults.get("evaluator", "catboost"), "adv_evaluator")
        evaluator_mode = _select(
            "evaluator_mode",
            ["fast", "full"],
            defaults.get("evaluator_mode", "full"),
            "adv_evaluator_mode",
        )
        k_folds = _int_input("k_folds", defaults.get("k_folds", 5), "adv_k_folds", min_value=2, max_value=20)
        eval_timeout_seconds = _int_input(
            "eval_timeout_seconds",
            defaults.get("eval_timeout_seconds", 300),
            "adv_eval_timeout_seconds",
            min_value=1,
        )

        st.markdown("**Operators**")
        operators_defaults = defaults.get("operators", {})
        operators = {
            "enable_debug": st.checkbox(
                "enable_debug",
                value=bool(operators_defaults.get("enable_debug", True)),
                key="adv_operators_enable_debug",
            ),
            "enable_ensemble": st.checkbox(
                "enable_ensemble",
                value=bool(operators_defaults.get("enable_ensemble", True)),
                key="adv_operators_enable_ensemble",
            ),
            "enable_calibrate": st.checkbox(
                "enable_calibrate",
                value=bool(operators_defaults.get("enable_calibrate", True)),
                key="adv_operators_enable_calibrate",
            ),
            "enable_modular": st.checkbox(
                "enable_modular",
                value=bool(operators_defaults.get("enable_modular", False)),
                key="adv_operators_enable_modular",
            ),
            "enable_hpo": st.checkbox(
                "enable_hpo",
                value=bool(operators_defaults.get("enable_hpo", False)),
                key="adv_operators_enable_hpo",
            ),
            "ensemble_period": _int_input(
                "ensemble_period",
                operators_defaults.get("ensemble_period", 3),
                "adv_operators_ensemble_period",
                min_value=1,
            ),
            "min_for_ensemble": _int_input(
                "min_for_ensemble",
                operators_defaults.get("min_for_ensemble", 2),
                "adv_operators_min_for_ensemble",
                min_value=1,
            ),
            "ensemble_top_n": _int_input(
                "ensemble_top_n",
                operators_defaults.get("ensemble_top_n", 2),
                "adv_operators_ensemble_top_n",
                min_value=1,
            ),
            "max_debug_streak": _int_input(
                "max_debug_streak",
                operators_defaults.get("max_debug_streak", 3),
                "adv_operators_max_debug_streak",
                min_value=0,
            ),
            "hpo_period": _int_input(
                "hpo_period",
                operators_defaults.get("hpo_period", 4),
                "adv_operators_hpo_period",
                min_value=1,
            ),
            "module_granularity": _select(
                "module_granularity",
                ["coarse", "fine"],
                operators_defaults.get("module_granularity", "coarse"),
                "adv_operators_module_granularity",
            ),
        }

        st.markdown("**Search**")
        search_defaults = defaults.get("search", {})
        early_stop_default = search_defaults.get("early_stop_no_improve_iters") or 0
        early_stop_value = _int_input(
            "early_stop_no_improve_iters",
            early_stop_default,
            "adv_search_early_stop_no_improve_iters",
            min_value=0,
        )
        search = {
            "policy": _select(
                "policy",
                ["linear", "beam", "tree", "cost_aware", "llm"],
                search_defaults.get("policy", "beam"),
                "adv_search_policy",
            ),
            "beam_k": _int_input("beam_k", search_defaults.get("beam_k", 2), "adv_search_beam_k", min_value=1),
            "ucb_c": _float_input(
                "ucb_c",
                search_defaults.get("ucb_c", 1.4142135),
                "adv_search_ucb_c",
                min_value=0.0,
                step=0.01,
                format="%.6f",
            ),
            "cost_lambda": _float_input(
                "cost_lambda",
                search_defaults.get("cost_lambda", 0.0),
                "adv_search_cost_lambda",
                min_value=0.0,
                step=0.01,
                format="%.6f",
            ),
            "early_stop_no_improve_iters": early_stop_value or None,
        }

        st.markdown("**Evaluator dual**")
        evaluator_dual_defaults = defaults.get("evaluator_dual", {})
        evaluator_dual = {
            "K_pending": _int_input(
                "K_pending",
                evaluator_dual_defaults.get("K_pending", 5),
                "adv_evaluator_dual_K_pending",
                min_value=1,
            ),
            "fast_threshold_percentile": _float_input(
                "fast_threshold_percentile",
                evaluator_dual_defaults.get("fast_threshold_percentile", 0.5),
                "adv_evaluator_dual_fast_threshold_percentile",
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                format="%.2f",
            ),
        }

        st.markdown("**Memory**")
        memory_defaults = defaults.get("memory", {})
        wisdom_path = st.text_input(
            "wisdom_path",
            value=memory_defaults.get("wisdom_path") or "",
            key="adv_memory_wisdom_path",
        )
        memory = {
            "extract_every_n_iter": _int_input(
                "extract_every_n_iter",
                memory_defaults.get("extract_every_n_iter", 3),
                "adv_memory_extract_every_n_iter",
                min_value=1,
            ),
            "top_k_per_prompt": _int_input(
                "top_k_per_prompt",
                memory_defaults.get("top_k_per_prompt", 5),
                "adv_memory_top_k_per_prompt",
                min_value=1,
            ),
            "last_n_traces_for_extractor": _int_input(
                "last_n_traces_for_extractor",
                memory_defaults.get("last_n_traces_for_extractor", 10),
                "adv_memory_last_n_traces_for_extractor",
                min_value=1,
            ),
            "last_n_codes_for_extractor": _int_input(
                "last_n_codes_for_extractor",
                memory_defaults.get("last_n_codes_for_extractor", 3),
                "adv_memory_last_n_codes_for_extractor",
                min_value=1,
            ),
            "soft_delete_after_stale_iters": _int_input(
                "soft_delete_after_stale_iters",
                memory_defaults.get("soft_delete_after_stale_iters", 10),
                "adv_memory_soft_delete_after_stale_iters",
                min_value=1,
            ),
            "soft_delete_conf_threshold": _float_input(
                "soft_delete_conf_threshold",
                memory_defaults.get("soft_delete_conf_threshold", 0.3),
                "adv_memory_soft_delete_conf_threshold",
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                format="%.2f",
            ),
            "share_to_wisdom": st.checkbox(
                "share_to_wisdom",
                value=bool(memory_defaults.get("share_to_wisdom", False)),
                key="adv_memory_share_to_wisdom",
            ),
            "wisdom_path": wisdom_path or None,
        }

        st.markdown("**Feature flags**")
        feature_defaults = defaults.get("feature_flags", {})
        feature_flags = {
            name: st.checkbox(
                name,
                value=bool(feature_defaults.get(name, default)),
                key=f"adv_feature_flags_{name}",
            )
            for name, default in {
                "use_fast_proxy": False,
                "use_dual_mode": False,
                "use_knowledge": False,
                "use_wisdom": False,
                "use_sibling_history": True,
                "use_hpo": False,
            }.items()
        }

        st.markdown("**Langfuse**")
        langfuse_defaults = defaults.get("langfuse", {})
        langfuse = {
            "enabled": st.checkbox(
                "enabled",
                value=bool(langfuse_defaults.get("enabled", False)),
                key="adv_langfuse_enabled",
            )
        }

        st.markdown("**Baseline agent**")
        baseline_agent_defaults = defaults.get("baseline_agent", {})
        baseline_agent = {
            "recursion_limit": _int_input(
                "recursion_limit",
                baseline_agent_defaults.get("recursion_limit", 30),
                "adv_baseline_agent_recursion_limit",
                min_value=1,
            ),
            "max_evaluate_attempts": _int_input(
                "max_evaluate_attempts",
                baseline_agent_defaults.get("max_evaluate_attempts", 6),
                "adv_baseline_agent_max_evaluate_attempts",
                min_value=1,
            ),
        }

    return {
        "llm": llm,
        "evaluator": evaluator,
        "evaluator_mode": evaluator_mode,
        "k_folds": k_folds,
        "eval_timeout_seconds": eval_timeout_seconds,
        "operators": operators,
        "search": search,
        "evaluator_dual": evaluator_dual,
        "memory": memory,
        "feature_flags": feature_flags,
        "langfuse": langfuse,
        "baseline_agent": baseline_agent,
    }


def render_sidebar(is_running: bool = False) -> SidebarState:
    st.sidebar.markdown("### Датасет")
    ds_mode = st.sidebar.radio(
        "Источник",
        ["Встроенный", "Загрузить"],
        key="ds_mode",
        horizontal=True,
    )

    dataset_path: str | None = None

    if ds_mode == "Встроенный":
        datasets = scan_datasets()
        if datasets:
            labels = [label for label, _ in datasets]
            idx = st.sidebar.selectbox(
                "Датасет",
                range(len(labels)),
                format_func=lambda i: labels[i],
                key="ds_builtin",
            )
            dataset_path = datasets[idx][1]
        else:
            st.sidebar.warning("Нет датасетов в datasets/")

    else:
        uploaded = st.sidebar.file_uploader(
            "CSV / Parquet",
            type=["csv", "parquet"],
            key="ds_upload",
        )
        if uploaded is not None:
            if uploaded.size > MAX_UPLOAD_BYTES:
                st.sidebar.error("Файл слишком большой (> 200 MB)")
            else:
                safe_name = _sanitize(uploaded.name)
                ext = Path(uploaded.name).suffix
                upload_dir = UPLOADS_DIR / safe_name.replace(ext, "")
                upload_dir.mkdir(parents=True, exist_ok=True)
                dest = upload_dir / f"data{ext}"
                dest.write_bytes(uploaded.getbuffer())
                dataset_path = str(dest.resolve())
                st.sidebar.success(f"Сохранён: {dest.name}")

    st.sidebar.markdown("### Задача")
    task = st.sidebar.text_area(
        "Описание задачи",
        placeholder='Например: "Предсказать столбец Outcome. Бинарная классификация."',
        height=80,
        key="task",
    )

    st.sidebar.markdown("### Параметры")
    max_iter = st.sidebar.number_input(
        "max_iterations",
        min_value=1,
        max_value=50,
        value=3,
        step=1,
        key="max_iter",
    )
    max_wall = st.sidebar.number_input(
        "max_wall_seconds",
        min_value=60,
        max_value=7200,
        value=600,
        step=60,
        key="max_wall",
    )
    llm_model = st.sidebar.text_input(
        "LLM model",
        value="openai/gpt-4o-mini",
        key="llm_model",
    )

    baseline_code = _render_baseline_input()
    advanced = _render_advanced()

    st.sidebar.markdown("---")
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        st.sidebar.caption("API-ключ: ок")
    else:
        st.sidebar.caption("API-ключ: не найден, добавьте в .env")

    return SidebarState(
        dataset_path=dataset_path,
        task=task,
        max_iterations=int(max_iter),
        max_wall_seconds=int(max_wall),
        llm_model=llm_model,
        advanced=advanced,
        baseline_code=baseline_code,
    )
