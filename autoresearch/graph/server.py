"""LangGraph-dev server entrypoint.

`langgraph.json` points at `make_graph`, which the langgraph-api server calls
per run. It loads the base YAML config, applies per-run overrides from the
RemoteGraph client's `config["configurable"]`, builds a RunContext, and returns
the compiled graph.

Key differences from the CLI builder (`build_autoresearch_subgraph`):
- compiled WITHOUT a checkpointer — the langgraph platform provides persistence;
- candidate execution routes to the sandbox service via `AUTORESEARCH_SANDBOX_URL`
  (see `autoresearch.evaluator.factory`);
- the remote frontend sends a minimal input, so the `init` node seeds defaults.

Recognised `configurable` keys: `llm_model`, `max_iterations`,
`max_wall_seconds`, `k_folds`, `feature_flags` (dict), `run_id`.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig

from autoresearch.config import AutoresearchConfig, load_config
from autoresearch.graph.build import assemble_graph, build_context

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _deep_merge(base: dict, overrides: dict) -> dict:
    result = dict(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _config_path() -> Path:
    env = os.environ.get("AUTORESEARCH_CONFIG_PATH")
    if env:
        return Path(env)
    return _REPO_ROOT / "configs" / "default.yaml"


def _output_dir() -> Path:
    return Path(os.environ.get("AUTORESEARCH_OUTPUT_DIR", str(_REPO_ROOT / "outputs" / "improve_artifacts")))


def _apply_overrides(cfg: AutoresearchConfig, c: dict[str, Any]) -> AutoresearchConfig:
    updates: dict[str, Any] = {}

    llm_model = c.get("llm_model")
    if llm_model:
        updates["llm"] = cfg.llm.model_copy(update={"model": llm_model})

    budget_updates: dict[str, Any] = {}
    if c.get("max_iterations") is not None:
        budget_updates["max_iterations"] = int(c["max_iterations"])
    if c.get("max_wall_seconds") is not None:
        budget_updates["max_wall_seconds"] = float(c["max_wall_seconds"])
    if budget_updates:
        updates["budget"] = cfg.budget.model_copy(update=budget_updates)

    if c.get("k_folds") is not None:
        updates["k_folds"] = int(c["k_folds"])

    ff = c.get("feature_flags")
    if isinstance(ff, dict):
        updates["feature_flags"] = {**cfg.feature_flags, **ff}

    return cfg.model_copy(update=updates) if updates else cfg


def make_graph(config: RunnableConfig | None = None):
    """Build and compile the autoresearch graph for a single langgraph run."""
    configurable: dict[str, Any] = dict((config or {}).get("configurable") or {})

    cfg = load_config(_config_path())

    # Full structured overrides from the frontend sidebar (deep-merged + revalidated).
    raw_overrides = configurable.get("config_overrides")
    if isinstance(raw_overrides, dict) and raw_overrides:
        merged = _deep_merge(cfg.model_dump(mode="python"), raw_overrides)
        cfg = AutoresearchConfig.model_validate(merged)

    # Targeted convenience keys (win over config_overrides if both present).
    cfg = _apply_overrides(cfg, configurable)
    cfg = cfg.model_copy(
        update={
            "artifact_dir": _output_dir(),
            "run_id": configurable.get("run_id") or f"run_{uuid.uuid4().hex[:12]}",
        }
    )

    ctx = build_context(cfg)
    return assemble_graph(ctx).compile()
