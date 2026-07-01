"""Build an LLM Runnable via the shared `autoresearch.llm.factory.create_llm` wrapper.

Adds the Langfuse callback (if enabled) so every invocation is traced
under the run's root.
"""

from __future__ import annotations

import os
from typing import Any

from langchain_core.runnables import Runnable

from autoresearch.config import AutoresearchConfig
from autoresearch.llm.factory import build_provider_config, create_llm


def _build_app_config_shim(llm_cfg) -> Any:
    """Adapter: `autoresearch.llm.factory.build_provider_config` expects an object with `.llm`.

    We expose `LLMConfig` directly under `.llm`.
    """

    class _AppCfg:
        def __init__(self, inner):
            self.llm = inner

    return _AppCfg(llm_cfg)


def build_llm(config: AutoresearchConfig, langfuse_handler=None) -> Runnable:
    """Return a bare LLM Runnable.

    NOTE: we deliberately do NOT pre-bind callbacks via `.with_config`. In
    LangGraph, callbacks must be passed at the OUTER `graph.invoke(config=...)`
    so the runtime propagates them as parent context — that way every LLM call
    inside the graph becomes a child span of a single root trace per run.

    Pre-binding at the LLM level causes each invoke to start its own root
    trace, which is what we want to avoid. The `langfuse_handler` arg is
    accepted for backward compatibility but ignored.
    """
    _ = langfuse_handler  # intentionally unused; see docstring
    app_cfg_shim = _build_app_config_shim(config.llm)
    provider_config = build_provider_config(app_cfg_shim)

    return create_llm({
        "configurable": {
            "provider": config.llm.provider,
            "model": config.llm.model,
            "timeout": config.llm.timeout,
            "temperature": config.llm.temperature,
            "provider_config": provider_config,
        }
    })


def env_has_provider_credentials(config: AutoresearchConfig) -> bool:
    """Cheap precheck for tests / demo scripts."""
    if config.llm.provider == "openai":
        return bool(os.environ.get("OPENAI_API_KEY"))
    if config.llm.provider == "gigachat":
        return bool(os.environ.get("GIGACHAT_API_TOKEN"))
    return False
