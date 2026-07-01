from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr

from schemas.shared import Budget


class LLMConfig(BaseModel):
    provider: Literal["openai", "gigachat"]
    model: str
    timeout: int = 120
    # Global LLM sampling temperature. The `improve` operator overrides this to
    # 0.7 via `.bind(temperature=...)` in operator_improve_node; other operators
    # (debug, calibrate, hpo, ensemble) keep this conservative default.
    temperature: float = 0.3
    # Optional secrets / overrides; env vars are the primary source.
    token: SecretStr | None = None
    base_url: str | None = None
    proxy_url: SecretStr | None = None
    # GigaChat-specific
    scope: str | None = "GIGACHAT_API_PERS"
    verify_ssl: bool = False
    profanity_check: bool = False


class OperatorsConfig(BaseModel):
    enable_debug: bool = True
    enable_ensemble: bool = True
    max_debug_streak: int = 3
    # Defaults tuned for code-quality (qualitative survey, 2026-05): aggressive
    # ensembling (period=3, top_n=2, min=2) reliably produces stacking pipelines
    # when paired with beam(k=2). Higher periods / higher minima collapsed the
    # operator into a no-op on a 15-iteration budget.
    ensemble_period: int = 3
    min_for_ensemble: int = 2
    ensemble_top_n: int = 2
    # Phase 2: modular decomposition. Default OFF — modular decomposition makes
    # the LLM scatter changes across 3 modules, most of which stay trivial; a
    # single-file `improve` pass produces deeper transformations.
    enable_modular: bool = False
    module_granularity: str = "coarse"  # "coarse" | "fine"
    # Calibrate operator: post-hoc calibration / target transform after ensemble
    enable_calibrate: bool = True
    # HPO operator: LLM-driven hyperparameter optimisation (edit or search-loop)
    enable_hpo: bool = True
    hpo_period: int = 4  # trigger HPO every N iterations (like ensemble_period)


class SearchConfig(BaseModel):
    # beam(k=2) is the qualitative-survey best default — it keeps two divergent
    # parents alive long enough that the ensemble operator has material to stack.
    policy: Literal["linear", "beam", "tree", "cost_aware", "llm"] = "beam"
    beam_k: int = 2
    ucb_c: float = 1.4142135  # sqrt(2)
    cost_lambda: float = 0.0
    early_stop_no_improve_iters: int | None = None
    # LLM selector options
    llm_selector_include_code: bool = False
    llm_selector_max_tree_chars: int = 8000


class EvaluatorDualConfig(BaseModel):
    K_pending: int = 5
    fast_threshold_percentile: float = 0.5


class MemoryConfig(BaseModel):
    extract_every_n_iter: int = 3
    top_k_per_prompt: int = 5
    last_n_traces_for_extractor: int = 10
    last_n_codes_for_extractor: int = 3
    soft_delete_after_stale_iters: int = 10
    soft_delete_conf_threshold: float = 0.3
    wisdom_path: Path | None = None
    share_to_wisdom: bool = False


class LangfuseConfig(BaseModel):
    enabled: bool = True
    host: str = Field(
        default_factory=lambda: os.environ.get("LANGFUSE_HOST")
        or os.environ.get("LANGFUSE_BASE_URL", "")
    )
    tags: list[str] = Field(default_factory=list)


class BaselineAgentConfig(BaseModel):
    """Knobs for the ReAct baseline-generator agent (see baseline_agent/)."""

    # LangGraph recursion limit for the ReAct loop. One iteration ≈ one
    # think-act-observe cycle; the agent typically converges in 3-8.
    recursion_limit: int = 30
    # Hard cap on tool-call attempts to evaluate a candidate baseline before the
    # agent must commit. Independent of LangGraph recursion limit.
    max_evaluate_attempts: int = 6


class AutoresearchConfig(BaseModel):
    llm: LLMConfig
    budget: Budget
    evaluator: Literal["catboost"] = "catboost"
    evaluator_mode: Literal["fast", "full"] = "full"
    k_folds: int = 5
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])
    feature_flags: dict[str, bool] = Field(default_factory=dict)
    operators: OperatorsConfig = Field(default_factory=OperatorsConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    evaluator_dual: EvaluatorDualConfig = Field(default_factory=EvaluatorDualConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    langfuse: LangfuseConfig = Field(default_factory=LangfuseConfig)
    baseline_agent: BaselineAgentConfig = Field(default_factory=BaselineAgentConfig)
    run_id: str | None = None
    artifact_dir: Path = Path("experiments/results")
    eval_timeout_seconds: float = 300.0
    # Path to baseline .py file; relative paths resolved from project root.
    # Defaults to experiments/baselines/anchor_baseline.py when None.
    baseline_path: Path | None = None


def load_config(path: str | Path) -> AutoresearchConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return AutoresearchConfig.model_validate(raw)
