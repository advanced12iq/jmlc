from __future__ import annotations

import hashlib
import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _require_all_properties(schema: dict[str, Any]) -> None:
    """Patch a JSON schema so every property is listed in 'required'.

    Azure OpenAI strict mode rejects schemas where fields with Python defaults
    are omitted from 'required'. This makes all properties required at the JSON
    schema level while still allowing Python-side defaults when the key is absent.
    """
    def _fix(obj: dict[str, Any]) -> None:
        if "properties" in obj:
            obj["required"] = list(obj["properties"].keys())
            obj.setdefault("additionalProperties", False)
        for v in obj.get("properties", {}).values():
            if isinstance(v, dict):
                _fix(v)
        for item_schema in obj.get("$defs", {}).values():
            if isinstance(item_schema, dict):
                _fix(item_schema)

    _fix(schema)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AutoresearchInput(BaseModel):
    baseline_code: str


class TaskSpec(BaseModel):
    task_type: Literal[
        "binary_classification",
        "multiclass_classification",
        "regression",
    ]
    metric: Literal["roc_auc", "accuracy", "f1", "rmse", "mae"]
    target_direction: Literal["maximize", "minimize"]
    dataset_id: str | None = None
    n_classes: int | None = None
    feature_count: int | None = None
    notes: str = ""
    target_column: str | None = None
    dataset_profile: str = ""


class Budget(BaseModel):
    max_iterations: int = Field(gt=0)
    max_wall_seconds: float = Field(gt=0)
    max_full_evals: int | None = None  # Phase 3: budget in full-eval units


class BudgetUsage(BaseModel):
    iterations: int = 0
    wall_seconds: float = 0.0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0


class Candidate(BaseModel):
    code: str
    code_hash: str = ""
    parent_hash: str | None = None
    iteration: int = 0

    @model_validator(mode="after")
    def _fill_hash(self) -> Candidate:
        if not self.code_hash:
            object.__setattr__(self, "code_hash", sha256(self.code))
        return self


class OperatorResult(BaseModel):
    new_code: str
    operator_name: Literal["improve", "debug", "ensemble", "calibrate", "hpo"]
    parent_solution_ids: list[str]
    tokens_in: int
    tokens_out: int
    wall_time_s: float
    error: str | None = None
    rationale: str = ""


class Trace(BaseModel):
    iteration: int
    parent_hash: str | None
    child_hash: str
    parent_score: float | None
    child_score: float
    child_score_ci: tuple[float, float]
    delta: float | None
    success: bool
    wall_seconds: float
    llm_tokens: tuple[int, int] = (0, 0)
    operator: str = "improve"
    error_type: str | None = None
    seed: int | None = None
    # Phase 3: tree identity and dual-mode eval tracking
    node_id: str | None = None
    parent_node_id: str | None = None
    eval_mode: Literal["fast", "full"] | None = None
    fast_score: float | None = None
    # Phase 4: knowledge context size injected into this iteration's prompt
    knowledge_hits_in_context: int = 0


# ---------------------------------------------------------------------------
# Phase 4: Knowledge + Wisdom schemas
# ---------------------------------------------------------------------------


class KnowledgeItem(BaseModel):
    model_config = ConfigDict(json_schema_extra=_require_all_properties)

    item_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    kind: Literal["finding", "hypothesis", "failure"]
    statement: str
    supporting_solution_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.4)
    scope: Literal["module", "global"] = "global"
    module_name: str | None = None
    created_at_iteration: int = 0
    last_updated_iteration: int = 0
    times_referenced: int = 0
    soft_deleted: bool = False


class KnowledgeExtractionResult(BaseModel):
    model_config = ConfigDict(json_schema_extra=_require_all_properties)

    new_items: list[KnowledgeItem] = Field(default_factory=list)
    updated_confidences: dict[str, float] = Field(default_factory=dict)
    stale_item_ids: list[str] = Field(default_factory=list)


class WisdomItem(BaseModel):
    item_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    statement: str
    applicable_when: dict = {}  # filter by TaskSpec fields
    supporting_run_ids: list[str] = []
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class AutoresearchOutput(BaseModel):
    best_code: str
    best_score: float
    best_score_ci: tuple[float, float]
    task_spec: TaskSpec
    traces: list[Trace]
    budget_used: BudgetUsage
