"""Drive autoresearch runs on a remote `langgraph dev` server via the LangGraph SDK.

The frontend container has no access to the backend code or its artifacts: it
creates a thread, starts a run with a minimal input + config overrides, and
polls the thread state (the full graph state, including the SolutionTree) to
render progress. Candidate code, rationale and the final solution all travel in
the streamed state — there is no shared filesystem.
"""
from __future__ import annotations

import copy
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent

BACKEND_URL = os.environ.get("AUTORESEARCH_BACKEND_URL", "http://localhost:2024")
ASSISTANT_ID = os.environ.get("AUTORESEARCH_ASSISTANT_ID", "autoresearch")

_RUNNING_STATES = ("pending", "running")
_SUCCESS_STATES = ("success",)


def load_default_config() -> dict:
    """Read configs/default.yaml — used by the sidebar to seed default values."""
    cfg_path = ROOT / "configs" / "default.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _client():
    from langgraph_sdk import get_sync_client

    return get_sync_client(url=BACKEND_URL)


def backend_online() -> bool:
    try:
        _client().assistants.get(ASSISTANT_ID)
        return True
    except Exception:
        return False


def _recursion_limit(max_iterations: int) -> int:
    """Each improve iteration is several node hops; give generous headroom."""
    return 25 + max(0, int(max_iterations)) * 15


@dataclass
class RunHandle:
    client: Any
    thread_id: str
    run_id: str
    started_at: float
    _status: str = "pending"
    last_values: dict = field(default_factory=dict)

    def refresh_status(self) -> str:
        try:
            run = self.client.runs.get(self.thread_id, self.run_id)
            self._status = run.get("status", self._status)
        except Exception:
            pass
        return self._status

    @property
    def status(self) -> str:
        return self._status

    def is_running(self) -> bool:
        return self.refresh_status() in _RUNNING_STATES

    def returncode(self) -> int | None:
        """0 = success, 1 = error/timeout/interrupted, None = still running."""
        if self._status in _RUNNING_STATES:
            return None
        return 0 if self._status in _SUCCESS_STATES else 1

    def fetch_values(self) -> dict:
        try:
            state = self.client.threads.get_state(self.thread_id)
            values = state.get("values")
            if values:
                self.last_values = values
        except Exception:
            pass
        return self.last_values


def start_run(
    *,
    dataset_path: str,
    task: str,
    max_iterations: int,
    max_wall_seconds: int,
    llm_model: str,
    config_overrides: dict | None = None,
    baseline_code: str | None = None,
) -> RunHandle:
    client = _client()
    thread = client.threads.create()
    thread_id = thread["thread_id"]

    overrides = copy.deepcopy(config_overrides or {})
    overrides.setdefault("llm", {})["model"] = llm_model
    overrides["budget"] = {
        "max_iterations": int(max_iterations),
        "max_wall_seconds": int(max_wall_seconds),
    }

    configurable = {
        "config_overrides": overrides,
        "run_id": f"ui_{uuid.uuid4().hex[:12]}",
    }

    run = client.runs.create(
        thread_id,
        ASSISTANT_ID,
        input={
            "baseline_code": baseline_code or "",
            "dataset_path": dataset_path,
            "task_description": task,
        },
        config={
            "configurable": configurable,
            "recursion_limit": _recursion_limit(max_iterations),
        },
    )
    return RunHandle(
        client=client,
        thread_id=thread_id,
        run_id=run["run_id"],
        started_at=time.time(),
    )


def stop_run(handle: RunHandle) -> None:
    try:
        handle.client.runs.cancel(handle.thread_id, handle.run_id)
    except Exception:
        pass


def _assemble_solution(sol: dict) -> str:
    """Mirror autoresearch.state.serializer.serialize for a Solution dict."""
    modules = sol.get("modules") or {}
    glue = sol.get("glue_code") or ""
    if not modules:
        return glue
    parts = [glue]
    for name, content in modules.items():
        parts.append(f"# == MODULE: {name} ==\n{content}")
    return "".join(parts)


def final_code_from_values(values: dict) -> str | None:
    """Extract the best solution's code from the streamed graph state."""
    best = values.get("best")
    if isinstance(best, dict) and best.get("code"):
        return best["code"]
    best_solution = values.get("best_solution")
    if isinstance(best_solution, dict):
        code = _assemble_solution(best_solution)
        if code:
            return code
    return None
