"""Unit tests for the heuristic controller route function."""

from __future__ import annotations

import pytest

from autoresearch.config import AutoresearchConfig, LangfuseConfig, LLMConfig, OperatorsConfig
from autoresearch.evaluator.base import EvalResult
from autoresearch.graph.nodes.controller import make_route
from schemas.shared import Budget, BudgetUsage, Trace


def _make_config(**ops_kwargs) -> AutoresearchConfig:
    return AutoresearchConfig(
        llm=LLMConfig(provider="openai", model="stub"),
        budget=Budget(max_iterations=10, max_wall_seconds=3600.0),
        langfuse=LangfuseConfig(enabled=False, host=""),
        operators=OperatorsConfig(**ops_kwargs),
    )


def _eval(ok: bool, score: float = 0.0) -> EvalResult:
    return EvalResult(score=score, ci_lo=score - 0.01, ci_hi=score + 0.01,
                      fold_scores=[score], wall_seconds=0.1, stderr="err" if not ok else "", ok=ok)


def _used(iterations: int = 0, wall: float = 0.0) -> BudgetUsage:
    return BudgetUsage(iterations=iterations, wall_seconds=wall)


def _trace(success: bool, score: float = 0.6) -> Trace:
    return Trace(
        iteration=1, parent_hash=None, child_hash="abc",
        parent_score=0.5, child_score=score, child_score_ci=(score - 0.01, score + 0.01),
        delta=score - 0.5, success=success, wall_seconds=0.1,
    )


# ------------------------------------------------------------------
# Budget exhaustion
# ------------------------------------------------------------------

def test_route_done_on_iteration_budget():
    cfg = _make_config()
    route = make_route(cfg)
    state = {
        "budget": Budget(max_iterations=3, max_wall_seconds=3600.0),
        "budget_used": _used(iterations=3),
        "last_evaluation": None, "debug_streak": 0, "iteration_count": 0, "traces": [],
    }
    assert route(state) == "done"


def test_route_done_on_wall_budget():
    cfg = _make_config()
    route = make_route(cfg)
    state = {
        "budget": Budget(max_iterations=10, max_wall_seconds=60.0),
        "budget_used": _used(wall=100.0),
        "last_evaluation": None, "debug_streak": 0, "iteration_count": 0, "traces": [],
    }
    assert route(state) == "done"


# ------------------------------------------------------------------
# Debug routing
# ------------------------------------------------------------------

def test_route_debug_on_failure():
    cfg = _make_config(enable_debug=True, max_debug_streak=3)
    route = make_route(cfg)
    state = {
        "budget": Budget(max_iterations=10, max_wall_seconds=3600.0),
        "budget_used": _used(),
        "last_evaluation": _eval(ok=False),
        "debug_streak": 0, "iteration_count": 1, "traces": [],
    }
    assert route(state) == "debug"


def test_route_debug_respects_streak():
    cfg = _make_config(enable_debug=True, max_debug_streak=3)
    route = make_route(cfg)
    state = {
        "budget": Budget(max_iterations=10, max_wall_seconds=3600.0),
        "budget_used": _used(),
        "last_evaluation": _eval(ok=False),
        "debug_streak": 3, "iteration_count": 4, "traces": [],
    }
    # Streak >= max → fall through to improve (controller will rollback).
    assert route(state) == "improve"


def test_route_no_debug_when_disabled():
    cfg = _make_config(enable_debug=False)
    route = make_route(cfg)
    state = {
        "budget": Budget(max_iterations=10, max_wall_seconds=3600.0),
        "budget_used": _used(),
        "last_evaluation": _eval(ok=False),
        "debug_streak": 0, "iteration_count": 1, "traces": [],
    }
    assert route(state) == "improve"


# ------------------------------------------------------------------
# Ensemble routing
# ------------------------------------------------------------------

def test_route_ensemble_at_period():
    cfg = _make_config(enable_ensemble=True, ensemble_period=5, min_for_ensemble=3)
    route = make_route(cfg)
    traces = [_trace(success=True)] * 4
    state = {
        "budget": Budget(max_iterations=10, max_wall_seconds=3600.0),
        "budget_used": _used(iterations=5),
        "last_evaluation": _eval(ok=True, score=0.7),
        "debug_streak": 0, "iteration_count": 5, "traces": traces,
    }
    assert route(state) == "ensemble"


def test_route_no_ensemble_insufficient_successes():
    cfg = _make_config(enable_ensemble=True, ensemble_period=5, min_for_ensemble=3)
    route = make_route(cfg)
    traces = [_trace(success=True)] * 2  # Only 2, need 3.
    state = {
        "budget": Budget(max_iterations=10, max_wall_seconds=3600.0),
        "budget_used": _used(iterations=5),
        "last_evaluation": _eval(ok=True, score=0.7),
        "debug_streak": 0, "iteration_count": 5, "traces": traces,
    }
    assert route(state) == "improve"


def test_route_no_ensemble_off_period():
    cfg = _make_config(enable_ensemble=True, ensemble_period=5, min_for_ensemble=3)
    route = make_route(cfg)
    traces = [_trace(success=True)] * 4
    state = {
        "budget": Budget(max_iterations=10, max_wall_seconds=3600.0),
        "budget_used": _used(iterations=4),
        "last_evaluation": _eval(ok=True, score=0.7),
        "debug_streak": 0, "iteration_count": 4, "traces": traces,
    }
    assert route(state) == "improve"


def test_route_no_ensemble_when_disabled():
    cfg = _make_config(enable_ensemble=False, ensemble_period=5, min_for_ensemble=1)
    route = make_route(cfg)
    traces = [_trace(success=True)] * 5
    state = {
        "budget": Budget(max_iterations=10, max_wall_seconds=3600.0),
        "budget_used": _used(iterations=5),
        "last_evaluation": _eval(ok=True, score=0.7),
        "debug_streak": 0, "iteration_count": 5, "traces": traces,
    }
    assert route(state) == "improve"


# ------------------------------------------------------------------
# Default: improve
# ------------------------------------------------------------------

def test_route_defaults_to_improve():
    cfg = _make_config()
    route = make_route(cfg)
    state = {
        "budget": Budget(max_iterations=10, max_wall_seconds=3600.0),
        "budget_used": _used(iterations=2),
        "last_evaluation": _eval(ok=True, score=0.65),
        "debug_streak": 0, "iteration_count": 2, "traces": [_trace(success=True)],
    }
    assert route(state) == "improve"
