"""Smoke test — runs the full subgraph with mocks in <60s.

Must always pass; gate for CI / phase closure.
"""

from __future__ import annotations

import time

import pytest

from autoresearch.config import AutoresearchConfig, LangfuseConfig, LLMConfig, OperatorsConfig
from autoresearch.graph.build import build_autoresearch_subgraph, initial_state
from schemas.shared import Budget


@pytest.mark.timeout(60)
def test_smoke_three_iterations(static_stub_llm, dummy_evaluator, tmp_artifact_dir):
    config = AutoresearchConfig(
        llm=LLMConfig(provider="openai", model="stub", timeout=10),
        budget=Budget(max_iterations=3, max_wall_seconds=30.0),
        evaluator_mode="full",
        k_folds=3,
        seeds=[0],
        feature_flags={},
        langfuse=LangfuseConfig(enabled=False, host=""),
        run_id="smoke-test",
        artifact_dir=tmp_artifact_dir,
    )

    graph = build_autoresearch_subgraph(
        config, evaluator=dummy_evaluator, llm=static_stub_llm
    )

    baseline_code = "# baseline\nprint('hello')\n"

    t0 = time.perf_counter()
    final_state = graph.invoke(
        initial_state(config, baseline_code, run_id="smoke-test"),
        config={"configurable": {"thread_id": "smoke-thread"}},
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 60, f"Smoke test too slow: {elapsed:.1f}s"

    assert final_state["task_spec"] is not None
    assert final_state["budget_used"].iterations == 3
    traces = final_state["traces"]
    assert len(traces) == 3
    # Scores should be monotone non-decreasing under our stubbed evaluator
    scores = [t.child_score for t in traces]
    assert scores == sorted(scores), f"Scores not monotone non-decreasing: {scores}"

    # Artifacts persisted
    run_dir = tmp_artifact_dir / "smoke-test"
    assert (run_dir / "traces.jsonl").exists()
    assert (run_dir / "config.json").exists()
    assert (run_dir / "candidates").exists()
    assert len(list((run_dir / "candidates").glob("*.py"))) >= 2


@pytest.mark.timeout(60)
def test_smoke_all_operators(
    static_stub_llm,
    failing_then_recovering_evaluator,
    tmp_artifact_dir,
):
    """Exercise improve, debug, and ensemble branches in a single subgraph run."""
    config = AutoresearchConfig(
        llm=LLMConfig(provider="openai", model="stub", timeout=10),
        # 8 iterations: baseline(1) + fail(1) + debug(1) + improve×3 + ensemble@5(1) + improve(1)
        budget=Budget(max_iterations=8, max_wall_seconds=60.0),
        evaluator_mode="full",
        k_folds=3,
        seeds=[0],
        feature_flags={},
        operators=OperatorsConfig(
            enable_debug=True,
            enable_ensemble=True,
            max_debug_streak=3,
            ensemble_period=3,
            min_for_ensemble=2,
            ensemble_top_n=2,
        ),
        langfuse=LangfuseConfig(enabled=False, host=""),
        run_id="smoke-all-ops",
        artifact_dir=tmp_artifact_dir,
    )

    graph = build_autoresearch_subgraph(
        config, evaluator=failing_then_recovering_evaluator, llm=static_stub_llm
    )

    baseline_code = "# baseline\nprint('hello')\n"

    t0 = time.perf_counter()
    final_state = graph.invoke(
        initial_state(config, baseline_code, run_id="smoke-all-ops"),
        config={"configurable": {"thread_id": "smoke-all-ops-thread"}},
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 60, f"All-operators smoke test too slow: {elapsed:.1f}s"

    traces = final_state["traces"]
    assert len(traces) >= 1, "Expected at least one trace"

    operators_used = {t.operator for t in traces}
    # debug must appear because the second evaluator call fails.
    assert "debug" in operators_used, f"Debug never ran; operators seen: {operators_used}"
    # improve must appear.
    assert "improve" in operators_used, f"Improve never ran; operators seen: {operators_used}"
    # ensemble requires ensemble_period=3 and min_for_ensemble=2 successes.
    assert "ensemble" in operators_used, f"Ensemble never ran; operators seen: {operators_used}"
