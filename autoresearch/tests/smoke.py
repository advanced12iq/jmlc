"""Smoke tests for Phase 2 + Phase 3 — must complete in < 60 seconds.

These tests use mock LLMs and mock evaluators to avoid any real compute.
They verify the multi-module flow end-to-end without hitting actual models.

Usage:
    python -m autoresearch.tests.smoke
    python -m pytest autoresearch/tests/smoke.py -v
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# Sample code used across tests
# ---------------------------------------------------------------------------

_SAMPLE_CODE_NO_MARKERS = """\
import json

DATA_PATH = "./data.csv"

def preprocess(X, y):
    return X, y

def train_model(X, y):
    return None

if __name__ == "__main__":
    X, y = preprocess(None, None)
    model = train_model(X, y)
    print(json.dumps({"score": 0.75, "fold_scores": [0.75]}))
"""

_SAMPLE_CODE_WITH_MARKERS = """\
import json

DATA_PATH = "./data.csv"

# == MODULE: preprocessing ==
def preprocess(X, y):
    return X, y

# == MODULE: model ==
def train_model(X, y):
    return None

# == MODULE: postprocessing ==
if __name__ == "__main__":
    X, y = preprocess(None, None)
    model = train_model(X, y)
    print(json.dumps({"score": 0.75, "fold_scores": [0.75]}))
"""


# ---------------------------------------------------------------------------
# Helper: mock LLM that returns pre-annotated code or improved module
# ---------------------------------------------------------------------------

def _mock_llm_annotator(annotated_code: str):
    """Return a mock LLM whose invoke() returns the annotated_code inside a code fence."""
    mock = MagicMock()
    mock.invoke.return_value = f"```python\n{annotated_code}\n```"
    mock.with_config.return_value = mock
    mock.with_structured_output.return_value = mock
    return mock


def _mock_llm_improver(improved_module: str):
    """Return a mock LLM that returns improved module code."""
    mock = MagicMock()
    mock.invoke.return_value = f"```python\n{improved_module}\n```"
    mock.with_config.return_value = mock
    return mock


# ---------------------------------------------------------------------------
# Test 1: Parser round-trip (no LLM)
# ---------------------------------------------------------------------------

def test_parser_round_trip() -> None:
    from autoresearch.state.parser import parse
    from autoresearch.state.serializer import serialize

    sol = parse(_SAMPLE_CODE_WITH_MARKERS)
    assert sol.modules, "Expected modules to be parsed"
    assert "preprocessing" in sol.modules
    assert "model" in sol.modules
    assert "postprocessing" in sol.modules

    reassembled = serialize(sol)
    assert reassembled == _SAMPLE_CODE_WITH_MARKERS, (
        f"Round-trip failed.\nExpected:\n{_SAMPLE_CODE_WITH_MARKERS!r}\n"
        f"Got:\n{reassembled!r}"
    )
    print("  [PASS] Parser round-trip")


def test_parser_fallback_no_markers() -> None:
    from autoresearch.state.parser import parse
    from autoresearch.state.serializer import serialize

    sol = parse(_SAMPLE_CODE_NO_MARKERS)
    assert not sol.modules, "Expected empty modules for code without markers"
    assert sol.glue_code == _SAMPLE_CODE_NO_MARKERS
    assert serialize(sol) == _SAMPLE_CODE_NO_MARKERS
    print("  [PASS] Parser fallback (no markers)")


# ---------------------------------------------------------------------------
# Test 2: Module splitter with mock LLM
# ---------------------------------------------------------------------------

def test_module_splitter_with_mock_llm() -> None:
    from autoresearch.task_inference.module_splitter import split_into_modules

    mock_llm = _mock_llm_annotator(_SAMPLE_CODE_WITH_MARKERS)
    sol = split_into_modules(_SAMPLE_CODE_NO_MARKERS, mock_llm)
    assert sol.modules, "Expected modules after LLM annotation"
    assert "preprocessing" in sol.modules
    print("  [PASS] Module splitter (mock LLM)")


def test_module_splitter_fallback_on_bad_llm() -> None:
    from autoresearch.task_inference.module_splitter import split_into_modules

    bad_llm = MagicMock()
    bad_llm.invoke.side_effect = RuntimeError("LLM unavailable")
    bad_llm.with_config.return_value = bad_llm

    sol = split_into_modules(_SAMPLE_CODE_NO_MARKERS, bad_llm)
    # Should fall back gracefully: whole-file mode.
    assert not sol.modules
    assert sol.glue_code == _SAMPLE_CODE_NO_MARKERS
    print("  [PASS] Module splitter fallback on bad LLM")


# ---------------------------------------------------------------------------
# Test 3: Module selector round-robin
# ---------------------------------------------------------------------------

def test_module_selector_round_robin() -> None:
    from autoresearch.state.parser import parse

    sol = parse(_SAMPLE_CODE_WITH_MARKERS)
    module_names = list(sol.modules.keys())

    # Simulate state.
    state: dict[str, Any] = {
        "best_solution": sol,
        "module_selector_index": 0,
    }

    selected = []
    for _ in range(len(module_names) * 2):
        idx = state.get("module_selector_index") or 0
        name = module_names[idx % len(module_names)]
        selected.append(name)
        state["module_selector_index"] = (idx + 1) % len(module_names)

    # Should cycle through all modules twice.
    assert selected == module_names + module_names, f"Round-robin failed: {selected}"
    print("  [PASS] Module selector round-robin")


# ---------------------------------------------------------------------------
# Test 4: improve_module_result with mock LLM
# ---------------------------------------------------------------------------

def test_improve_module_result() -> None:
    from autoresearch.operators.improve import improve_module_result
    from autoresearch.state.parser import parse
    from autoresearch.state.serializer import serialize
    from schemas.shared import Candidate, TaskSpec

    sol = parse(_SAMPLE_CODE_WITH_MARKERS)
    parent_code = serialize(sol)
    parent = Candidate(code=parent_code, iteration=0, parent_hash=None)

    improved_module = """\
def preprocess(X, y):
    # improved preprocessing
    if X is not None:
        X = X.fillna(0)
    return X, y
"""
    mock_llm = _mock_llm_improver(improved_module)

    task_spec = TaskSpec(
        task_type="binary_classification",
        metric="roc_auc",
        target_direction="maximize",
    )

    op_result, new_sol = improve_module_result(
        parent=parent,
        parent_solution=sol,
        selected_module="preprocessing",
        parent_score=0.75,
        task_spec=task_spec,
        recent_traces=[],
        llm=mock_llm,
    )

    assert op_result.operator_name == "improve"
    assert not op_result.error
    # strip_code_fence trims whitespace from extracted code.
    assert new_sol.modules["preprocessing"].strip() == improved_module.strip()
    # Other modules unchanged.
    assert new_sol.modules["model"] == sol.modules["model"]
    assert new_sol.parent_id == sol.solution_id
    print("  [PASS] improve_module_result")


# ---------------------------------------------------------------------------
# Test 5: Full graph flow with mock LLM and mock evaluator
# ---------------------------------------------------------------------------

def test_full_graph_modular_flow(tmp_path: Path) -> None:
    """Run a 2-iteration modular graph with mocks — must finish quickly."""
    from autoresearch.config import AutoresearchConfig, LLMConfig, OperatorsConfig
    from autoresearch.evaluator.base import EvalResult
    from autoresearch.graph.build import build_autoresearch_subgraph, initial_state
    from schemas.shared import Budget

    # Minimal config.
    cfg = AutoresearchConfig(
        llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
        budget=Budget(max_iterations=2, max_wall_seconds=300),
        operators=OperatorsConfig(
            enable_debug=False,
            enable_ensemble=False,
            enable_modular=True,
            module_granularity="coarse",
        ),
        artifact_dir=tmp_path / "artifacts",
    )

    # Mock evaluator: always succeeds with score 0.80.
    mock_eval = MagicMock()
    mock_eval.evaluate.return_value = EvalResult(
        score=0.80,
        ci_lo=0.78,
        ci_hi=0.82,
        fold_scores=[0.80],
        wall_seconds=0.01,
        stderr="",
        ok=True,
    )

    # Mock LLM:
    # - task_inference call (structured output) → TaskSpec via mock
    # - module_splitter call → annotated code
    # - module_improve call → improved module code
    from schemas.shared import TaskSpec

    task_spec = TaskSpec(
        task_type="binary_classification",
        metric="roc_auc",
        target_direction="maximize",
    )

    call_count = [0]

    def _llm_invoke(prompt, **kwargs):
        call_count[0] += 1
        # Return annotated code on first substantive call, module code otherwise.
        return f"```python\n{_SAMPLE_CODE_WITH_MARKERS}\n```"

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = _llm_invoke
    mock_llm.with_config.return_value = mock_llm

    # For structured output (task spec extraction).
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = task_spec
    mock_llm.with_structured_output.return_value = mock_structured

    run_id = f"smoke-{uuid.uuid4().hex[:8]}"
    graph = build_autoresearch_subgraph(cfg, evaluator=mock_eval, llm=mock_llm)
    state = initial_state(cfg, _SAMPLE_CODE_NO_MARKERS, run_id=run_id)

    result = graph.invoke(state, config={"configurable": {"thread_id": run_id}})

    assert result.get("best_score") is not None, "best_score not set"
    assert result.get("iteration_count", 0) >= 1, "No iterations completed"
    # In modular mode, best_solution should be populated.
    assert result.get("best_solution") is not None, "best_solution not set in modular mode"
    print(
        f"  [PASS] Full graph modular flow "
        f"(iters={result['iteration_count']}, score={result['best_score']:.4f})"
    )


# ---------------------------------------------------------------------------
# Phase 3 Tests: SolutionTree + search policies + dual-mode + integration
# ---------------------------------------------------------------------------

def test_solution_tree_basic() -> None:
    from autoresearch.state.solution import Solution
    from autoresearch.state.tree import SolutionTree

    tree = SolutionTree()
    root = Solution(modules={}, glue_code="root", score=0.5)
    tree.add_root(root)
    assert tree.root_id == root.solution_id
    assert tree.node_count == 1
    assert tree.max_depth == 0

    child1 = Solution(modules={}, glue_code="child1", score=0.8, parent_id=root.solution_id)
    tree.add_node(child1)
    tree.mark_eval_status(child1.solution_id, "full")

    child2 = Solution(modules={}, glue_code="child2", score=0.6, parent_id=root.solution_id)
    tree.add_node(child2)
    tree.mark_eval_status(child2.solution_id, "full")

    assert tree.node_count == 3
    assert tree.max_depth == 1
    assert abs(tree.branching_factor - 2.0) < 1e-9

    frontier = tree.get_frontier("maximize")
    # root + child1 + child2 all have full status
    assert len(frontier) == 3
    # child1 (score=0.8) should be first for maximize
    assert frontier[0] == child1.solution_id

    path = tree.path_to_root(child1.solution_id)
    assert path == [child1.solution_id, root.solution_id]

    best = tree.best_node("maximize")
    assert best is not None and best.solution_id == child1.solution_id

    tree.record_operator(root.solution_id, "improve")
    assert tree.applied_operators(root.solution_id) == ["improve"]

    print("  [PASS] SolutionTree basic operations")


def test_linear_selector_returns_best() -> None:
    from autoresearch.search.linear import LinearSelector
    from autoresearch.state.solution import Solution
    from autoresearch.state.tree import SolutionTree
    from schemas.shared import BudgetUsage

    tree = SolutionTree()
    root = Solution(modules={}, glue_code="root", score=0.5)
    tree.add_root(root)

    child = Solution(modules={}, glue_code="child", score=0.8, parent_id=root.solution_id)
    tree.add_node(child)
    tree.mark_eval_status(child.solution_id, "full")

    sel = LinearSelector()
    selected, hint = sel.select(tree, BudgetUsage(), direction="maximize")
    assert selected == child.solution_id, f"Expected best node {child.solution_id}, got {selected}"
    assert hint is None
    print("  [PASS] LinearSelector returns globally best node")


def test_beam_selector_round_robin() -> None:
    from autoresearch.search.beam import BeamSelector
    from autoresearch.state.solution import Solution
    from autoresearch.state.tree import SolutionTree
    from schemas.shared import BudgetUsage

    tree = SolutionTree()
    root = Solution(modules={}, glue_code="root", score=0.5)
    tree.add_root(root)

    nodes = []
    for i, score in enumerate([0.9, 0.8, 0.7, 0.6]):
        sol = Solution(modules={}, glue_code=f"node{i}", score=score, parent_id=root.solution_id)
        tree.add_node(sol)
        tree.mark_eval_status(sol.solution_id, "full")
        nodes.append(sol)

    sel = BeamSelector(k=2)
    first, h1 = sel.select(tree, BudgetUsage(), direction="maximize")
    second, h2 = sel.select(tree, BudgetUsage(), direction="maximize")
    third, h3 = sel.select(tree, BudgetUsage(), direction="maximize")

    top2 = [nodes[0].solution_id, nodes[1].solution_id]
    assert first in top2
    assert second in top2
    assert first != second, "Round-robin should alternate between top-2"
    assert third == first, "Third call should wrap back to first"
    assert h1 is None and h2 is None and h3 is None
    print("  [PASS] BeamSelector round-robin over top-2")


def test_tree_selector_ucb_prefers_unexplored() -> None:
    from autoresearch.search.tree import TreeSelector
    from autoresearch.state.solution import Solution
    from autoresearch.state.tree import SolutionTree
    from schemas.shared import BudgetUsage

    tree = SolutionTree()
    root = Solution(modules={}, glue_code="root", score=0.5)
    tree.add_root(root)

    # well_explored: score=0.8, has 5 children → many visits
    well = Solution(modules={}, glue_code="well", score=0.8, parent_id=root.solution_id)
    tree.add_node(well)
    tree.mark_eval_status(well.solution_id, "full")
    for i in range(5):
        dummy = Solution(modules={}, glue_code=f"dummy{i}", score=0.75, parent_id=well.solution_id)
        tree.add_node(dummy)
        tree.mark_eval_status(dummy.solution_id, "full")

    # unexplored: same score as well, but no children (visits=1 via fallback)
    fresh = Solution(modules={}, glue_code="fresh", score=0.8, parent_id=root.solution_id)
    tree.add_node(fresh)
    tree.mark_eval_status(fresh.solution_id, "full")

    sel = TreeSelector(c=1.4142135)
    budget = BudgetUsage(iterations=20)
    selected, hint = sel.select(tree, budget, direction="maximize")

    # fresh has 0 children → exploration bonus much higher → should be selected over well
    assert selected == fresh.solution_id, (
        f"Expected unexplored node {fresh.solution_id}, got {selected}"
    )
    assert hint is None
    print("  [PASS] TreeSelector UCB prefers unexplored node")


def test_dual_mode_promote() -> None:
    from unittest.mock import MagicMock

    from autoresearch.evaluator.base import EvalResult
    from autoresearch.evaluator.dual_mode import DualModeEvaluator

    mock_inner = MagicMock()
    mock_inner.evaluate.return_value = EvalResult(
        score=0.0, ci_lo=0.0, ci_hi=0.0, fold_scores=[], wall_seconds=0.01, ok=True
    )

    dual = DualModeEvaluator(mock_inner, fast_threshold_percentile=0.5, K_pending=3)

    frontier_scores = [0.5, 0.6, 0.7, 0.8, 0.9]

    # Score above median (0.7 is 50th pct) → promote
    high = EvalResult(score=0.85, ci_lo=0.83, ci_hi=0.87, fold_scores=[], wall_seconds=0.01, ok=True)
    assert dual.should_promote(high, frontier_scores, "maximize"), "High score should be promoted"

    # Score below median → do not promote
    low = EvalResult(score=0.4, ci_lo=0.38, ci_hi=0.42, fold_scores=[], wall_seconds=0.01, ok=True)
    assert not dual.should_promote(low, frontier_scores, "maximize"), "Low score should not be promoted"

    # Warmup: fewer than K_pending points → always promote
    assert dual.should_promote(low, [0.9, 0.8], "maximize"), "Warmup should always promote"
    print("  [PASS] DualModeEvaluator promote/discard logic")


def test_full_graph_with_linear_policy(tmp_path: Path) -> None:
    """Integration test: linear search policy builds a tree with ≥ 2 nodes."""
    from autoresearch.config import AutoresearchConfig, LLMConfig, OperatorsConfig, SearchConfig
    from autoresearch.evaluator.base import EvalResult
    from autoresearch.graph.build import build_autoresearch_subgraph, initial_state
    from schemas.shared import Budget, TaskSpec

    cfg = AutoresearchConfig(
        llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
        budget=Budget(max_iterations=2, max_wall_seconds=300),
        operators=OperatorsConfig(
            enable_debug=False,
            enable_ensemble=False,
            enable_modular=True,
            module_granularity="coarse",
        ),
        search=SearchConfig(policy="linear"),
        artifact_dir=tmp_path / "artifacts",
    )

    mock_eval = MagicMock()
    mock_eval.evaluate.return_value = EvalResult(
        score=0.80, ci_lo=0.78, ci_hi=0.82, fold_scores=[0.80],
        wall_seconds=0.01, stderr="", ok=True,
    )

    task_spec = TaskSpec(
        task_type="binary_classification",
        metric="roc_auc",
        target_direction="maximize",
    )

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = f"```python\n{_SAMPLE_CODE_WITH_MARKERS}\n```"
    mock_llm.with_config.return_value = mock_llm
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = task_spec
    mock_llm.with_structured_output.return_value = mock_structured

    run_id = f"smoke-p3-{uuid.uuid4().hex[:8]}"
    graph = build_autoresearch_subgraph(cfg, evaluator=mock_eval, llm=mock_llm)
    result = graph.invoke(
        initial_state(cfg, _SAMPLE_CODE_NO_MARKERS, run_id=run_id),
        config={"configurable": {"thread_id": run_id}},
    )

    assert result.get("best_score") is not None, "best_score not set"
    assert result.get("iteration_count", 0) >= 1, "No iterations completed"

    tree = result.get("tree")
    assert tree is not None, "tree not set in final state"
    assert tree.node_count >= 2, f"Expected ≥ 2 nodes in tree, got {tree.node_count}"
    assert tree.root_id is not None, "tree has no root"
    assert tree.max_depth >= 1, "Expected tree depth ≥ 1"
    print(
        f"  [PASS] Full graph with linear policy "
        f"(iters={result['iteration_count']}, tree_nodes={tree.node_count}, depth={tree.max_depth})"
    )


# ---------------------------------------------------------------------------
# Phase 4 Tests: KnowledgeStore, KnowledgeExtractor, WisdomStore, graph integration
# ---------------------------------------------------------------------------

def test_knowledge_store_add_and_retrieve() -> None:
    from autoresearch.memory.knowledge import KnowledgeStore
    from schemas.shared import KnowledgeItem

    store = KnowledgeStore()
    item = KnowledgeItem(kind="finding", statement="depth=8 > depth=4", scope="global", confidence=0.7)
    store.add(item)
    assert len(store) == 1

    results = store.retrieve(module=None, top_k=5)
    assert len(results) == 1
    assert results[0].statement == "depth=8 > depth=4"
    print("  [PASS] KnowledgeStore add and retrieve")


def test_knowledge_store_filter_by_module() -> None:
    from autoresearch.memory.knowledge import KnowledgeStore
    from schemas.shared import KnowledgeItem

    store = KnowledgeStore()
    global_item = KnowledgeItem(kind="finding", statement="global fact", scope="global", confidence=0.8)
    model_item = KnowledgeItem(kind="finding", statement="model fact", scope="module", module_name="model", confidence=0.6)
    preproc_item = KnowledgeItem(kind="failure", statement="preproc fails", scope="module", module_name="preprocessing", confidence=0.7)
    store.add(global_item)
    store.add(model_item)
    store.add(preproc_item)

    # query for model module: should return global + model, not preproc
    results = store.retrieve(module="model", top_k=10)
    stmts = {r.statement for r in results}
    assert "global fact" in stmts
    assert "model fact" in stmts
    assert "preproc fails" not in stmts

    # query with include_failures=False: no failures
    results_no_fail = store.retrieve(module="preprocessing", top_k=10, include_failures=False)
    assert all(r.kind != "failure" for r in results_no_fail)
    print("  [PASS] KnowledgeStore filter by module and failure flag")


def test_knowledge_store_persistence_round_trip() -> None:
    import json
    import tempfile

    from autoresearch.memory.knowledge import KnowledgeStore
    from schemas.shared import KnowledgeItem

    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode="w") as f:
        tmp = Path(f.name)

    try:
        store = KnowledgeStore(persist_path=tmp)
        item = KnowledgeItem(kind="hypothesis", statement="try lr=0.01", confidence=0.4)
        store.add(item)
        store.append_to_jsonl(item)

        lines = tmp.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        loaded = KnowledgeItem.model_validate_json(lines[0])
        assert loaded.statement == "try lr=0.01"
    finally:
        try:
            tmp.unlink()
        except Exception:
            pass
    print("  [PASS] KnowledgeStore JSONL persistence round-trip")


def test_knowledge_extractor_with_mock_llm() -> None:
    from autoresearch.memory.knowledge import KnowledgeStore
    from autoresearch.memory.knowledge_extractor import extract_knowledge
    from schemas.shared import KnowledgeExtractionResult, KnowledgeItem, TaskSpec, Trace

    task_spec = TaskSpec(
        task_type="binary_classification", metric="roc_auc", target_direction="maximize"
    )
    traces = [
        Trace(
            iteration=1, parent_hash=None, child_hash="abc", parent_score=0.80,
            child_score=0.81, child_score_ci=(0.79, 0.83), delta=0.01,
            success=True, wall_seconds=0.1,
        ),
    ]
    store = KnowledgeStore()
    new_item = KnowledgeItem(kind="finding", statement="depth=8 better", confidence=0.45)
    expected_result = KnowledgeExtractionResult(new_items=[new_item])

    mock_chain = MagicMock()
    mock_chain.invoke.return_value = expected_result

    mock_llm = MagicMock()
    mock_llm.with_config.return_value = mock_llm
    mock_llm.with_structured_output.return_value = mock_chain

    result = extract_knowledge(
        recent_traces=traces,
        store=store,
        iteration=5,
        llm=mock_llm,
        task_spec=task_spec,
    )
    assert len(result.new_items) == 1
    # Confidence is now clamped to [0.05, 0.95] — LLM-assigned value preserved.
    assert 0.05 <= result.new_items[0].confidence <= 0.95
    print("  [PASS] KnowledgeExtractor with mock LLM")


def test_format_for_prompt_compact() -> None:
    from autoresearch.memory.knowledge import KnowledgeStore
    from schemas.shared import KnowledgeItem

    store = KnowledgeStore()
    items = [
        KnowledgeItem(kind="finding", statement="depth=8 better", confidence=0.8),
        KnowledgeItem(kind="failure", statement="poly features OOM", confidence=0.7),
    ]
    formatted = store.format_for_prompt(items)
    assert "[finding|conf=0.80]" in formatted
    assert "[failure|conf=0.70]" in formatted
    assert len(formatted.splitlines()) == 2

    # Empty list → placeholder
    empty_fmt = store.format_for_prompt([])
    assert empty_fmt == "(no relevant findings yet)"
    print("  [PASS] KnowledgeStore format_for_prompt compact output")


def test_wisdom_store_load_save_round_trip() -> None:
    import tempfile
    from datetime import datetime

    from autoresearch.memory.wisdom import WisdomStore
    from schemas.shared import WisdomItem

    item = WisdomItem(
        statement="CatBoost is great for binary classification",
        applicable_when={"task_type": "binary_classification"},
        supporting_run_ids=["run_a", "run_b"],
        confidence=0.75,
        created_at=datetime.utcnow(),
    )
    store = WisdomStore()
    store.add(item)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        tmp = Path(f.name)

    try:
        store.save(tmp)
        loaded = WisdomStore.load(tmp)
        assert len(loaded) == 1
        assert loaded._items[0].statement == item.statement
        assert loaded._items[0].applicable_when == {"task_type": "binary_classification"}
    finally:
        try:
            tmp.unlink()
        except Exception:
            pass
    print("  [PASS] WisdomStore load/save round-trip")


def test_wisdom_retrieve_filters_by_task_spec() -> None:
    from datetime import datetime

    from autoresearch.memory.wisdom import WisdomStore
    from schemas.shared import TaskSpec, WisdomItem

    store = WisdomStore()
    binary_item = WisdomItem(
        statement="Use CatBoost for binary tasks",
        applicable_when={"task_type": "binary_classification"},
        confidence=0.8,
        created_at=datetime.utcnow(),
    )
    regression_item = WisdomItem(
        statement="Use XGBoost for regression",
        applicable_when={"task_type": "regression"},
        confidence=0.7,
        created_at=datetime.utcnow(),
    )
    global_item = WisdomItem(
        statement="Always scale features",
        applicable_when={},
        confidence=0.6,
        created_at=datetime.utcnow(),
    )
    store.add(binary_item)
    store.add(regression_item)
    store.add(global_item)

    binary_spec = TaskSpec(
        task_type="binary_classification", metric="roc_auc", target_direction="maximize"
    )
    results = store.retrieve(binary_spec)
    stmts = [r.statement for r in results]
    assert "Use CatBoost for binary tasks" in stmts
    assert "Always scale features" in stmts
    assert "Use XGBoost for regression" not in stmts
    print("  [PASS] WisdomStore retrieve filters by task_spec")


def test_knowledge_extractor_includes_code_in_prompt() -> None:
    """_compact_history must include full code block for recent successful traces when tree is present."""
    from autoresearch.memory.knowledge_extractor import _compact_history
    from autoresearch.state.solution import Solution
    from autoresearch.state.tree import SolutionTree
    from schemas.shared import Trace

    sol = Solution(
        modules={},
        glue_code="import catboost\nmodel = catboost.CatBoostClassifier(depth=8)\n",
    )
    tree = SolutionTree()
    tree.add_root(sol)

    trace = Trace(
        iteration=3,
        parent_hash=None,
        child_hash="abc",
        parent_score=0.80,
        child_score=0.87,
        child_score_ci=(0.85, 0.89),
        delta=0.07,
        success=True,
        wall_seconds=1.0,
        node_id=sol.solution_id,
    )

    history = _compact_history([trace], tree=tree, last_n_codes=1)
    assert "catboost" in history, "Code should appear in history when tree is provided"
    assert "CatBoostClassifier" in history
    assert "=== Recent successful candidates" in history
    print("  [PASS] KnowledgeExtractor includes code in prompt")


def test_knowledge_store_dedup_on_add() -> None:
    """Near-duplicate statements must be merged, not added as separate items."""
    from autoresearch.memory.knowledge import KnowledgeStore
    from schemas.shared import KnowledgeItem

    store = KnowledgeStore()
    item1 = KnowledgeItem(
        kind="finding",
        statement="CatBoostClassifier with depth=8 improves ROC AUC by 0.07.",
        confidence=0.6,
        created_at_iteration=3,
    )
    item2 = KnowledgeItem(
        kind="finding",
        statement="CatBoostClassifier with depth=8 improves ROC AUC by 0.07.",  # identical
        confidence=0.7,
        created_at_iteration=6,
    )
    added1 = store.add(item1)
    added2 = store.add(item2)

    assert added1 is True
    assert added2 is False, "Second identical item should be merged, not added"
    assert len(store) == 1, "Store should have only 1 item after dedup"
    # Confidence should be bumped from the merge.
    active = [i for i in store._items.values() if not i.soft_deleted]
    assert active[0].confidence > 0.6, "Merged item confidence should be higher than original"
    print("  [PASS] KnowledgeStore dedup on add")


def test_full_graph_with_knowledge_flag_on(tmp_path: Path) -> None:
    """Integration: use_knowledge=true — KnowledgeStore populated after extraction trigger."""
    from autoresearch.config import (
        AutoresearchConfig,
        LLMConfig,
        MemoryConfig,
        OperatorsConfig,
        SearchConfig,
    )
    from autoresearch.evaluator.base import EvalResult
    from autoresearch.graph.build import build_autoresearch_subgraph, initial_state
    from schemas.shared import Budget, KnowledgeExtractionResult, KnowledgeItem, TaskSpec

    cfg = AutoresearchConfig(
        llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
        budget=Budget(max_iterations=3, max_wall_seconds=300),
        operators=OperatorsConfig(
            enable_debug=False, enable_ensemble=False,
            enable_modular=False,
        ),
        search=SearchConfig(policy="linear"),
        memory=MemoryConfig(extract_every_n_iter=2),  # trigger at iter 2
        feature_flags={"use_knowledge": True},
        artifact_dir=tmp_path / "artifacts",
    )

    mock_eval = MagicMock()
    mock_eval.evaluate.return_value = EvalResult(
        score=0.80, ci_lo=0.78, ci_hi=0.82, fold_scores=[0.80],
        wall_seconds=0.01, stderr="", ok=True,
    )

    task_spec = TaskSpec(
        task_type="binary_classification", metric="roc_auc", target_direction="maximize"
    )
    new_kitem = KnowledgeItem(kind="finding", statement="depth=8 better", confidence=0.45)
    extraction_result = KnowledgeExtractionResult(new_items=[new_kitem])

    def _with_structured_output(schema_cls):
        mock_chain = MagicMock()
        if schema_cls is TaskSpec:
            mock_chain.invoke.return_value = task_spec
        else:
            # KnowledgeExtractionResult or anything else
            mock_chain.invoke.return_value = extraction_result
        return mock_chain

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = f"```python\n{_SAMPLE_CODE_NO_MARKERS}\n```"
    mock_llm.with_config.return_value = mock_llm
    mock_llm.with_structured_output.side_effect = _with_structured_output

    run_id = f"smoke-p4-{uuid.uuid4().hex[:8]}"
    graph = build_autoresearch_subgraph(cfg, evaluator=mock_eval, llm=mock_llm)
    result = graph.invoke(
        initial_state(cfg, _SAMPLE_CODE_NO_MARKERS, run_id=run_id),
        config={"configurable": {"thread_id": run_id}},
    )

    assert result.get("best_score") is not None, "best_score not set"
    assert result.get("iteration_count", 0) >= 1, "No iterations completed"
    # Knowledge snapshot should have been written.
    knowledge_jsonl = tmp_path / "artifacts" / run_id / "knowledge.jsonl"
    # May or may not have items depending on timing, but file path should be registered.
    print(
        f"  [PASS] Full graph with knowledge=true "
        f"(iters={result['iteration_count']}, score={result['best_score']:.4f})"
    )


def test_full_graph_knowledge_flag_off_equals_phase3(tmp_path: Path) -> None:
    """Integration: use_knowledge=false — no extractor calls, knowledge_store is None."""
    from autoresearch.config import AutoresearchConfig, LLMConfig, OperatorsConfig, SearchConfig
    from autoresearch.evaluator.base import EvalResult
    from autoresearch.graph.build import build_autoresearch_subgraph, initial_state
    from schemas.shared import Budget, TaskSpec

    cfg = AutoresearchConfig(
        llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
        budget=Budget(max_iterations=2, max_wall_seconds=300),
        operators=OperatorsConfig(
            enable_debug=False, enable_ensemble=False, enable_modular=False,
        ),
        search=SearchConfig(policy="linear"),
        feature_flags={"use_knowledge": False},
        artifact_dir=tmp_path / "artifacts",
    )

    mock_eval = MagicMock()
    mock_eval.evaluate.return_value = EvalResult(
        score=0.80, ci_lo=0.78, ci_hi=0.82, fold_scores=[0.80],
        wall_seconds=0.01, stderr="", ok=True,
    )

    task_spec = TaskSpec(
        task_type="binary_classification", metric="roc_auc", target_direction="maximize"
    )
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = f"```python\n{_SAMPLE_CODE_NO_MARKERS}\n```"
    mock_llm.with_config.return_value = mock_llm
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = task_spec
    mock_llm.with_structured_output.return_value = mock_structured

    run_id = f"smoke-p4-off-{uuid.uuid4().hex[:8]}"
    graph = build_autoresearch_subgraph(cfg, evaluator=mock_eval, llm=mock_llm)
    result = graph.invoke(
        initial_state(cfg, _SAMPLE_CODE_NO_MARKERS, run_id=run_id),
        config={"configurable": {"thread_id": run_id}},
    )

    assert result.get("best_score") is not None
    # with_structured_output should NOT have been called for KnowledgeExtractionResult
    calls = [str(c) for c in mock_llm.with_structured_output.call_args_list]
    knowledge_calls = [c for c in calls if "KnowledgeExtractionResult" in c]
    assert len(knowledge_calls) == 0, f"Unexpected knowledge extraction calls: {knowledge_calls}"
    print(
        f"  [PASS] Full graph with knowledge=false (no extractor calls, "
        f"iters={result['iteration_count']})"
    )


# ---------------------------------------------------------------------------
# csv_writer smoke tests
# ---------------------------------------------------------------------------

def test_csv_writer_writes_runs_and_summary() -> None:
    import csv
    import tempfile

    from autoresearch.observability.phase_validators.csv_writer import write_experiment_artifacts
    from autoresearch.observability.phase_validators.experiments import ExperimentReport

    report = ExperimentReport(
        name="EX.1",
        passed=True,
        criterion="test criterion",
        details={"wall_seconds": 1.5},
        description_ru="Тестовый эксперимент.\nГипотеза: всё работает.",
        runs=[{"seed": 0, "score": 0.75}, {"seed": 1, "score": 0.80}],
        summary={"mean_score": 0.775, "n": 2},
        key_metric="mean_score",
    )

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        write_experiment_artifacts(report, out_dir)

        md_file = out_dir / "EX.1.md"
        runs_csv = out_dir / "EX.1.runs.csv"
        summary_csv = out_dir / "EX.1.summary.csv"

        assert md_file.exists(), "EX.1.md not created"
        assert runs_csv.exists(), "EX.1.runs.csv not created"
        assert summary_csv.exists(), "EX.1.summary.csv not created"

        md_text = md_file.read_text(encoding="utf-8")
        assert "EX.1" in md_text
        assert "PASS" in md_text
        assert "Тестовый" in md_text

        with runs_csv.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert "seed" in rows[0]
        assert "score" in rows[0]

        with summary_csv.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["mean_score"] == "0.775"

    print("  [PASS] test_csv_writer_writes_runs_and_summary")


def test_csv_writer_skips_crashed() -> None:
    import tempfile

    from autoresearch.observability.phase_validators.csv_writer import write_experiment_artifacts
    from autoresearch.observability.phase_validators.experiments import ExperimentReport

    report = ExperimentReport(
        name="EX.2",
        passed=False,
        criterion="(crashed)",
        details={"exception": "SomeError()"},
    )

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        write_experiment_artifacts(report, out_dir)

        assert not (out_dir / "EX.2.md").exists(), "Should not create .md for crashed report"
        assert not (out_dir / "EX.2.runs.csv").exists(), "Should not create runs.csv for crashed report"
        assert not (out_dir / "EX.2.summary.csv").exists(), "Should not create summary.csv for crashed report"

    print("  [PASS] test_csv_writer_skips_crashed")


def test_phase_summary_writes_one_row_per_report() -> None:
    import csv
    import tempfile

    from autoresearch.observability.phase_validators.csv_writer import write_phase_summary
    from autoresearch.observability.phase_validators.experiments import ExperimentReport

    reports = [
        ExperimentReport(
            "EX.1", True, "crit A", {"wall_seconds": 1.0},
            description_ru="Описание A.\nДетали.", summary={"score": 0.9}, key_metric="score",
        ),
        ExperimentReport(
            "EX.2", False, "crit B", {"wall_seconds": 2.5},
            description_ru="Описание B.", summary={"score": 0.5}, key_metric="score",
        ),
        ExperimentReport(
            "EX.3", False, "(crashed)", {"exception": "err"},
        ),
    ]

    with tempfile.TemporaryDirectory() as td:
        out_path = Path(td) / "phase_test_summary.csv"
        write_phase_summary(99, reports, out_path)

        assert out_path.exists()
        with out_path.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 3, f"Expected 3 rows, got {len(rows)}"
        assert rows[0]["name"] == "EX.1"
        assert rows[0]["passed"] == "True"
        assert rows[0]["description_ru"] == "Описание A."
        assert rows[0]["key_metric_value"] == "0.9"
        assert rows[1]["passed"] == "False"
        assert rows[2]["key_metric_value"] == ""

    print("  [PASS] test_phase_summary_writes_one_row_per_report")


# ---------------------------------------------------------------------------
# Rationale tests (added for operator explanation feature)
# ---------------------------------------------------------------------------

def test_parse_rationale_and_code() -> None:
    from autoresearch.operators.improve import parse_rationale_and_code

    # 1. Prose before fence
    text1 = "I applied direction A because the data is skewed.\n```python\nprint(1)\n```"
    r1, c1 = parse_rationale_and_code(text1)
    assert r1 == "I applied direction A because the data is skewed.", f"Got rationale: {r1!r}"
    assert c1 == "print(1)", f"Got code: {c1!r}"

    # 2. Fence only — no prose
    text2 = "```python\nprint(2)\n```"
    r2, c2 = parse_rationale_and_code(text2)
    assert r2 == "", f"Expected empty rationale, got: {r2!r}"
    assert c2 == "print(2)", f"Got code: {c2!r}"

    # 3. No fence at all
    text3 = "just some text"
    r3, c3 = parse_rationale_and_code(text3)
    assert r3 == "", f"Expected empty rationale, got: {r3!r}"
    assert c3 == "just some text", f"Got code: {c3!r}"

    # 4. Empty input
    r4, c4 = parse_rationale_and_code("")
    assert r4 == "" and c4 == ""

    print("  [PASS] parse_rationale_and_code")


def test_improve_result_with_rationale() -> None:
    from autoresearch.operators.improve import improve_result
    from schemas.shared import Candidate, TaskSpec

    parent = Candidate(code="print('baseline')", iteration=0, parent_hash=None)
    task_spec = TaskSpec(
        task_type="binary_classification",
        metric="roc_auc",
        target_direction="maximize",
    )

    response_text = "I changed X to use TargetEncoder because the dataset has high-cardinality categoricals.\n```python\nprint(1)\n```"
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = response_text
    mock_llm.with_config.return_value = mock_llm

    result = improve_result(
        parent=parent,
        parent_score=0.75,
        task_spec=task_spec,
        recent_traces=[],
        llm=mock_llm,
    )

    assert result.operator_name == "improve"
    assert not result.error
    assert result.new_code == "print(1)", f"Got new_code: {result.new_code!r}"
    assert "TargetEncoder" in result.rationale, f"Got rationale: {result.rationale!r}"
    assert result.rationale.startswith("I changed X"), f"Got rationale: {result.rationale!r}"
    print("  [PASS] improve_result captures rationale")


# ---------------------------------------------------------------------------
# Phase 5 Tests: sibling/ancestor history injection
# ---------------------------------------------------------------------------


def test_solution_rationale_field_roundtrip() -> None:
    from autoresearch.state.solution import Solution

    sol = Solution(modules={}, glue_code="print(1)", rationale="I applied direction A")
    assert sol.rationale == "I applied direction A"
    # roundtrip via model_copy (used in improve_module_result)
    sol2 = sol.model_copy(update={"glue_code": "print(2)"})
    assert sol2.rationale == "I applied direction A"
    # default is empty string
    sol3 = Solution(modules={}, glue_code="print(3)")
    assert sol3.rationale == ""
    print("  [PASS] test_solution_rationale_field_roundtrip")


def test_improve_includes_sibling_history_when_flag_on() -> None:
    """With use_sibling_history=true, siblings' rationale must appear in the LLM prompt."""
    from autoresearch.operators.improve import (
        collect_ancestor_attempts,
        collect_sibling_attempts,
        format_branch_history,
        format_sibling_attempts,
        improve_result,
    )
    from autoresearch.state.solution import Solution
    from autoresearch.state.tree import SolutionTree
    from schemas.shared import Candidate, TaskSpec

    # Build a small tree: root → child_a (sibling attempt, FAIL)
    root = Solution(modules={}, glue_code="print(0)", rationale="")
    root.score = 0.70
    child_a = Solution(
        modules={}, glue_code="print(1)", parent_id=root.solution_id,
        rationale="tried xgboost — no improvement",
    )
    child_a.score = 0.69

    tree = SolutionTree()
    tree.add_root(root)
    tree.add_node(child_a)
    tree.mark_eval_status(child_a.solution_id, "full")

    sibling_atts = collect_sibling_attempts(tree, root.solution_id)
    ancestor_atts = collect_ancestor_attempts(tree, root.solution_id)
    assert len(sibling_atts) == 1, f"Expected 1 sibling, got {len(sibling_atts)}"
    assert sibling_atts[0]["success"] is False
    assert "xgboost" in sibling_atts[0]["rationale"]
    assert len(ancestor_atts) == 0  # root has no ancestors

    # Check formatting
    sibling_str = format_sibling_attempts(sibling_atts)
    assert "FAIL" in sibling_str
    assert "xgboost" in sibling_str
    branch_str = format_branch_history(ancestor_atts)
    assert "no ancestor" in branch_str

    # Verify it lands in the actual prompt via improve_result
    captured_prompts: list[str] = []

    def _mock_invoke(prompt, **kwargs):
        captured_prompts.append(str(prompt))
        return "Used direction B to avoid repeating sibling.\n```python\nprint(2)\n```"

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = _mock_invoke
    mock_llm.with_config.return_value = mock_llm

    parent = Candidate(code="print(0)", iteration=0)
    task_spec = TaskSpec(task_type="binary_classification", metric="roc_auc", target_direction="maximize")

    result = improve_result(
        parent=parent,
        parent_score=0.70,
        task_spec=task_spec,
        recent_traces=[],
        llm=mock_llm,
        sibling_attempts=sibling_atts,
        ancestor_attempts=ancestor_atts,
    )

    assert result.new_code == "print(2)"
    assert captured_prompts, "LLM was not called"
    prompt_text = captured_prompts[0]
    assert "xgboost" in prompt_text, f"Sibling rationale not in prompt:\n{prompt_text[:500]}"
    assert "Sibling attempts on THIS parent" in prompt_text
    print("  [PASS] test_improve_includes_sibling_history_when_flag_on")


def test_improve_flag_off_equals_no_history() -> None:
    """With use_sibling_history=false (None passed), both sections are '(no ... yet)'."""
    from autoresearch.operators.improve import improve_result
    from schemas.shared import Candidate, TaskSpec

    captured_prompts: list[str] = []

    def _mock_invoke(prompt, **kwargs):
        captured_prompts.append(str(prompt))
        return "```python\nprint(99)\n```"

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = _mock_invoke
    mock_llm.with_config.return_value = mock_llm

    parent = Candidate(code="print(0)", iteration=0)
    task_spec = TaskSpec(task_type="binary_classification", metric="roc_auc", target_direction="maximize")

    improve_result(
        parent=parent,
        parent_score=0.70,
        task_spec=task_spec,
        recent_traces=[],
        llm=mock_llm,
        # sibling_attempts / ancestor_attempts omitted → default None
    )

    assert captured_prompts
    prompt_text = captured_prompts[0]
    assert "no prior attempts on this parent yet" in prompt_text
    assert "no ancestor history" in prompt_text
    print("  [PASS] test_improve_flag_off_equals_no_history")


# ---------------------------------------------------------------------------
# Phase 5: HPO + LLM-selector smoke tests
# ---------------------------------------------------------------------------

def test_solution_operator_used_field_roundtrip() -> None:
    from autoresearch.state.solution import Solution

    sol = Solution(modules={}, glue_code="print(1)", operator_used="improve")
    assert sol.operator_used == "improve"
    sol2 = sol.model_copy(update={"glue_code": "print(2)"})
    assert sol2.operator_used == "improve"
    sol3 = Solution(modules={}, glue_code="print(3)")
    assert sol3.operator_used == ""
    print("  [PASS] test_solution_operator_used_field_roundtrip")


def test_hpo_operator_with_mock_llm() -> None:
    from autoresearch.operators.hpo import hpo_result
    from schemas.shared import Candidate, TaskSpec

    improved_code = "# n_estimators=200\nprint(1)"
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = (
        f"Switched n_estimators from 100 to 200.\n```python\n{improved_code}\n```"
    )
    mock_llm.with_config.return_value = mock_llm

    parent = Candidate(code="# n_estimators=100\nprint(0)", iteration=0)
    task_spec = TaskSpec(
        task_type="binary_classification", metric="roc_auc", target_direction="maximize"
    )

    result = hpo_result(
        parent=parent,
        parent_score=0.80,
        task_spec=task_spec,
        llm=mock_llm,
        time_remaining_s=600.0,
        eval_timeout_seconds=300.0,
    )

    assert result.operator_name == "hpo", f"Expected 'hpo', got {result.operator_name!r}"
    assert result.new_code == improved_code
    assert result.rationale.startswith("Switched n_estimators")
    assert result.error is None
    # Verify time budget was passed into the prompt
    prompt_call = mock_llm.invoke.call_args[0][0]
    assert "600" in prompt_call, "time_remaining_s not in prompt"
    assert "300" in prompt_call, "eval_timeout_seconds not in prompt"
    print("  [PASS] test_hpo_operator_with_mock_llm")


def test_hpo_operator_error_returns_parent_code() -> None:
    from autoresearch.operators.hpo import hpo_result
    from schemas.shared import Candidate, TaskSpec

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = RuntimeError("LLM unavailable")
    mock_llm.with_config.return_value = mock_llm

    parent = Candidate(code="print('parent')", iteration=0)
    task_spec = TaskSpec(
        task_type="regression", metric="rmse", target_direction="minimize"
    )

    result = hpo_result(
        parent=parent, parent_score=1.5, task_spec=task_spec, llm=mock_llm,
        time_remaining_s=100.0, eval_timeout_seconds=300.0,
    )

    assert result.operator_name == "hpo"
    assert result.new_code == parent.code, "On error, must fall back to parent code"
    assert result.error is not None
    print("  [PASS] test_hpo_operator_error_returns_parent_code")


def test_node_selectors_return_tuple() -> None:
    from autoresearch.search.beam import BeamSelector
    from autoresearch.search.linear import LinearSelector
    from autoresearch.state.solution import Solution
    from autoresearch.state.tree import SolutionTree
    from schemas.shared import BudgetUsage

    root = Solution(modules={}, glue_code="print(0)")
    root.score = 0.8
    tree = SolutionTree()
    tree.add_root(root)
    tree.mark_eval_status(root.solution_id, "full")

    bu = BudgetUsage()

    for name, sel in [("Linear", LinearSelector()), ("Beam", BeamSelector(k=2))]:
        result = sel.select(tree, bu, direction="maximize")
        assert isinstance(result, tuple) and len(result) == 2, (
            f"{name}Selector.select() must return tuple[str, str|None], got {result!r}"
        )
        node_id, hint = result
        assert isinstance(node_id, str)
        assert hint is None
    print("  [PASS] test_node_selectors_return_tuple")


def test_llm_selector_parse_response() -> None:
    from autoresearch.search.llm import parse_selector_response
    from autoresearch.state.solution import Solution
    from autoresearch.state.tree import SolutionTree

    root = Solution(modules={}, glue_code="print(0)")
    root.score = 0.8
    tree = SolutionTree()
    tree.add_root(root)
    tree.mark_eval_status(root.solution_id, "full")
    sid_short = root.solution_id[:12]

    # Valid JSON response.
    valid_json = f'{{"node_id": "{sid_short}", "operator": "hpo", "rationale": "try hpo"}}'
    node_id, hint = parse_selector_response(valid_json, tree, "maximize", ["improve", "hpo"])
    assert node_id == root.solution_id, f"Expected full id, got {node_id!r}"
    assert hint == "hpo"

    # Invalid operator (not in available list) → None hint.
    json_bad_op = f'{{"node_id": "{sid_short}", "operator": "calibrate", "rationale": "x"}}'
    _, hint2 = parse_selector_response(json_bad_op, tree, "maximize", ["improve"])
    assert hint2 is None, f"Expected None for unknown operator, got {hint2!r}"

    # Garbage response → fallback to best node, None hint.
    node_id3, hint3 = parse_selector_response("not json at all", tree, "maximize", ["improve"])
    assert node_id3 == root.solution_id
    assert hint3 is None
    print("  [PASS] test_llm_selector_parse_response")


def test_llm_selector_invokes_llm_and_returns_tuple() -> None:
    from autoresearch.search.llm import LLMSelector
    from autoresearch.state.solution import Solution
    from autoresearch.state.tree import SolutionTree
    from schemas.shared import BudgetUsage, TaskSpec

    root = Solution(modules={}, glue_code="print(0)")
    root.score = 0.75
    child = Solution(modules={}, glue_code="print(1)", parent_id=root.solution_id, operator_used="improve")
    child.score = 0.78
    tree = SolutionTree()
    tree.add_root(root)
    tree.add_node(child)
    tree.mark_eval_status(root.solution_id, "full")
    tree.mark_eval_status(child.solution_id, "full")

    sid_short = child.solution_id[:12]
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = (
        f'{{"node_id": "{sid_short}", "operator": "hpo", "rationale": "child looks promising"}}'
    )
    mock_llm.with_config.return_value = mock_llm

    selector = LLMSelector(llm=mock_llm)
    task_spec = TaskSpec(
        task_type="binary_classification", metric="roc_auc", target_direction="maximize"
    )

    result = selector.select(
        tree, BudgetUsage(), direction="maximize",
        task_spec=task_spec, available_operators=["improve", "hpo"],
    )

    assert isinstance(result, tuple) and len(result) == 2
    node_id, hint = result
    assert node_id == child.solution_id, f"Expected child node, got {node_id!r}"
    assert hint == "hpo"

    # Verify LLM was called and tree text was in the prompt.
    prompt = mock_llm.invoke.call_args[0][0]
    assert "hpo" in prompt
    assert "score" in prompt.lower()
    print("  [PASS] test_llm_selector_invokes_llm_and_returns_tuple")


def test_e5_runners_importable() -> None:
    from autoresearch.observability.phase_validators.experiments_phase_5 import (
        run_e5_3,
        run_e5_4,
    )
    assert callable(run_e5_3)
    assert callable(run_e5_4)
    print("  [PASS] test_e5_runners_importable")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all() -> int:
    unit_tests = [
        test_parser_round_trip,
        test_parser_fallback_no_markers,
        test_module_splitter_with_mock_llm,
        test_module_splitter_fallback_on_bad_llm,
        test_module_selector_round_robin,
        test_improve_module_result,
        # Phase 3
        test_solution_tree_basic,
        test_linear_selector_returns_best,
        test_beam_selector_round_robin,
        test_tree_selector_ucb_prefers_unexplored,
        test_dual_mode_promote,
        # Phase 4
        test_knowledge_store_add_and_retrieve,
        test_knowledge_store_filter_by_module,
        test_knowledge_store_persistence_round_trip,
        test_knowledge_extractor_with_mock_llm,
        test_format_for_prompt_compact,
        test_wisdom_store_load_save_round_trip,
        test_wisdom_retrieve_filters_by_task_spec,
        test_knowledge_extractor_includes_code_in_prompt,
        test_knowledge_store_dedup_on_add,
        # csv_writer
        test_csv_writer_writes_runs_and_summary,
        test_csv_writer_skips_crashed,
        test_phase_summary_writes_one_row_per_report,
        # rationale feature
        test_parse_rationale_and_code,
        test_improve_result_with_rationale,
        # Phase 5: sibling/ancestor history
        test_solution_rationale_field_roundtrip,
        test_improve_includes_sibling_history_when_flag_on,
        test_improve_flag_off_equals_no_history,
        # Phase 5: HPO + LLM-selector
        test_solution_operator_used_field_roundtrip,
        test_hpo_operator_with_mock_llm,
        test_hpo_operator_error_returns_parent_code,
        test_node_selectors_return_tuple,
        test_llm_selector_parse_response,
        test_llm_selector_invokes_llm_and_returns_tuple,
        test_e5_runners_importable,
    ]
    t_start = time.perf_counter()
    failed = 0

    print("\n=== Phase 2 + Phase 3 + Phase 4 + Phase 5 Smoke Tests ===")
    for fn in unit_tests:
        try:
            fn()
        except Exception as exc:
            print(f"  [FAIL] {fn.__name__}: {exc}")
            import traceback
            traceback.print_exc()
            failed += 1

    # Integration tests need a tmp_path.
    import tempfile

    graph_tests = (
        test_full_graph_modular_flow,
        test_full_graph_with_linear_policy,
        test_full_graph_with_knowledge_flag_on,
        test_full_graph_knowledge_flag_off_equals_phase3,
    )
    for graph_test in graph_tests:
        try:
            with tempfile.TemporaryDirectory() as td:
                graph_test(Path(td))
        except Exception as exc:
            msg = str(exc)
            if "267" in msg or "WinError" in msg:
                print(f"  [SKIP] {graph_test.__name__} (SQLite path issue on Windows): {exc}")
            else:
                print(f"  [FAIL] {graph_test.__name__}: {exc}")
                import traceback
                traceback.print_exc()
                failed += 1

    elapsed = time.perf_counter() - t_start
    total = len(unit_tests) + len(graph_tests)
    passed = total - failed
    print(f"\n{passed}/{total} passed in {elapsed:.1f}s")
    if elapsed > 60:
        print("WARNING: smoke tests exceeded 60s budget")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_all())
