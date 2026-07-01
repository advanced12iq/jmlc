"""Compile the autoresearch subgraph.

`build_autoresearch_subgraph(config)` returns a CompiledStateGraph wired up
with a SQLite checkpointer. Each `run_id` gets its own checkpoint file under
`<artifact_dir>/<run_id>/checkpoint.sqlite`.

Phase 3 flow:
  task_inference → node_selector → operator_selector
  operator_selector --[next_action]--> improve | debug | ensemble | reselect | done
  module_selector (if modular) sits between operator_selector and improve
  improve/debug/ensemble → evaluator → memory_update → node_selector (loop)
  reselect → node_selector (no eval/memory_update; iteration not counted)
"""

from __future__ import annotations

import sqlite3
import uuid

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from autoresearch.config import AutoresearchConfig
from autoresearch.evaluator.base import Evaluator
from autoresearch.graph.context import RunContext
from autoresearch.graph.nodes.baseline import baseline_node
from autoresearch.graph.nodes.evaluator import evaluator_node
from autoresearch.graph.nodes.memory_update import memory_update_node
from autoresearch.graph.nodes.module_selector import module_selector_node
from autoresearch.graph.nodes.node_selector import make_node_selector_node
from autoresearch.graph.nodes.operator_calibrate import operator_calibrate_node
from autoresearch.graph.nodes.operator_debug import operator_debug_node
from autoresearch.graph.nodes.operator_ensemble import operator_ensemble_node
from autoresearch.graph.nodes.operator_hpo import operator_hpo_node
from autoresearch.graph.nodes.operator_improve import operator_improve_node
from autoresearch.graph.nodes.operator_selector import make_operator_selector_node
from autoresearch.graph.nodes.task_inference import task_inference_node
from autoresearch.graph.state import AutoresearchState
from autoresearch.llm.client import build_llm
from autoresearch.observability.artifact_writer import ArtifactWriter
from autoresearch.observability.langfuse_callback import get_langfuse_handler


def _default_evaluator(config: AutoresearchConfig) -> Evaluator:
    from autoresearch.evaluator.factory import make_base_evaluator
    from autoresearch.evaluator.fast_proxy import FastProxyEvaluator

    base = make_base_evaluator(
        k_folds=config.k_folds,
        timeout_seconds=config.eval_timeout_seconds,
    )
    if config.feature_flags.get("use_fast_proxy", False):
        return FastProxyEvaluator(base)
    return base


def _operator_selector_route(state: AutoresearchState) -> str:
    return state.get("next_action") or "improve"


def assemble_graph(ctx: RunContext) -> StateGraph:
    """Wire up the autoresearch StateGraph from a RunContext.

    Returns an *uncompiled* StateGraph so callers choose persistence:
    `build_autoresearch_subgraph` compiles it with a SQLite checkpointer for the
    CLI, while the langgraph-dev server (`graph.server.make_graph`) compiles it
    plain and lets the platform provide persistence.
    """
    config = ctx.config
    ops = config.operators
    g = StateGraph(AutoresearchState)

    # ── core nodes ───────────────────────────────────────────────────────
    g.add_node("init", init_state_node(ctx))
    g.add_node("baseline", baseline_node(ctx))
    g.add_node("task_inference", task_inference_node(ctx))
    g.add_node("node_selector", make_node_selector_node(ctx))
    g.add_node("operator_selector", make_operator_selector_node(ctx))
    g.add_node("improve", operator_improve_node(ctx))
    g.add_node("evaluator", evaluator_node(ctx))
    g.add_node("memory_update", memory_update_node(ctx))

    # ── Phase 2: module_selector between operator_selector and improve ───
    use_modular = ops.enable_modular
    if use_modular:
        g.add_node("module_selector", module_selector_node(ctx))
        g.add_edge("module_selector", "improve")
        improve_entry = "module_selector"
    else:
        improve_entry = "improve"

    # ── optional operator nodes ──────────────────────────────────────────
    route_map: dict[str, str] = {
        "improve": improve_entry,
        "reselect": "node_selector",
        "done": END,
    }
    if ops.enable_debug:
        g.add_node("debug", operator_debug_node(ctx))
        route_map["debug"] = "debug"
        g.add_edge("debug", "evaluator")
    if ops.enable_ensemble:
        g.add_node("ensemble", operator_ensemble_node(ctx))
        route_map["ensemble"] = "ensemble"
        g.add_conditional_edges(
            "ensemble",
            lambda s: "evaluator" if s.get("current_candidate") is not None else improve_entry,
            {"evaluator": "evaluator", improve_entry: improve_entry},
        )
    if ops.enable_calibrate:
        g.add_node("calibrate", operator_calibrate_node(ctx))
        route_map["calibrate"] = "calibrate"
        g.add_edge("calibrate", "evaluator")
    if ops.enable_hpo and config.feature_flags.get("use_hpo", True):
        g.add_node("hpo", operator_hpo_node(ctx))
        route_map["hpo"] = "hpo"
        g.add_edge("hpo", "evaluator")

    # ── graph wiring ─────────────────────────────────────────────────────
    g.set_entry_point("init")
    g.add_edge("init", "baseline")
    g.add_edge("baseline", "task_inference")
    g.add_edge("task_inference", "node_selector")
    g.add_edge("node_selector", "operator_selector")
    g.add_conditional_edges("operator_selector", _operator_selector_route, route_map)
    g.add_edge("improve", "evaluator")
    g.add_edge("evaluator", "memory_update")
    g.add_edge("memory_update", "node_selector")
    return g


def build_context(
    config: AutoresearchConfig,
    *,
    evaluator: Evaluator | None = None,
    llm=None,
) -> RunContext:
    """Construct the per-run dependency context (LLM, evaluator, artifacts).

    Shared by the CLI graph builder and the langgraph-dev server factory.
    """
    run_id = config.run_id or f"run_{uuid.uuid4().hex[:12]}"
    run_dir = config.artifact_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    langfuse_handler = get_langfuse_handler(config, run_id)
    used_llm = llm if llm is not None else build_llm(config, None)

    artifact_writer = ArtifactWriter(run_dir, translator_llm=used_llm)
    artifact_writer.write_config_snapshot(config.model_dump(mode="json"))
    used_evaluator = evaluator if evaluator is not None else _default_evaluator(config)

    # Phase 4: initialize KnowledgeStore when use_knowledge flag is on.
    knowledge_store = None
    if config.feature_flags.get("use_knowledge", False):
        from autoresearch.memory.knowledge import KnowledgeStore
        knowledge_store = KnowledgeStore(persist_path=artifact_writer.knowledge_path)

    return RunContext(
        config=config,
        llm=used_llm,
        evaluator=used_evaluator,
        artifact_writer=artifact_writer,
        langfuse_handler=langfuse_handler,
        run_dir=run_dir,
        knowledge_store=knowledge_store,
    )


def build_autoresearch_subgraph(
    config: AutoresearchConfig,
    *,
    evaluator: Evaluator | None = None,
    llm=None,
):
    """Compile a subgraph for a single run (CLI: own SQLite checkpointer)."""
    ctx = build_context(config, evaluator=evaluator, llm=llm)
    run_dir = ctx.run_dir
    run_id = run_dir.name

    g = assemble_graph(ctx)

    checkpoint_path = run_dir / "checkpoint.sqlite"
    conn = sqlite3.connect(str(checkpoint_path), check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    compiled = g.compile(checkpointer=checkpointer)
    compiled._autoresearch_run_id = run_id  # type: ignore[attr-defined]
    compiled._autoresearch_run_dir = run_dir  # type: ignore[attr-defined]
    return compiled


def _state_defaults(config: AutoresearchConfig, run_id: str) -> dict:
    """Run-level + default state fields (everything except the caller inputs
    baseline_code / dataset_path / task_description)."""
    from schemas.shared import BudgetUsage

    return {
        "task_spec": None,
        "best": None,
        "best_score": None,
        "best_score_ci": None,
        "best_eval": None,
        "current_candidate": None,
        "current_eval": None,
        "last_evaluation": None,
        "parent_score_at_improve": None,
        "last_working_candidate": None,
        "debug_streak": 0,
        "iteration_count": 0,
        "last_operator": None,
        "last_operator_result": None,
        "traces": [],
        "budget": config.budget,
        "budget_used": BudgetUsage(),
        "run_id": run_id,
        "config_snapshot": config.model_dump(mode="json"),
        # Phase 2 fields.
        "best_solution": None,
        "current_solution": None,
        "selected_module_name": None,
        "module_selector_index": 0,
        # Phase 3 fields.
        "tree": None,  # populated by task_inference_node
        "frontier_node_id": None,
        "selected_parent_candidate": None,
        "selected_parent_solution": None,
        "selected_parent_score": None,
        "next_action": None,
        "n_fast_evals": 0,
        "n_full_evals": 0,
        "last_eval_mode": None,
        "last_fast_score": None,
        # Phase 4 fields.
        "last_knowledge_hits": 0,
        "calibrate_pending": False,
        # Phase 5 fields.
        "selector_operator_hint": None,
    }


def initial_state(
    config: AutoresearchConfig,
    baseline_code: str,
    run_id: str,
    dataset_path: str = "",
    task_description: str = "",
) -> dict:
    """Convenience factory for the entry state to pass to `.invoke(...)`."""
    return {
        "baseline_code": baseline_code,
        "dataset_path": dataset_path,
        "task_description": task_description,
        **_state_defaults(config, run_id),
    }


def init_state_node(ctx: RunContext):
    """Seed any state fields missing from the run input.

    The CLI passes a full `initial_state`, so this is a no-op there. The
    langgraph-dev server, by contrast, receives a minimal input
    (`baseline_code` / `dataset_path` / `task_description`) from the remote
    frontend; this node fills in budget, counters, tree, etc. from config.
    Only keys absent from the incoming state are written, so caller-supplied
    values are never clobbered.
    """
    run_id = ctx.config.run_id or (ctx.run_dir.name if ctx.run_dir else "run")

    def _init(state: dict) -> dict:
        defaults = _state_defaults(ctx.config, run_id)
        return {k: v for k, v in defaults.items() if k not in state}

    return _init
