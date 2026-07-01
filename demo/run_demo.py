"""Demo: mount autoresearch subgraph as a node inside a minimal parent graph.

Reads .env (Langfuse + LLM creds), reads `experiments/baselines/anchor_baseline.py`,
runs the subgraph with a 2-iter / 60s budget on the anchor dataset.

Usage:
    python demo/run_demo.py
    python demo/run_demo.py --config experiments/configs/base.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.config import load_config  # noqa: E402
from autoresearch.graph.build import build_autoresearch_subgraph, initial_state  # noqa: E402


class ParentState(TypedDict, total=False):
    baseline_path: str
    autoresearch_output: dict


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(ROOT / "experiments" / "configs" / "base.yaml"),
    )
    parser.add_argument(
        "--baseline",
        default=str(ROOT / "experiments" / "baselines" / "anchor_baseline.py"),
    )
    parser.add_argument(
        "--dataset",
        default=str(ROOT / "datasets" / "sberbank-housing"),
        help="Path (file or directory) of the dataset this baseline operates on; stored in graph state and injected into improve prompts.",
    )
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    # v3 langfuse SDK reads only LANGFUSE_HOST; honour LANGFUSE_BASE_URL too.
    import os
    if not os.environ.get("LANGFUSE_HOST") and os.environ.get("LANGFUSE_BASE_URL"):
        os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"]

    config = load_config(args.config)
    baseline_code = Path(args.baseline).read_text(encoding="utf-8")

    subgraph = build_autoresearch_subgraph(config)
    run_id = getattr(subgraph, "_autoresearch_run_id", "demo")

    # Build the langfuse callback ONCE here and pass it at the graph-invoke
    # level. LangGraph propagates it down so all LLM calls inside the subgraph
    # share a single root trace per run.
    from autoresearch.observability.langfuse_callback import get_langfuse_handler

    handler = get_langfuse_handler(config, run_id)
    callbacks = [handler] if handler is not None else []

    parent = StateGraph(ParentState)

    def call_subgraph(state: ParentState) -> dict:
        sub_cfg = {"configurable": {"thread_id": f"demo-{run_id}"}, "callbacks": callbacks}
        result = subgraph.invoke(
            initial_state(config, baseline_code, run_id=run_id, dataset_path=args.dataset),
            config=sub_cfg,
        )
        return {
            "autoresearch_output": {
                "best_score": result.get("best_score"),
                "best_score_ci": result.get("best_score_ci"),
                "iterations": result.get("budget_used").iterations
                if result.get("budget_used")
                else 0,
                "task_spec": result["task_spec"].model_dump()
                if result.get("task_spec")
                else None,
                "run_id": run_id,
            }
        }

    parent.add_node("autoresearch", call_subgraph)
    parent.set_entry_point("autoresearch")
    parent.add_edge("autoresearch", END)

    compiled = parent.compile()
    final = compiled.invoke(
        {"baseline_path": args.baseline},
        config={"callbacks": callbacks} if callbacks else None,
    )

    # Force-flush so this process exits with all events delivered.
    try:
        from langfuse import get_client
        get_client().flush()
    except Exception:
        pass

    out = final["autoresearch_output"]
    print("\n=== Demo run complete ===")
    print(f"run_id        : {out['run_id']}")
    print(f"iterations    : {out['iterations']}")
    print(f"best_score    : {out['best_score']}")
    print(f"best_score_ci : {out['best_score_ci']}")
    print(f"task_spec     : {out['task_spec']}")
    print(f"artifacts     : experiments/results/{out['run_id']}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
