"""Autoresearch CLI: generate a baseline (or accept one) and improve it.

Usage:
    python scripts/run.py --dataset PATH --task "..." [--baseline PATH]
                  [--config PATH] [--output-dir DIR] [--iterations N]

When --baseline is supplied, the ReAct baseline-generator agent is skipped and
the supplied file is used directly. Otherwise the baseline-generator agent
inspects the dataset, generates baseline.py, and feeds it to the Improve agent.

Output layout (under --output-dir, default ./outputs):
    baseline.py                       # initial baseline (generated or copied)
    improve_artifacts/<run_id>/       # candidates, checkpoint, config snapshot
    final.py                          # best solution found by the Improve agent
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.config import load_config  # noqa: E402
from autoresearch.graph.build import build_autoresearch_subgraph, initial_state  # noqa: E402
from autoresearch.observability.langfuse_callback import get_langfuse_handler  # noqa: E402
from baseline_agent import generate_baseline  # noqa: E402
from schemas.shared import Budget  # noqa: E402

DEFAULT_CONFIG_PATH = ROOT / "configs" / "default.yaml"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Autoresearch CLI: ReAct baseline generation + long-horizon improve."
    )
    p.add_argument(
        "--dataset",
        required=True,
        help="Path to the dataset file (CSV / Parquet). Hardcoded into the generated baseline.",
    )
    p.add_argument(
        "--task",
        required=True,
        help='Task description, e.g. "Predict the Outcome column on Diabetes dataset. Type: binary classification".',
    )
    p.add_argument(
        "--baseline",
        default=None,
        help="Optional path to a pre-existing baseline.py. If set, the baseline-generator agent is skipped.",
    )
    p.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help=f"Path to YAML config. Defaults to {DEFAULT_CONFIG_PATH}.",
    )
    p.add_argument(
        "--output-dir",
        default="outputs",
        help="Output directory (default: outputs/). Created if missing.",
    )
    p.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Override config.budget.max_iterations for the Improve loop.",
    )
    return p.parse_args()


def _resolve_baseline(
    *,
    config,
    dataset_path: str,
    task_description: str,
    baseline_arg: str | None,
    output_dir: Path,
) -> str:
    """Return the baseline source code, ensuring outputs/baseline.py exists."""
    target = output_dir / "baseline.py"
    if baseline_arg:
        src = Path(baseline_arg).resolve()
        if not src.is_file():
            raise SystemExit(f"--baseline path does not exist: {src}")
        code = src.read_text(encoding="utf-8")
        target.write_text(code, encoding="utf-8")
        print(f"[baseline] copied user-supplied baseline -> {target}")
        return code

    print("[baseline] no --baseline supplied; running ReAct baseline-generator agent...")
    code = generate_baseline(
        config=config,
        dataset_path=dataset_path,
        task_description=task_description,
        output_dir=output_dir,
    )
    print(f"[baseline] generated -> {target}")
    return code


def _override_iterations(config, iterations: int | None):
    if iterations is None:
        return config
    new_budget = Budget(
        max_iterations=iterations,
        max_wall_seconds=config.budget.max_wall_seconds,
        max_full_evals=config.budget.max_full_evals,
    )
    return config.model_copy(update={"budget": new_budget})


def _write_final(result: dict, output_dir: Path) -> Path:
    """Pick best_solution / best candidate from result and write final.py."""
    final_path = output_dir / "final.py"
    best_solution = result.get("best_solution")
    if best_solution is not None:
        from autoresearch.state.serializer import serialize

        code = serialize(best_solution)
    else:
        best = result.get("best")
        code = best.code if best is not None else ""

    if not code:
        raise RuntimeError("No best solution found in the Improve agent result.")
    final_path.write_text(code, encoding="utf-8")
    return final_path


def main() -> int:
    args = _parse_args()
    load_dotenv(ROOT / ".env")  # langfuse / LLM creds if present

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Resolve and normalize to POSIX-style forward slashes so the path can be
    # embedded as a Python string literal on Windows without backslash escapes.
    dataset_path = Path(args.dataset).resolve().as_posix()
    if not Path(dataset_path).exists():
        raise SystemExit(f"--dataset path does not exist: {dataset_path}")

    config = load_config(args.config)
    config = _override_iterations(config, args.iterations)
    # Improve-agent artifacts go under <output_dir>/improve_artifacts/<run_id>/.
    config = config.model_copy(update={"artifact_dir": output_dir / "improve_artifacts"})

    baseline_code = _resolve_baseline(
        config=config,
        dataset_path=dataset_path,
        task_description=args.task,
        baseline_arg=args.baseline,
        output_dir=output_dir,
    )

    print("[improve] building subgraph...")
    subgraph = build_autoresearch_subgraph(config)
    run_id = getattr(subgraph, "_autoresearch_run_id", "cli")

    handler = get_langfuse_handler(config, run_id)
    invoke_cfg: dict = {"configurable": {"thread_id": f"cli-{run_id}"}}
    if handler is not None:
        invoke_cfg["callbacks"] = [handler]

    state0 = initial_state(
        config,
        baseline_code,
        run_id=run_id,
        dataset_path=dataset_path,
        task_description=args.task,
    )
    print(f"[improve] invoking ({config.budget.max_iterations} iterations max)...")
    result = subgraph.invoke(state0, config=invoke_cfg)

    # Flush langfuse so we exit cleanly with all events delivered.
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:
        pass

    final_path = _write_final(result, output_dir)

    best_score = result.get("best_score")
    iterations_done = result.get("budget_used").iterations if result.get("budget_used") else 0
    print()
    print("=== run complete ===")
    print(f"  run_id           : {run_id}")
    print(f"  iterations_done  : {iterations_done}")
    print(f"  best_score       : {best_score}")
    print(f"  best_score_ci    : {result.get('best_score_ci')}")
    print(f"  baseline.py      : {output_dir / 'baseline.py'}")
    print(f"  final.py         : {final_path}")
    print(f"  improve artifacts: {config.artifact_dir / run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
