"""Phase 2 validator.

Runs E2.1-E2.7, aggregates results, posts to Langfuse under tag `phase=2`,
prints a green/red table, exits non-zero on gate-blocking failures.

Gate-blocking: E2.5 (parser robustness), E2.6 (phase-1 regression).
Diagnostic only: E2.1, E2.2, E2.3, E2.4, E2.7.

Compute-expensive experiments (E2.1, E2.2, E2.3, E2.7) are SKIPPED by default.
Pass --include-expensive to run them (requires hours of compute).

Usage:
    python -m autoresearch.observability.phase_validators.validate_phase_2
    python -m autoresearch.observability.phase_validators.validate_phase_2 --only E2.5 E2.6
    python -m autoresearch.observability.phase_validators.validate_phase_2 --include-expensive
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.config import load_config  # noqa: E402
from autoresearch.observability.langfuse_callback import (  # noqa: E402
    get_langfuse_handler,
    push_iteration_score,
)
from autoresearch.observability.phase_validators.csv_writer import (  # noqa: E402
    write_experiment_artifacts,
    write_phase_summary,
)
from autoresearch.observability.phase_validators.experiments_phase_2 import (  # noqa: E402
    ExperimentReport,
    run_e2_1,
    run_e2_2,
    run_e2_3,
    run_e2_4,
    run_e2_5,
    run_e2_6,
    run_e2_7,
)

# Experiments that require significant compute (LLM + evaluator calls).
_EXPENSIVE = {"E2.1", "E2.2", "E2.3", "E2.7"}
# Gate-blocking experiments: failure here means Phase 2 is not closed.
_GATE_BLOCKING = {"E2.5", "E2.6"}


def _print_table(reports: list[ExperimentReport]) -> None:
    print()
    print("=" * 78)
    print(f"{'Exp':<8}{'Pass':<8}Criterion")
    print("-" * 78)
    for r in reports:
        marker = "PASS" if r.passed else "FAIL"
        print(f"{r.name:<8}{marker:<8}{r.criterion}")
    print("=" * 78)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 validator")
    parser.add_argument(
        "--config",
        default=str(ROOT / "experiments" / "configs" / "phase_2.yaml"),
        help="Path to phase-2 YAML config (falls back to phase_1.yaml if missing)",
    )
    parser.add_argument(
        "--only", nargs="*", default=None,
        help="Subset of experiment names to run, e.g. E2.5 E2.6",
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "experiments" / "results" / "phase_2_report.json"),
    )
    parser.add_argument(
        "--include-expensive", action="store_true",
        help="Also run compute-expensive experiments E2.1 E2.2 E2.3 E2.7",
    )
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")

    # Fall back to phase_1 config if phase_2 doesn't exist yet.
    config_path = Path(args.config)
    if not config_path.exists():
        fallback = ROOT / "experiments" / "configs" / "phase_1.yaml"
        if fallback.exists():
            config_path = fallback
            print(f"[validator] phase_2.yaml not found; using {fallback.name}")
        else:
            print("[validator] ERROR: no config file found at", args.config)
            return 1

    base_cfg = load_config(config_path)

    out_dir = ROOT / "experiments" / "results" / "phase_2"
    out_dir.mkdir(parents=True, exist_ok=True)

    runners = {
        "E2.1": lambda cfg: run_e2_1(cfg.model_copy(update={"run_id": "E2.1-whole-vs-module"})),
        "E2.2": lambda cfg: run_e2_2(cfg.model_copy(update={"run_id": "E2.2-ablation"})),
        "E2.3": lambda cfg: run_e2_3(cfg.model_copy(update={"run_id": "E2.3-granularity"})),
        "E2.4": lambda cfg: run_e2_4(cfg.model_copy(update={"run_id": "E2.4-cost"})),
        "E2.5": lambda cfg: run_e2_5(cfg),
        "E2.6": lambda cfg: run_e2_6(cfg.model_copy(update={"run_id": "E2.6-regression"})),
        "E2.7": lambda cfg: run_e2_7(cfg.model_copy(update={"run_id": "E2.7-sanity"})),
    }
    only = set(args.only) if args.only else None

    handler = get_langfuse_handler(base_cfg, "phase-2-validator")
    reports: list[ExperimentReport] = []

    for name, fn in runners.items():
        if only and name not in only:
            continue
        if not args.include_expensive and name in _EXPENSIVE and not (only and name in only):
            print(f"\n[validator] skipping {name} (expensive — use --include-expensive)")
            continue

        print(f"\n[validator] running {name} ...")
        t0 = time.perf_counter()
        try:
            r = fn(base_cfg)
        except Exception as exc:
            r = ExperimentReport(name, False, "(crashed)", {"exception": repr(exc)})
        wall = time.perf_counter() - t0
        r.details["wall_seconds"] = wall
        reports.append(r)
        write_experiment_artifacts(r, out_dir)

        push_iteration_score(
            handler,
            name=f"{name}_passed",
            value=1.0 if r.passed else 0.0,
            comment=r.criterion,
        )

    _print_table(reports)
    write_phase_summary(2, reports, out_dir / "phase_2_summary.csv")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {"reports": [r.__dict__ for r in reports]},
            indent=2, sort_keys=True, default=str,
        ),
        encoding="utf-8",
    )
    print(f"\nReport: {out_path}")

    try:
        client = getattr(handler, "langfuse", None) or getattr(handler, "client", None)
        if client and hasattr(client, "flush"):
            client.flush()
    except Exception:
        pass

    failed = [r for r in reports if not r.passed and r.name in _GATE_BLOCKING]
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
