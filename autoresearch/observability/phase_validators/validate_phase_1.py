"""Phase 1 validator.

Runs E1.1-E1.7, aggregates results, posts to Langfuse under tag `phase=1`,
prints a green/red table, exits non-zero on any structural failure.

Usage:
    python -m autoresearch.observability.phase_validators.validate_phase_1
    python -m autoresearch.observability.phase_validators.validate_phase_1 --only E1.2 E1.5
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
from autoresearch.observability.phase_validators.experiments_phase_1 import (  # noqa: E402
    ExperimentReport,
    run_e1_1,
    run_e1_2,
    run_e1_3,
    run_e1_4,
    run_e1_5,
    run_e1_6,
    run_e1_7,
)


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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(ROOT / "experiments" / "configs" / "phase_1.yaml"),
    )
    parser.add_argument(
        "--only", nargs="*", default=None,
        help="Subset of exp names to run, e.g. E1.2 E1.5",
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "experiments" / "results" / "phase_1_report.json"),
    )
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")
    base_cfg = load_config(args.config)

    out_dir = ROOT / "experiments" / "results" / "phase_1"
    out_dir.mkdir(parents=True, exist_ok=True)

    runners = {
        "E1.1": lambda cfg: run_e1_1(cfg.model_copy(update={"run_id": "E1.1-effectiveness"})),
        "E1.2": lambda cfg: run_e1_2(cfg.model_copy(update={"run_id": "E1.2-debug"})),
        "E1.3": lambda cfg: run_e1_3(cfg.model_copy(update={"run_id": "E1.3-cost"})),
        "E1.4": lambda cfg: run_e1_4(cfg.model_copy(update={"run_id": "E1.4-variance"})),
        "E1.5": lambda cfg: run_e1_5(cfg.model_copy(update={"run_id": "E1.5-sanity"})),
        "E1.6": lambda cfg: run_e1_6(cfg.model_copy(update={"run_id": "E1.6-regression"})),
        "E1.7": lambda cfg: run_e1_7(cfg.model_copy(update={"run_id": "E1.7-generalize"})),
    }
    only = set(args.only) if args.only else None

    handler = get_langfuse_handler(base_cfg, "phase-1-validator")
    reports: list[ExperimentReport] = []

    for name, fn in runners.items():
        if only and name not in only:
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
    write_phase_summary(1, reports, out_dir / "phase_1_summary.csv")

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

    # Gate-blocking failures: E1.2, E1.5, E1.6; rest are diagnostic.
    gate_blocking = {"E1.2", "E1.5", "E1.6"}
    failed = [r for r in reports if not r.passed and r.name in gate_blocking]
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
