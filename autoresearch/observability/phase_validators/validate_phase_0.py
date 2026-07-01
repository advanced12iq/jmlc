"""Phase 0 validator.

Runs E0.1-E0.5, aggregates results, posts to Langfuse under tag `phase=0`,
prints a green/red table, exits non-zero on any failure (== E0.6).

Usage:
    python -m autoresearch.observability.phase_validators.validate_phase_0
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
from autoresearch.observability.phase_validators.experiments import (  # noqa: E402
    ExperimentReport,
    run_e0_1,
    run_e0_2,
    run_e0_3,
    run_e0_4,
    run_e0_5,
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
        default=str(ROOT / "experiments" / "configs" / "base.yaml"),
    )
    parser.add_argument("--only", nargs="*", default=None,
                        help="Subset of exp names to run, e.g. E0.1 E0.5")
    parser.add_argument("--out", default=str(ROOT / "experiments" / "results" / "phase_0_report.json"))
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")
    base_cfg = load_config(args.config)

    out_dir = ROOT / "experiments" / "results" / "phase_0"
    out_dir.mkdir(parents=True, exist_ok=True)

    runners = {
        "E0.1": lambda cfg: run_e0_1(cfg.model_copy(update={"run_id": "E0.1-replication"})),
        "E0.2": lambda cfg: run_e0_2(cfg.model_copy(update={"run_id": "E0.2-calibration"}), n_variants=30),
        "E0.3": lambda cfg: run_e0_3(cfg.model_copy(update={"run_id": "E0.3-langfuse-smoke"})),
        "E0.4": lambda cfg: run_e0_4(cfg.model_copy(update={"run_id": "E0.4-resume"})),
        "E0.5": lambda cfg: run_e0_5(cfg.model_copy(update={"run_id": "E0.5-taskinfer"})),
    }
    only = set(args.only) if args.only else None

    handler = get_langfuse_handler(base_cfg, "phase-0-validator")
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
    write_phase_summary(0, reports, out_dir / "phase_0_summary.csv")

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

    # Flush Langfuse
    try:
        client = getattr(handler, "langfuse", None) or getattr(handler, "client", None)
        if client and hasattr(client, "flush"):
            client.flush()
    except Exception:
        pass

    failed = [r for r in reports if not r.passed]
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
