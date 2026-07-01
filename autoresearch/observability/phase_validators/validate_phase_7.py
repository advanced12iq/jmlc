"""Phase 7 validator.

Runs E7.1–E7.3, writes per-experiment CSV + Markdown artifacts plus thesis-ready
Markdown tables, posts scores to Langfuse, and prints a pass/fail summary.

E7.1 — Main results across 3 datasets (Diabetes, Ionosphere, Sberbank Housing).
E7.2 — Search-policy comparison on Sberbank Housing (greedy/beam-2/beam-3/UCB).
E7.3 — Memory ablation on Sberbank Housing (5 arms).

All experiments are expensive; pass --include-expensive to run them, or use --only
to name a single experiment (which always runs regardless of the flag).
No experiment is gate-blocking — this validator always exits 0.

Usage:
    python -m autoresearch.observability.phase_validators.validate_phase_7 --include-expensive
    python -m autoresearch.observability.phase_validators.validate_phase_7 --only E7.1
    python -m autoresearch.observability.phase_validators.validate_phase_7 --only E7.2
    python -m autoresearch.observability.phase_validators.validate_phase_7 --only E7.3
    python -m autoresearch.observability.phase_validators.validate_phase_7 \\
        --only E7.2 --config experiments/configs/phase_7_smoke.yaml

Race-safe parallel launch:
    Three terminals can each run a single --only experiment simultaneously; they
    write to distinct output files (E7.N.table.md, E7.N.runs.csv, E7.N.summary.csv,
    phase_7_report_e7_N.json) so there are no write conflicts.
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
from autoresearch.observability.phase_validators.experiments_phase_7 import (  # noqa: E402
    ExperimentReport,
    run_e7_1,
    run_e7_2,
    run_e7_3,
    run_e7_4,
)

_EXPENSIVE = {"E7.1", "E7.2", "E7.3", "E7.4"}
_GATE_BLOCKING: set[str] = set()  # reporting experiments — never block CI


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
    parser = argparse.ArgumentParser(description="Phase 7 validator (thesis tables)")
    parser.add_argument(
        "--config",
        default=str(ROOT / "experiments" / "configs" / "phase_7.yaml"),
        help="Path to phase-7 YAML config",
    )
    parser.add_argument(
        "--only", nargs="*", default=None,
        help="Subset of experiment names to run, e.g. --only E7.2",
    )
    parser.add_argument(
        "--out", default=None,
        help=(
            "Path for JSON report. Defaults to phase_7_report.json for full runs "
            "or phase_7_report_<name>.json when --only selects a single experiment."
        ),
    )
    parser.add_argument(
        "--include-expensive", action="store_true",
        help="Run all experiments (all are expensive; required unless --only is used)",
    )
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")

    config_path = Path(args.config)
    if not config_path.exists():
        for fallback in [
            ROOT / "experiments" / "configs" / "phase_6_qualitative.yaml",
            ROOT / "experiments" / "configs" / "phase_5.yaml",
        ]:
            if fallback.exists():
                config_path = fallback
                print(f"[validator] phase_7.yaml not found; using {fallback.name}")
                break
        else:
            print("[validator] ERROR: no config file found at", args.config)
            return 1

    base_cfg = load_config(config_path)

    out_dir = ROOT / "experiments" / "results" / "phase_7"
    out_dir.mkdir(parents=True, exist_ok=True)

    runners = {
        "E7.1": lambda cfg: run_e7_1(cfg.model_copy(update={"run_id": "E7.1-main-results"})),
        "E7.2": lambda cfg: run_e7_2(cfg.model_copy(update={"run_id": "E7.2-policy-comparison"})),
        "E7.3": lambda cfg: run_e7_3(cfg.model_copy(update={"run_id": "E7.3-memory-ablation"})),
        "E7.4": lambda cfg: run_e7_4(cfg.model_copy(update={"run_id": "E7.4-full-budget"})),
    }
    only = set(args.only) if args.only else None

    # Determine output report path (race-safe: single-experiment runs get their own file).
    if args.out:
        out_path = Path(args.out)
    elif only and len(only) == 1:
        name = next(iter(only)).lower().replace(".", "_")
        out_path = ROOT / "experiments" / "results" / f"phase_7_report_{name}.json"
    else:
        out_path = ROOT / "experiments" / "results" / "phase_7_report.json"

    handler = get_langfuse_handler(base_cfg, "phase-7-validator")
    reports: list[ExperimentReport] = []

    for name, fn in runners.items():
        if only and name not in only:
            continue
        if not args.include_expensive and name in _EXPENSIVE and not (only and name in only):
            print(f"\n[validator] skipping {name} (expensive -- use --include-expensive)")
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
        print(f"[validator] {name} done in {wall:.0f}s — {'PASS' if r.passed else 'FAIL'}")

    _print_table(reports)

    # Write phase summary only for full runs (avoids racing on phase_7_summary.csv).
    if not only or len(only) > 1:
        write_phase_summary(7, reports, out_dir / "phase_7_summary.csv")

    # Write / merge report JSON.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict] = {}
    if out_path.exists():
        try:
            existing = {
                r["name"]: r
                for r in json.loads(out_path.read_text(encoding="utf-8")).get("reports", [])
            }
        except Exception:
            pass
    for r in reports:
        existing[r.name] = r.__dict__
    ordered = sorted(existing.values(), key=lambda r: r["name"])
    out_path.write_text(
        json.dumps({"reports": ordered}, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    print(f"\nReport: {out_path}")
    print("Thesis tables:")
    for name in (only or runners.keys()):
        table_path = out_dir / f"{name}.table.md"
        if table_path.exists():
            print(f"  {table_path}")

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
