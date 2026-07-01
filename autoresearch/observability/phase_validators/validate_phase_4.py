"""Phase 4 validator.

Runs E4.1–E4.8, aggregates results, posts to Langfuse under tag `phase=4`,
prints a green/red table, exits non-zero on gate-blocking failures.

Gate-blocking: E4.7 (phase-3 regression).
Diagnostic only: E4.1–E4.6, E4.8.

Compute-expensive experiments are SKIPPED by default.
Pass --include-expensive to run them (requires hours of compute).

Usage:
    python -m autoresearch.observability.phase_validators.validate_phase_4
    python -m autoresearch.observability.phase_validators.validate_phase_4 --only E4.7
    python -m autoresearch.observability.phase_validators.validate_phase_4 --include-expensive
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
from autoresearch.observability.phase_validators.experiments_phase_4 import (  # noqa: E402
    ExperimentReport,
    run_e4_1,
    run_e4_2,
    run_e4_3,
    run_e4_4,
    run_e4_5,
    run_e4_6,
    run_e4_7,
    run_e4_8,
)

# Experiments that require significant compute (real LLM + evaluator).
_EXPENSIVE = {"E4.1", "E4.2", "E4.3", "E4.4", "E4.5", "E4.6", "E4.8"}
# Gate-blocking: failure here means Phase 4 is not closed.
_GATE_BLOCKING = {"E4.7"}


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
    parser = argparse.ArgumentParser(description="Phase 4 validator")
    parser.add_argument(
        "--config",
        default=str(ROOT / "experiments" / "configs" / "phase_4.yaml"),
        help="Path to phase-4 YAML config (falls back to phase_3.yaml if missing)",
    )
    parser.add_argument(
        "--only", nargs="*", default=None,
        help="Subset of experiment names to run, e.g. E4.7",
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "experiments" / "results" / "phase_4_report.json"),
    )
    parser.add_argument(
        "--include-expensive", action="store_true",
        help="Also run compute-expensive experiments E4.1–E4.6, E4.8",
    )
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")

    config_path = Path(args.config)
    if not config_path.exists():
        for fallback in [
            ROOT / "experiments" / "configs" / "phase_3.yaml",
            ROOT / "experiments" / "configs" / "phase_1.yaml",
        ]:
            if fallback.exists():
                config_path = fallback
                print(f"[validator] phase_4.yaml not found; using {fallback.name}")
                break
        else:
            print("[validator] ERROR: no config file found at", args.config)
            return 1

    base_cfg = load_config(config_path)

    out_dir = ROOT / "experiments" / "results" / "phase_4"
    out_dir.mkdir(parents=True, exist_ok=True)

    runners = {
        "E4.1": lambda cfg: run_e4_1(cfg.model_copy(update={"run_id": "E4.1-knowledge-effect"})),
        "E4.2": lambda cfg: run_e4_2(cfg.model_copy(update={"run_id": "E4.2-freq-sweep"})),
        "E4.3": lambda cfg: run_e4_3(cfg),
        "E4.4": lambda cfg: run_e4_4(cfg.model_copy(update={"run_id": "E4.4-wisdom-transfer"})),
        "E4.5": lambda cfg: run_e4_5(cfg.model_copy(update={"run_id": "E4.5-wisdom-degradation"})),
        "E4.6": lambda cfg: run_e4_6(cfg),
        "E4.7": lambda cfg: run_e4_7(cfg),
        "E4.8": lambda cfg: run_e4_8(cfg.model_copy(update={"run_id": "E4.8-sanity"})),
    }
    only = set(args.only) if args.only else None

    handler = get_langfuse_handler(base_cfg, "phase-4-validator")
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
    write_phase_summary(4, reports, out_dir / "phase_4_summary.csv")

    out_path = Path(args.out)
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
