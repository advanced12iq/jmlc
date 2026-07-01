"""Aggregate the E7.4 experiment into a reproducible impact table.

E7.4 is the full-budget confirmation run (Sberbank Housing, 50 iterations, beam-2,
sibling history, 5 seeds) implemented in
``autoresearch.observability.phase_validators.experiments_phase_7.run_e7_4``.

This script reads the artifact that the phase-7 validator writes, recomputes the
mean / std / best RMSE and the 95% confidence interval of the mean *from the raw
per-seed scores*, and prints a Markdown table plus a one-line verdict on whether
the baseline RMSE falls outside that interval. Nothing is hard-coded — every
number is derived from the saved run, so the table stays honest if the experiment
is re-run.

Usage::

    python -m experiments.aggregate_impact
    python -m experiments.aggregate_impact --report path/to/phase_7_report_e7_4.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "experiments" / "results"
EXPERIMENT = "E7.4"
METRIC = "RMSE"  # E7.4 evaluates Sberbank Housing — lower is better.

# Two-sided Student-t 95% critical values keyed by degrees of freedom (n - 1).
# Small-sample CI of the mean; large samples fall back to the normal quantile.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}

REPRODUCE_CMD = (
    "uv run python -m "
    "autoresearch.observability.phase_validators.validate_phase_7 --only E7.4"
)


def _candidate_json_paths(explicit: str | None) -> list[Path]:
    if explicit:
        return [Path(explicit)]
    return [
        RESULTS / "phase_7_report_e7_4.json",
        RESULTS / "phase_7_report.json",
    ]


def _to_float(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _load_from_json(path: Path) -> dict | None:
    data = json.loads(path.read_text(encoding="utf-8"))
    for rep in data.get("reports", []):
        if rep.get("name") != EXPERIMENT:
            continue
        summary = rep.get("summary") or {}
        runs = rep.get("runs") or []
        scores = [s for s in (_to_float(r.get("best_score")) for r in runs) if s is not None]
        return {
            "baseline": _to_float(summary.get("baseline_score")),
            "scores": scores,
            "diversity": _to_float(summary.get("diversity")),
            "source": path,
        }
    return None


def _load_from_csv() -> dict | None:
    runs_csv = RESULTS / "phase_7" / f"{EXPERIMENT}.runs.csv"
    summary_csv = RESULTS / "phase_7" / f"{EXPERIMENT}.summary.csv"
    if not runs_csv.exists() or not summary_csv.exists():
        return None
    with summary_csv.open(encoding="utf-8-sig", newline="") as f:
        summary_row = next(csv.DictReader(f), {})
    with runs_csv.open(encoding="utf-8-sig", newline="") as f:
        scores = [s for s in (_to_float(row.get("best_score")) for row in csv.DictReader(f))
                  if s is not None]
    return {
        "baseline": _to_float(summary_row.get("baseline_score")),
        "scores": scores,
        "diversity": _to_float(summary_row.get("diversity")),
        "source": runs_csv.parent,
    }


def load_impact(explicit_report: str | None) -> dict | None:
    for path in _candidate_json_paths(explicit_report):
        if path.exists():
            loaded = _load_from_json(path)
            if loaded and loaded["scores"]:
                return loaded
    csv_loaded = _load_from_csv()
    if csv_loaded and csv_loaded["scores"]:
        return csv_loaded
    return None


def ci95(scores: list[float]) -> tuple[float, float, float, float]:
    """Return (mean, std, ci_low, ci_high) for the mean of *scores*."""
    n = len(scores)
    mean = statistics.mean(scores)
    if n < 2:
        return mean, 0.0, mean, mean
    std = statistics.stdev(scores)
    t = _T95.get(n - 1, 1.96)
    half = t * std / math.sqrt(n)
    return mean, std, mean - half, mean + half


def _pct_drop(baseline: float, value: float) -> float:
    """Relative reduction of *value* vs *baseline* (positive = improvement, RMSE down)."""
    return (baseline - value) / baseline * 100.0


def render(data: dict) -> str:
    scores = data["scores"]
    baseline = data["baseline"]
    diversity = data["diversity"]
    mean, std, low, high = ci95(scores)
    best = min(scores)

    rows = [
        (f"Базовое решение ({METRIC}, меньше лучше)",
         f"{baseline:.4f}" if baseline is not None else "N/A"),
        (f"Средний {METRIC} +- std", f"{mean:.4f} +- {std:.4f}"),
        (f"Лучший {METRIC}", f"{best:.4f}"),
        ("95% ДИ среднего", f"[{low:.4f}, {high:.4f}]"),
        ("N сидов", str(len(scores))),
    ]
    if diversity is not None:
        rows.append(("Diversity (edit ratio)", f"{diversity:.4f}"))
    if baseline is not None:
        rows.append(("Улучшение, среднее", f"{_pct_drop(baseline, mean):+.1f}%"))
        rows.append(("Улучшение, лучшее", f"{_pct_drop(baseline, best):+.1f}%"))

    lines = [
        f"## Impact — {EXPERIMENT}: Sberbank Housing, 50 итераций, {len(scores)} сидов",
        "",
        "| Показатель | Значение |",
        "| --- | --- |",
    ]
    lines += [f"| {label} | {value} |" for label, value in rows]
    lines.append("")

    if baseline is not None:
        outside = not (low <= baseline <= high)
        verdict = (
            f"Базовый RMSE {baseline:.4f} **вне** 95% ДИ среднего "
            f"[{low:.4f}, {high:.4f}] — улучшение статистически устойчиво."
            if outside else
            f"Базовый RMSE {baseline:.4f} попадает в 95% ДИ среднего "
            f"[{low:.4f}, {high:.4f}] — улучшение в пределах шума."
        )
        lines.append(f"**Вывод.** {verdict}")
        lines.append("")
    lines.append(f"_Источник: {data['source']}_")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate the E7.4 Sberbank Housing run into an impact table."
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Explicit path to a phase-7 JSON report (default: search experiments/results/).",
    )
    args = parser.parse_args(argv)

    # Emit UTF-8 so the Markdown table stays valid when piped to a file on a
    # cp1251 (Windows) console; ignore if stdout/stderr can't be reconfigured.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    data = load_impact(args.report)
    if data is None:
        print(
            "Артефакт E7.4 не найден.\n"
            "Сначала сгенерируй прогон (дорого, ~50 итераций × 5 сидов):\n\n"
            f"    {REPRODUCE_CMD}\n\n"
            "Затем повтори эту команду — таблица соберётся из "
            "experiments/results/phase_7_report_e7_4.json.",
            file=sys.stderr,
        )
        return 1

    print(render(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
