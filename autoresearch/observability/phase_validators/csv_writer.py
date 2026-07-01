"""CSV and Markdown artifact writer for ExperimentReport instances."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .experiments import ExperimentReport


def write_experiment_artifacts(report: ExperimentReport, out_dir: Path) -> None:
    """Write per-experiment artifacts to out_dir.

    Writes up to three files:
    - <name>.md           if description_ru is set
    - <name>.runs.csv     if runs is a non-empty list
    - <name>.summary.csv  if summary is a non-empty dict

    Crashed/skipped reports (no description_ru, runs, or summary) produce no files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    name = report.name

    if report.description_ru:
        result_label = "PASS" if report.passed else "FAIL"
        md_lines = [
            f"# Эксперимент {name}",
            "",
            report.description_ru,
            "",
            f"**Критерий:** {report.criterion}",
            "",
            f"**Результат:** {result_label}",
        ]
        (out_dir / f"{name}.md").write_text("\n".join(md_lines), encoding="utf-8")

    if report.runs:
        _write_dicts_to_csv(out_dir / f"{name}.runs.csv", report.runs)

    if report.summary:
        _write_dicts_to_csv(out_dir / f"{name}.summary.csv", [report.summary])


def write_phase_summary(phase: int, reports: list[ExperimentReport], out_path: Path) -> None:
    """Write phase_N_summary.csv with one row per report.

    Columns: name, description_ru, passed, criterion, key_metric, key_metric_value, wall_seconds.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in reports:
        desc_first_line = ""
        if r.description_ru:
            for line in r.description_ru.splitlines():
                stripped = line.strip()
                if stripped:
                    desc_first_line = stripped
                    break

        key_metric_value: object = ""
        if r.summary and r.key_metric and r.key_metric in r.summary:
            key_metric_value = r.summary[r.key_metric]

        rows.append({
            "name": r.name,
            "description_ru": desc_first_line,
            "passed": r.passed,
            "criterion": r.criterion,
            "key_metric": r.key_metric or "",
            "key_metric_value": key_metric_value,
            "wall_seconds": r.details.get("wall_seconds", ""),
        })

    if rows:
        _write_dicts_to_csv(out_path, rows)


def _write_dicts_to_csv(path: Path, rows: list[dict]) -> None:
    """Write a list of flat dicts to a CSV file (utf-8-sig, union of all keys as columns)."""
    if not rows:
        return
    seen: dict[str, None] = {}
    for row in rows:
        for k in row:
            seen[k] = None
    fieldnames = list(seen)

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
