"""Append-only JSONL trace log + replay."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from schemas.shared import Trace


def append_trace(jsonl_path: Path, trace: Trace) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(trace.model_dump_json() + "\n")


def read_traces(jsonl_path: Path) -> list[Trace]:
    if not jsonl_path.exists():
        return []
    out: list[Trace] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(Trace.model_validate_json(line))
    return out


def replay(jsonl_path: Path) -> Iterable[Trace]:
    if not jsonl_path.exists():
        return
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        yield Trace.model_validate_json(line)
