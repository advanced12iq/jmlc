"""Mirror every Langfuse-bound artifact to disk under
experiments/results/<run_id>/.

Langfuse is *view*; disk is *source of truth*.

Full candidate code is persisted **only** to disk under candidates/<hash>.py;
Langfuse receives only the hash + path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autoresearch.memory.traces import append_trace
from schemas.shared import Candidate, KnowledgeItem, Trace


class ArtifactWriter:
    def __init__(self, run_dir: Path, translator_llm=None):
        self.run_dir = Path(run_dir)
        self.candidates_dir = self.run_dir / "candidates"
        self.traces_path = self.run_dir / "traces.jsonl"
        self.report_path = self.run_dir / "report.json"
        self.baseline_path = self.run_dir / "baseline.json"
        self.config_path = self.run_dir / "config.json"
        self.knowledge_path = self.run_dir / "knowledge.jsonl"
        self.knowledge_snapshot_path = self.run_dir / "knowledge.json"
        self.translator_llm = translator_llm
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.candidates_dir.mkdir(parents=True, exist_ok=True)

    def write_candidate(self, candidate: Candidate) -> Path:
        path = self.candidates_dir / f"{candidate.code_hash}.py"
        if not path.exists():
            path.write_text(candidate.code, encoding="utf-8")
        return path

    def write_rationale(self, code_hash: str, rationale: str) -> Path | None:
        if not rationale:
            return None
        path = self.candidates_dir / f"{code_hash}.rationale.txt"
        if not path.exists():
            text_to_write = rationale
            if self.translator_llm is not None:
                from autoresearch.llm.translate import translate_en_to_ru  # noqa: PLC0415
                text_to_write = translate_en_to_ru(rationale, self.translator_llm)
            path.write_text(text_to_write, encoding="utf-8")
        return path

    def append_trace(self, trace: Trace) -> None:
        append_trace(self.traces_path, trace)

    def write_baseline(self, payload: dict[str, Any]) -> None:
        tmp_path = self.baseline_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        tmp_path.replace(self.baseline_path)

    def write_config_snapshot(self, snapshot: dict[str, Any]) -> None:
        self.config_path.write_text(
            json.dumps(snapshot, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )

    def write_report(self, payload: dict[str, Any]) -> None:
        self.report_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )

    def append_knowledge_item(self, item: KnowledgeItem) -> None:
        self.knowledge_path.parent.mkdir(parents=True, exist_ok=True)
        with self.knowledge_path.open("a", encoding="utf-8") as f:
            f.write(item.model_dump_json() + "\n")

    def write_knowledge_snapshot(self, snapshot: dict[str, Any]) -> None:
        self.knowledge_snapshot_path.write_text(
            json.dumps(snapshot, indent=2, default=str, ensure_ascii=False),
            encoding="utf-8",
        )
