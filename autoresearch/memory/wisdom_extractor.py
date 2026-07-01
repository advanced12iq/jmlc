"""Offline wisdom extraction from multiple knowledge.json files."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.runnables import Runnable

from autoresearch.llm.prompts import WISDOM_EXTRACTION_PROMPT
from schemas.shared import WisdomItem


def _summarize_knowledge_file(path: Path) -> str:
    """Return a compact text summary of one knowledge.json file."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        return f"(unreadable: {exc})"
    items = data.get("items", [])
    if not items:
        return "(no knowledge items)"
    lines = [f"  Run: {path.parent.name}"]
    for i in items:
        if i.get("soft_deleted"):
            continue
        lines.append(
            f"  [{i.get('kind','?')}|conf={i.get('confidence',0):.2f}] {i.get('statement','?')}"
        )
    return "\n".join(lines)


def extract_wisdom(knowledge_files: list[Path], llm: Runnable) -> list[WisdomItem]:
    """Offline: read N knowledge.json files, LLM → list[WisdomItem]."""
    summaries = []
    for path in knowledge_files:
        summaries.append(_summarize_knowledge_file(Path(path)))

    prompt = WISDOM_EXTRACTION_PROMPT.format(
        n_runs=len(knowledge_files),
        knowledge_summaries="\n\n".join(summaries),
    )

    tagged_llm = llm.with_config({
        "run_name": "wisdom_extraction",
        "tags": ["operation=wisdom_extraction"],
    })

    class _WisdomList:
        items: list[WisdomItem]

    from pydantic import BaseModel

    class WisdomExtractionResult(BaseModel):
        items: list[WisdomItem] = []

    chain = tagged_llm.with_structured_output(WisdomExtractionResult)
    try:
        result = chain.invoke(prompt)
        if not isinstance(result, WisdomExtractionResult):
            result = WisdomExtractionResult.model_validate(result)
        return result.items
    except Exception:
        return []
