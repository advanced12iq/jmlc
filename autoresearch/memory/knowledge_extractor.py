"""LLM-driven knowledge extraction from recent traces.

Tries structured output first (function-calling models); falls back to asking the
LLM to emit a JSON code block, then parses it manually. This covers providers like
GigaChat that don't support structured output / function calling.
"""

from __future__ import annotations

import json
import re
import sys
from typing import TYPE_CHECKING

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable

from autoresearch.llm.prompts import KNOWLEDGE_EXTRACTION_PROMPT
from autoresearch.memory.knowledge import KnowledgeStore
from schemas.shared import KnowledgeExtractionResult, KnowledgeItem, TaskSpec, Trace

if TYPE_CHECKING:
    from autoresearch.state.tree import SolutionTree

_JSON_BLOCK = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)

_MAX_CODE_LINES = 300


def _truncate_code(code: str, max_lines: int = _MAX_CODE_LINES) -> str:
    lines = code.splitlines()
    if len(lines) <= max_lines:
        return code
    kept = lines[:max_lines]
    kept.append(f"# ... ({len(lines) - max_lines} more lines truncated)")
    return "\n".join(kept)


def _resolve_module_name(node_id: str | None, tree: SolutionTree | None) -> str | None:
    if node_id is None or tree is None:
        return None
    sol = tree.nodes.get(node_id)
    if sol is None:
        return None
    if sol.modules:
        return list(sol.modules.keys())[-1]
    return None


def _compact_history(
    traces: list[Trace],
    tree: SolutionTree | None,
    last_n_codes: int,
) -> str:
    """Build a rich history string for the LLM extractor.

    Always emits a metadata row per trace (iter/operator/module/scores/delta/success/error).
    For the last `last_n_codes` traces that have a node_id and eval success,
    also appends the full candidate code (glue_code + modules) from the SolutionTree.
    """
    # ── metadata rows ────────────────────────────────────────────────────────
    rows = []
    for t in traces:
        module = _resolve_module_name(t.node_id, tree)
        row: dict = {
            "iter": t.iteration,
            "operator": t.operator,
            "module": module,
            "parent_score": round(t.parent_score, 5) if t.parent_score is not None else None,
            "child_score": round(t.child_score, 5) if t.success else None,
            "delta": round(t.delta, 5) if t.delta is not None else None,
            "success": t.success,
            "eval_mode": t.eval_mode,
        }
        if t.error_type:
            row["error"] = t.error_type
        rows.append(row)

    metadata_str = json.dumps(rows, ensure_ascii=False)

    # ── code blocks for last N successful iterations ──────────────────────────
    if tree is None or last_n_codes <= 0:
        return f"=== Iteration history (metadata) ===\n{metadata_str}"

    code_parts: list[str] = []
    # Walk traces in reverse, pick last N with node_id and success.
    candidates = [t for t in reversed(traces) if t.node_id and t.success]
    for t in candidates[:last_n_codes]:
        sol = tree.nodes.get(t.node_id)  # type: ignore[arg-type]
        if sol is None:
            continue
        parent_score_str = f"{t.parent_score:.5f}" if t.parent_score is not None else "N/A"
        child_score_str = f"{t.child_score:.5f}" if t.success else "N/A"
        delta_str = f"+{t.delta:.5f}" if t.delta and t.delta > 0 else (f"{t.delta:.5f}" if t.delta is not None else "N/A")
        module_str = _resolve_module_name(t.node_id, tree) or "whole-file"

        header = (
            f"--- iter={t.iteration} module={module_str} "
            f"parent_score={parent_score_str} → child_score={child_score_str} "
            f"delta={delta_str} ---"
        )

        # Assemble code: modules first, then glue_code if no modules.
        if sol.modules:
            code_sections = []
            for mod_name, mod_code in sol.modules.items():
                code_sections.append(f"# == MODULE: {mod_name} ==\n{_truncate_code(mod_code)}")
            assembled = "\n\n".join(code_sections)
        else:
            assembled = _truncate_code(sol.glue_code)

        code_parts.append(f"{header}\n```python\n{assembled}\n```")

    code_section = (
        "\n\n=== Recent successful candidates (full code, most recent last) ===\n\n"
        + "\n\n".join(reversed(code_parts))
        if code_parts else ""
    )

    return f"=== Iteration history (metadata) ===\n{metadata_str}{code_section}"


def _compact_store(store: KnowledgeStore) -> str:
    items = [i for i in store._items.values() if not i.soft_deleted]
    if not items:
        return "(empty)"
    rows = []
    for i in items:
        rows.append(f"[{i.item_id[:8]}] [{i.kind}|conf={i.confidence:.2f}] {i.statement}")
    return "\n".join(rows)


def _parse_text_response(text: str) -> KnowledgeExtractionResult:
    """Parse a KnowledgeExtractionResult from a raw text/JSON response."""
    m = _JSON_BLOCK.search(text)
    raw_json = m.group(1).strip() if m else text.strip()

    raw_json = re.sub(r",\s*([}\]])", r"\1", raw_json)

    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        braces = re.search(r"\{.*\}", raw_json, re.DOTALL)
        if not braces:
            return KnowledgeExtractionResult()
        try:
            data = json.loads(braces.group(0))
        except Exception:
            return KnowledgeExtractionResult()

    try:
        return KnowledgeExtractionResult.model_validate(data)
    except Exception:
        return KnowledgeExtractionResult()


_TEXT_FALLBACK_SUFFIX = """

Respond with a single JSON code block (```json ... ```) with this exact structure:
{
  "new_items": [
    {
      "kind": "finding|hypothesis|failure",
      "statement": "one sentence naming a specific code element (hyperparameter, library, function, feature)",
      "confidence": 0.7,
      "scope": "global|module",
      "module_name": null
    }
  ],
  "updated_confidences": {},
  "stale_item_ids": []
}

Output ONLY the JSON code block. No prose.
"""


def extract_knowledge(
    *,
    recent_traces: list[Trace],
    store: KnowledgeStore,
    iteration: int,
    llm: Runnable,
    task_spec: TaskSpec,
    tree: SolutionTree | None = None,
    last_n_codes: int = 3,
) -> KnowledgeExtractionResult:
    """Call LLM to distil structured knowledge from recent_traces.

    Returns KnowledgeExtractionResult; does NOT mutate the store — caller applies it.
    Tries structured output (function_calling) first; falls back to text-based JSON parsing.
    Passes full candidate code from the SolutionTree for the last `last_n_codes` successful iters.
    """
    tagged_llm = llm.with_config({
        "run_name": "knowledge_extraction",
        "tags": ["operation=knowledge_extraction"],
    })

    history = _compact_history(recent_traces, tree, last_n_codes)

    prompt = KNOWLEDGE_EXTRACTION_PROMPT.format(
        task=task_spec.model_dump_json(),
        n_traces=len(recent_traces),
        traces_summary=history,
        existing_knowledge=_compact_store(store),
    )

    result: KnowledgeExtractionResult | None = None

    # Attempt 1: function_calling method — less strict schema requirements than
    # the default JSON schema / structured output mode (avoids Azure 400 errors
    # for Optional fields that generate anyOf in the schema).
    try:
        chain = tagged_llm.with_structured_output(
            KnowledgeExtractionResult, method="function_calling"
        )
        raw = chain.invoke(prompt)
        if isinstance(raw, KnowledgeExtractionResult):
            result = raw
        else:
            result = KnowledgeExtractionResult.model_validate(raw)
    except Exception as exc:
        print(
            f"[knowledge] structured output failed (falling back to text): {exc}",
            file=sys.stderr,
        )

    # Attempt 2: text-based fallback — ask for a JSON code block.
    if result is None:
        try:
            response = tagged_llm.invoke(prompt + _TEXT_FALLBACK_SUFFIX)
            if isinstance(response, BaseMessage):
                text = response.content if isinstance(response.content, str) else str(response.content)
            else:
                text = str(response)
            result = _parse_text_response(text)
        except Exception as exc2:
            print(
                f"[knowledge] text fallback also failed: {exc2}",
                file=sys.stderr,
            )
            return KnowledgeExtractionResult()

    # Trust LLM-assigned confidence (clamp only to valid range [0.05, 0.95]).
    clamped_items: list[KnowledgeItem] = []
    for item in result.new_items:
        item = item.model_copy(
            update={
                "confidence": max(0.05, min(0.95, item.confidence)),
                "created_at_iteration": iteration,
                "last_updated_iteration": iteration,
            }
        )
        clamped_items.append(item)

    return KnowledgeExtractionResult(
        new_items=clamped_items,
        updated_confidences=result.updated_confidences,
        stale_item_ids=result.stale_item_ids,
    )
