"""Pure improve operators — no LangGraph dependency.

Tested in isolation; graph nodes simply forward state into these functions.
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable

from autoresearch.llm.prompts import (
    _MODULE_FOCUS,
    IMPROVE_PROMPT,
    MODULE_IMPROVE_PROMPT,
)
from schemas.shared import Candidate, OperatorResult, TaskSpec, Trace

# When a sampled improvement is byte-identical (after normalization) to the
# parent, retry once with a stronger anti-identity instruction. Empirically the
# bare `improve` operator returns the baseline as its "improvement" in ~97% of
# runs on the current prompt — this guard cuts that off.
_IDENTITY_RETRY_NOTE = (
    "\n\n## CRITICAL\n"
    "Your previous attempt returned the parent code byte-for-byte. That is NOT "
    "a valid improvement. You MUST pick a concrete direction from the taxonomy "
    "(A/B/C/D) and modify the pipeline — change the model class, wrap the "
    "target, add missing-indicators, add a stacking layer, or apply a domain "
    "trick. Do NOT print the parent again."
)


def _normalize_for_identity(code: str) -> str:
    """Strip whitespace-only differences so cosmetic edits aren't treated as identity."""
    return "\n".join(line.rstrip() for line in (code or "").strip().splitlines())

if TYPE_CHECKING:
    from autoresearch.state.solution import Solution
    from autoresearch.state.tree import SolutionTree


# Phase 5: dict shape used by sibling/ancestor history formatters.
#   {"delta": float|None, "success": bool|None, "rationale": str, "operator": str}
PriorAttempt = dict


_CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def strip_code_fence(text: str) -> str:
    """Extract the first triple-backtick code block; fall back to raw text."""
    if not text:
        return ""
    m = _CODE_BLOCK.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()


def parse_rationale_and_code(text: str) -> tuple[str, str]:
    """Split LLM output into (rationale_before_fence, code_inside_fence).

    Returns ("", "") for empty input. If no fence found: ("", text.strip()).
    """
    if not text:
        return "", ""
    m = _CODE_BLOCK.search(text)
    if m:
        rationale = text[: m.start()].strip()
        code = m.group(1).strip()
        return rationale, code
    return "", text.strip()


def summarize_traces(traces: list[Trace]) -> str:
    if not traces:
        return "(no prior iterations)"
    lines = []
    for t in traces:
        outcome = "+" if t.success else "-"
        delta = f"{t.delta:+.4f}" if t.delta is not None else "n/a"
        lines.append(
            f"  iter={t.iteration} {outcome} child_score={t.child_score:.4f} delta={delta}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Phase 5: collectors and formatters for sibling / ancestor attempts.
# ---------------------------------------------------------------------------


def _truncate_rationale(text: str, max_chars: int = 240) -> str:
    text = (text or "").strip().replace("\n", " ")
    if len(text) > max_chars:
        return text[: max_chars - 1].rstrip() + "…"
    return text or "(no rationale recorded)"


def collect_sibling_attempts(
    tree: SolutionTree | None,
    parent_solution_id: str | None,
) -> list[dict]:
    """Return prior children of `parent_solution_id` formatted as attempt dicts.

    Each entry: {"delta": float|None, "success": bool|None, "rationale": str}.
    The current iteration's child is not yet in the tree at improve-time, so all
    returned entries correspond to siblings already evaluated.
    """
    if tree is None or parent_solution_id is None:
        return []
    parent_node = tree.nodes.get(parent_solution_id)
    if parent_node is None:
        return []
    parent_score = parent_node.score
    out: list[dict] = []
    for child_id in tree.children.get(parent_solution_id, []):
        child = tree.nodes.get(child_id)
        if child is None:
            continue
        delta = None
        success: bool | None = None
        if child.score is not None and parent_score is not None:
            delta = child.score - parent_score
            success = delta > 0
        out.append(
            {
                "delta": delta,
                "child_score": child.score,
                "success": success,
                "rationale": child.rationale or "",
            }
        )
    return out


def collect_ancestor_attempts(
    tree: SolutionTree | None,
    parent_solution_id: str | None,
) -> list[dict]:
    """Return ancestors of `parent_solution_id` (excluding the root and the parent itself).

    Each ancestor entry describes the step that produced THAT ancestor from its
    own parent (delta vs grand-parent, rationale stored on the ancestor).
    Ordered root-first so the prompt reads chronologically.
    """
    if tree is None or parent_solution_id is None:
        return []
    path = tree.path_to_root(parent_solution_id)  # [parent_id, ..., root_id]
    if len(path) <= 2:
        return []
    # Drop parent itself (path[0]) and root (path[-1]); reverse to root-first.
    interior = list(reversed(path[1:-1]))
    out: list[dict] = []
    for node_id in interior:
        node = tree.nodes.get(node_id)
        if node is None:
            continue
        grand = tree.nodes.get(node.parent_id) if node.parent_id else None
        delta = None
        if node.score is not None and grand is not None and grand.score is not None:
            delta = node.score - grand.score
        out.append(
            {
                "delta": delta,
                "child_score": node.score,
                "rationale": node.rationale or "",
            }
        )
    return out


def format_branch_history(ancestors: list[dict]) -> str:
    """Format ancestor list as plain-text bullets for the prompt."""
    if not ancestors:
        return "(no ancestor history — parent is the baseline or close to it)"
    lines: list[str] = []
    for i, a in enumerate(ancestors, start=1):
        delta = a.get("delta")
        delta_str = f"{delta:+.4f}" if delta is not None else "n/a"
        rationale = _truncate_rationale(a.get("rationale", ""))
        lines.append(f"  step {i}: delta={delta_str} \"{rationale}\"")
    return "\n".join(lines)


def format_sibling_attempts(siblings: list[dict]) -> str:
    """Format sibling list as plain-text bullets for the prompt.

    Framing: rather than telling the model "do not repeat", we list the
    directions already explored and explicitly instruct it to pick a DIFFERENT
    direction from the taxonomy. Returning the parent unchanged is forbidden.
    """
    if not siblings:
        return (
            "(no prior attempts on this parent yet — you are the first; "
            "still: do NOT return the parent unchanged — pick a direction from the taxonomy below)"
        )
    lines: list[str] = []
    for i, s in enumerate(siblings, start=1):
        delta = s.get("delta")
        delta_str = f"{delta:+.4f}" if delta is not None else "n/a"
        success = s.get("success")
        if success is True:
            tag = "OK"
        elif success is False:
            tag = "FAIL"
        else:
            tag = "????"
        rationale = _truncate_rationale(s.get("rationale", ""))
        lines.append(f"  attempt {i}: delta={delta_str} {tag} \"{rationale}\"")
    lines.append(
        "  → These directions are ALREADY EXPLORED. Pick a DIFFERENT direction "
        "(A/B/C/D) from the taxonomy below; returning the parent code unchanged "
        "is NOT a valid response."
    )
    return "\n".join(lines)


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # langchain may return a list of content parts
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(part.get("text", ""))
            else:
                parts.append(str(part))
        return "".join(parts)
    return str(content)


def improve_result(
    *,
    parent: Candidate,
    parent_score: float,
    task_spec: TaskSpec,
    recent_traces: list[Trace],
    llm: Runnable,
    knowledge_context: str = "",
    sibling_attempts: list[dict] | None = None,
    ancestor_attempts: list[dict] | None = None,
    dataset_path: str = "",
) -> OperatorResult:
    """Wrapper around improve() that returns OperatorResult (for phase-1 contract)."""
    t0 = time.perf_counter()
    tokens_in = 0
    tokens_out = 0
    rationale = ""
    new_code = parent.code
    try:
        prompt = IMPROVE_PROMPT.format(
            task=task_spec.model_dump_json(exclude={"dataset_profile"}),
            dataset_profile=task_spec.dataset_profile or "(profile unavailable)",
            notes=task_spec.notes or "(none)",
            parent_score=parent_score,
            direction=task_spec.target_direction,
            parent_code=parent.code,
            dataset_path=dataset_path or "(unknown — keep DATA_PATH unchanged)",
            knowledge_context=knowledge_context or "(no relevant findings yet)",
            recent=summarize_traces(recent_traces[-5:]),
            branch_history=format_branch_history(ancestor_attempts or []),
            sibling_attempts=format_sibling_attempts(sibling_attempts or []),
        )

        parent_norm = _normalize_for_identity(parent.code)
        # One retry: if the first sample is byte-identical to the parent, re-prompt
        # with an explicit "you returned identity, pick a real direction" note.
        for attempt in range(2):
            prompt_to_send = prompt if attempt == 0 else (prompt + _IDENTITY_RETRY_NOTE)
            response = llm.invoke(prompt_to_send)

            if isinstance(response, BaseMessage):
                text = _content_to_text(response.content)
                usage = getattr(response, "usage_metadata", None)
                if usage:
                    tokens_in += usage.get("input_tokens", 0) or 0
                    tokens_out += usage.get("output_tokens", 0) or 0
            else:
                text = _content_to_text(response)

            rationale, candidate_code = parse_rationale_and_code(text)
            if not candidate_code:
                # No code block at all — keep parent and stop (retry won't help).
                new_code = parent.code
                break

            if _normalize_for_identity(candidate_code) == parent_norm:
                # Identity output. Retry once; on second identity, accept it.
                if attempt == 0:
                    continue
                new_code = candidate_code
                break

            new_code = candidate_code
            break

        wall = time.perf_counter() - t0

    except Exception as exc:
        wall = time.perf_counter() - t0
        return OperatorResult(
            new_code=parent.code,
            operator_name="improve",
            parent_solution_ids=[parent.code_hash],
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            wall_time_s=wall,
            error=repr(exc),
        )

    return OperatorResult(
        new_code=new_code,
        operator_name="improve",
        parent_solution_ids=[parent.code_hash],
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        wall_time_s=wall,
        rationale=rationale,
    )


def improve_module_result(
    *,
    parent: Candidate,
    parent_solution: Solution,
    selected_module: str,
    parent_score: float,
    task_spec: TaskSpec,
    recent_traces: list[Trace],
    llm: Runnable,
    knowledge_context: str = "",
    sibling_attempts: list[dict] | None = None,
    ancestor_attempts: list[dict] | None = None,
    dataset_path: str = "",
) -> tuple[OperatorResult, Solution]:
    """Improve a single module of parent_solution.

    Returns (OperatorResult, new_solution) where:
    - OperatorResult.new_code = assembled code of the new solution
    - new_solution = Solution with the updated module
    """
    from autoresearch.state.serializer import serialize
    from autoresearch.state.solution import Solution

    t0 = time.perf_counter()
    tokens_in = 0
    tokens_out = 0

    module_code = parent_solution.modules.get(selected_module, "")
    other_summary = "\n".join(
        f"- `{n}`: {len(c.splitlines())} lines"
        for n, c in parent_solution.modules.items()
        if n != selected_module
    ) or "(none)"

    def _make_fallback_solution() -> Solution:
        return Solution(
            modules=dict(parent_solution.modules),
            glue_code=parent_solution.glue_code,
            parent_id=parent_solution.solution_id,
        )

    try:
        module_focus = _MODULE_FOCUS.get(selected_module, "direction A/B/C/D — choose what fits best")
        prompt = MODULE_IMPROVE_PROMPT.format(
            task=task_spec.model_dump_json(exclude={"dataset_profile"}),
            dataset_profile=task_spec.dataset_profile or "(profile unavailable)",
            notes=task_spec.notes or "(none)",
            parent_score=parent_score,
            direction=task_spec.target_direction,
            module_name=selected_module,
            module_focus=module_focus,
            module_code=module_code,
            other_modules_summary=other_summary,
            glue_code=parent_solution.glue_code,
            dataset_path=dataset_path or "(unknown — keep DATA_PATH unchanged)",
            knowledge_context=knowledge_context or "(no relevant findings yet)",
            recent=summarize_traces(recent_traces[-5:]),
            branch_history=format_branch_history(ancestor_attempts or []),
            sibling_attempts=format_sibling_attempts(sibling_attempts or []),
        )

        module_norm = _normalize_for_identity(module_code)
        rationale = ""
        new_module_code = module_code
        for attempt in range(2):
            prompt_to_send = prompt if attempt == 0 else (prompt + _IDENTITY_RETRY_NOTE)
            response = llm.invoke(prompt_to_send)

            if isinstance(response, BaseMessage):
                text = _content_to_text(response.content)
                usage = getattr(response, "usage_metadata", None)
                if usage:
                    tokens_in += usage.get("input_tokens", 0) or 0
                    tokens_out += usage.get("output_tokens", 0) or 0
            else:
                text = _content_to_text(response)

            rationale, candidate_module = parse_rationale_and_code(text)
            if not candidate_module:
                new_module_code = module_code
                break

            if _normalize_for_identity(candidate_module) == module_norm:
                if attempt == 0:
                    continue
                new_module_code = candidate_module
                break

            new_module_code = candidate_module
            break

        wall = time.perf_counter() - t0

        new_modules = dict(parent_solution.modules)
        new_modules[selected_module] = new_module_code
        new_solution = Solution(
            modules=new_modules,
            glue_code=parent_solution.glue_code,
            parent_id=parent_solution.solution_id,
        )
        new_code = serialize(new_solution)

    except Exception as exc:
        wall = time.perf_counter() - t0
        fallback = _make_fallback_solution()
        op = OperatorResult(
            new_code=serialize(fallback),
            operator_name="improve",
            parent_solution_ids=[parent.code_hash],
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            wall_time_s=wall,
            error=repr(exc),
        )
        return op, fallback

    op = OperatorResult(
        new_code=new_code,
        operator_name="improve",
        parent_solution_ids=[parent.code_hash],
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        wall_time_s=wall,
        rationale=rationale,
    )
    return op, new_solution


def improve(
    *,
    parent: Candidate,
    parent_score: float,
    task_spec: TaskSpec,
    recent_traces: list[Trace],
    llm: Runnable,
    dataset_path: str = "",
) -> Candidate:
    prompt = IMPROVE_PROMPT.format(
        task=task_spec.model_dump_json(exclude={"dataset_profile"}),
        dataset_profile=task_spec.dataset_profile or "(profile unavailable)",
        notes=task_spec.notes or "(none)",
        parent_score=parent_score,
        direction=task_spec.target_direction,
        parent_code=parent.code,
        dataset_path=dataset_path or "(unknown — keep DATA_PATH unchanged)",
        knowledge_context="(no relevant findings yet)",
        recent=summarize_traces(recent_traces[-5:]),
        branch_history="(no ancestor history — parent is the baseline or close to it)",
        sibling_attempts="(no prior attempts on this parent yet — you are the first)",
    )
    response = llm.invoke(prompt)
    if isinstance(response, BaseMessage):
        text = _content_to_text(response.content)
    else:
        text = _content_to_text(response)

    new_code = strip_code_fence(text)
    if not new_code:
        # Fall back to parent — keeps the loop progressing without crashing.
        new_code = parent.code

    return Candidate(
        code=new_code,
        parent_hash=parent.code_hash,
        iteration=parent.iteration + 1,
    )
