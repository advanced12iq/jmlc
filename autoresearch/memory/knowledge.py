"""KnowledgeStore — in-memory store with optional JSONL persistence."""

from __future__ import annotations

import difflib
from pathlib import Path

from schemas.shared import KnowledgeItem

_DEDUP_THRESHOLD = 0.85


def _is_near_duplicate(a: str, b: str) -> bool:
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= _DEDUP_THRESHOLD


class KnowledgeStore:
    def __init__(self, persist_path: Path | None = None) -> None:
        self._items: dict[str, KnowledgeItem] = {}
        self._persist_path = persist_path

    # ── mutations ────────────────────────────────────────────────────────────

    def add(self, item: KnowledgeItem) -> bool:
        """Add item to the store. Returns False (and merges) if a near-duplicate exists."""
        for existing in self._items.values():
            if existing.soft_deleted or existing.kind != item.kind:
                continue
            if _is_near_duplicate(existing.statement, item.statement):
                # Merge: nudge confidence up, bump recency.
                new_conf = min(0.95, (existing.confidence + item.confidence) / 2 + 0.05)
                self._items[existing.item_id] = existing.model_copy(
                    update={
                        "confidence": new_conf,
                        "last_updated_iteration": item.created_at_iteration,
                        "times_referenced": existing.times_referenced + 1,
                    }
                )
                return False
        self._items[item.item_id] = item
        return True

    def update_confidence(self, item_id: str, new_conf: float, iteration: int = 0) -> None:
        if item_id not in self._items:
            return
        clamped = max(0.05, min(0.95, new_conf))
        item = self._items[item_id]
        self._items[item_id] = item.model_copy(
            update={"confidence": clamped, "last_updated_iteration": iteration}
        )

    def soft_delete(self, item_id: str) -> None:
        if item_id in self._items:
            self._items[item_id] = self._items[item_id].model_copy(
                update={"soft_deleted": True}
            )

    def maybe_gc(self, current_iteration: int, cfg_stale_iters: int, cfg_conf_threshold: float) -> None:
        """Soft-delete items that haven't been updated for stale_iters and are low-confidence."""
        for item_id, item in list(self._items.items()):
            if item.soft_deleted:
                continue
            stale = (current_iteration - item.last_updated_iteration) >= cfg_stale_iters
            if stale and item.confidence < cfg_conf_threshold:
                self.soft_delete(item_id)

    # ── retrieval ────────────────────────────────────────────────────────────

    def retrieve(
        self,
        *,
        module: str | None,
        top_k: int = 5,
        include_failures: bool = True,
    ) -> list[KnowledgeItem]:
        active = [i for i in self._items.values() if not i.soft_deleted]
        if not include_failures:
            active = [i for i in active if i.kind != "failure"]
        relevant = [
            i for i in active
            if i.scope == "global" or i.module_name == module
        ]
        relevant.sort(key=lambda i: i.confidence, reverse=True)
        return relevant[:top_k]

    def format_for_prompt(self, items: list[KnowledgeItem]) -> str:
        if not items:
            return "(no relevant findings yet)"
        lines = []
        for item in items:
            lines.append(
                f"[{item.kind}|conf={item.confidence:.2f}] {item.statement}"
            )
        return "\n".join(lines)

    # ── persistence ──────────────────────────────────────────────────────────

    def append_to_jsonl(self, item: KnowledgeItem) -> None:
        if self._persist_path is None:
            return
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        with self._persist_path.open("a", encoding="utf-8") as f:
            f.write(item.model_dump_json() + "\n")

    def snapshot_to_json(self) -> dict:
        return {
            "items": [i.model_dump(mode="json") for i in self._items.values()],
        }

    # ── misc ─────────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return sum(1 for i in self._items.values() if not i.soft_deleted)
