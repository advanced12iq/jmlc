"""WisdomStore — persistent cross-run knowledge."""

from __future__ import annotations

import json
from pathlib import Path

from schemas.shared import KnowledgeItem, TaskSpec, WisdomItem


class WisdomStore:
    def __init__(self) -> None:
        self._items: list[WisdomItem] = []

    # ── persistence ──────────────────────────────────────────────────────────

    @classmethod
    def load(cls, path: Path) -> WisdomStore:
        store = cls()
        if not Path(path).exists():
            return store
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for raw in data.get("items", []):
            store._items.append(WisdomItem.model_validate(raw))
        return store

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {"items": [i.model_dump(mode="json") for i in self._items]}
        Path(path).write_text(
            json.dumps(payload, indent=2, default=str, ensure_ascii=False),
            encoding="utf-8",
        )

    # ── mutations ────────────────────────────────────────────────────────────

    def add(self, item: WisdomItem) -> None:
        self._items.append(item)

    # ── retrieval ────────────────────────────────────────────────────────────

    def retrieve(self, task_spec: TaskSpec) -> list[WisdomItem]:
        """Return wisdom items whose applicable_when is compatible with task_spec."""
        spec_dict = task_spec.model_dump()
        matched: list[WisdomItem] = []
        for item in self._items:
            if self._matches(item.applicable_when, spec_dict):
                matched.append(item)
        matched.sort(key=lambda i: i.confidence, reverse=True)
        return matched

    @staticmethod
    def _matches(applicable_when: dict, spec: dict) -> bool:
        for key, value in applicable_when.items():
            if key not in spec:
                continue
            spec_val = spec[key]
            if spec_val is None:
                continue
            # Range check for numeric max fields
            if key.endswith("_max") and isinstance(value, (int, float)):
                if spec_val > value:
                    return False
            elif spec_val != value:
                return False
        return True

    def to_knowledge_items(self, wisdom_items: list[WisdomItem], iteration: int = 0) -> list[KnowledgeItem]:
        """Convert wisdom items to KnowledgeItems for seeding a run's knowledge store."""
        out: list[KnowledgeItem] = []
        for w in wisdom_items:
            out.append(KnowledgeItem(
                kind="finding",
                statement=f"[wisdom] {w.statement}",
                confidence=w.confidence,
                scope="global",
                created_at_iteration=iteration,
                last_updated_iteration=iteration,
            ))
        return out

    def __len__(self) -> int:
        return len(self._items)
