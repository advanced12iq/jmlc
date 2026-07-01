"""Quick smoke-check for knowledge extraction against a real LLM.

Runs extract_knowledge() with synthetic traces — no graph, no evaluator, no dataset.
Takes ~5-15 seconds.

Usage:
    python tools/check_knowledge.py
    python tools/check_knowledge.py --config experiments/configs/phase_4.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make sure project root is on PYTHONPATH when run directly.
sys.path.insert(0, str(Path(__file__).parent.parent))

from autoresearch.config import load_config
from autoresearch.llm.client import build_llm
from autoresearch.memory.knowledge import KnowledgeStore
from autoresearch.memory.knowledge_extractor import extract_knowledge
from schemas.shared import KnowledgeExtractionResult, TaskSpec, Trace

_SYNTHETIC_TRACES = [
    Trace(
        iteration=1,
        parent_hash=None,
        child_hash="aaa",
        parent_score=0.80,
        child_score=0.81,
        child_score_ci=(0.79, 0.83),
        delta=0.01,
        success=True,
        wall_seconds=12.0,
        operator="improve",
    ),
    Trace(
        iteration=2,
        parent_hash="aaa",
        child_hash="bbb",
        parent_score=0.81,
        child_score=0.81,
        child_score_ci=(0.79, 0.83),
        delta=0.0,
        success=False,
        wall_seconds=11.0,
        operator="improve",
        error_type="IndentationError: unexpected indent",
    ),
    Trace(
        iteration=3,
        parent_hash="bbb",
        child_hash="ccc",
        parent_score=0.81,
        child_score=0.815,
        child_score_ci=(0.80, 0.83),
        delta=0.005,
        success=True,
        wall_seconds=10.0,
        operator="improve",
    ),
]

_TASK_SPEC = TaskSpec(
    task_type="binary_classification",
    metric="roc_auc",
    target_direction="maximize",
    dataset_id="test_dataset",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check knowledge extraction with real LLM")
    parser.add_argument(
        "--config",
        default="experiments/configs/phase_4.yaml",
        help="Path to AutoresearchConfig YAML",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"[ERROR] Config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    cfg = load_config(config_path)
    llm = build_llm(cfg)
    store = KnowledgeStore()

    print(f"Config : {config_path}")
    print(f"Model  : {cfg.llm.provider}/{cfg.llm.model}")
    print(f"Traces : {len(_SYNTHETIC_TRACES)} synthetic")
    print()
    print("Calling extract_knowledge() …")
    t0 = time.perf_counter()

    try:
        result: KnowledgeExtractionResult = extract_knowledge(
            recent_traces=_SYNTHETIC_TRACES,
            store=store,
            iteration=3,
            llm=llm,
            task_spec=_TASK_SPEC,
        )
    except Exception as exc:
        print(f"[FAIL] extract_knowledge raised: {exc}", file=sys.stderr)
        sys.exit(1)

    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s")
    print()

    if not result.new_items and not result.updated_confidences and not result.stale_item_ids:
        print("[WARN] Extraction returned empty result — LLM may have produced no items.")
        print("       Check stderr above for fallback errors.")
        sys.exit(1)

    print(f"new_items          : {len(result.new_items)}")
    print(f"updated_confidences: {len(result.updated_confidences)}")
    print(f"stale_item_ids     : {len(result.stale_item_ids)}")
    print()

    for item in result.new_items:
        print(f"  [{item.kind}|conf={item.confidence:.2f}|scope={item.scope}] {item.statement}")

    print()
    print("[OK] Knowledge extraction works.")


if __name__ == "__main__":
    main()
