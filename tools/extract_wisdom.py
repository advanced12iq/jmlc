"""CLI: extract wisdom from multiple knowledge.json files.

Usage:
    python tools/extract_wisdom.py \\
        --knowledge experiments/results/run_a/knowledge.json \\
                    experiments/results/run_b/knowledge.json \\
        --out experiments/results/wisdom.json \\
        --config experiments/configs/phase_4.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from autoresearch.config import load_config  # noqa: E402
from autoresearch.llm.client import build_llm  # noqa: E402
from autoresearch.memory.wisdom import WisdomStore  # noqa: E402
from autoresearch.memory.wisdom_extractor import extract_wisdom  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract wisdom from knowledge files")
    parser.add_argument(
        "--knowledge",
        nargs="+",
        required=True,
        metavar="FILE",
        help="Paths to knowledge.json files from multiple runs",
    )
    parser.add_argument("--out", required=True, help="Output wisdom.json path")
    parser.add_argument(
        "--config",
        default=str(ROOT / "experiments" / "configs" / "phase_4.yaml"),
        help="AutoresearchConfig YAML for LLM settings",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge extracted wisdom into an existing --out file instead of overwriting",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    llm = build_llm(cfg, None)

    knowledge_files = [Path(p) for p in args.knowledge]
    missing = [p for p in knowledge_files if not p.exists()]
    if missing:
        for p in missing:
            print(f"[extract_wisdom] ERROR: file not found: {p}")
        return 1

    print(f"[extract_wisdom] Processing {len(knowledge_files)} knowledge file(s)…")
    items = extract_wisdom(knowledge_files, llm)
    print(f"[extract_wisdom] Extracted {len(items)} wisdom item(s).")

    out_path = Path(args.out)
    store: WisdomStore
    if args.merge and out_path.exists():
        store = WisdomStore.load(out_path)
        print(f"[extract_wisdom] Merging into existing {out_path} ({len(store)} items).")
    else:
        store = WisdomStore()

    for item in items:
        store.add(item)

    store.save(out_path)
    print(f"[extract_wisdom] Saved {len(store)} total wisdom items → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
