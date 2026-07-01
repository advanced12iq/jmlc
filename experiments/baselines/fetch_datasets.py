"""Fetch anchor + sanity datasets from OpenML and cache as CSV.

Run once before any experiment.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

OUT_DIR = Path(__file__).resolve().parents[2] / "datasets" / "anchor"


SPECS = [
    {"name": "credit-g", "id": 31, "target": "class"},
    {"name": "diabetes", "id": 37, "target": "class"},
    {"name": "ionosphere", "id": 59, "target": "class"},
    {"name": "adult", "id": 1590, "target": "class"},
]


def fetch_one(spec: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{spec['name']}.csv"
    if out_path.exists():
        print(f"[skip] {out_path}")
        return out_path
    print(f"[fetch] OpenML id={spec['id']} -> {out_path}")
    ds = fetch_openml(data_id=spec["id"], as_frame=True, parser="auto")
    df = ds.frame.copy()
    # Some datasets store target under a custom name; normalize to spec['target']
    if spec["target"] not in df.columns:
        # Use ds.target_names if available
        target_name = ds.target_names[0] if ds.target_names else df.columns[-1]
        df = df.rename(columns={target_name: spec["target"]})
    df.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    for spec in SPECS:
        fetch_one(spec)


if __name__ == "__main__":
    main()
