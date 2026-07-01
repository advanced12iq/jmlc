"""Vendored subset of tabred preprocessing utilities.

Only the minimal save_dataset / load_dataset needed by preprocess.py and anchor_baseline.py.
No dependency on the tabred package at runtime.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def save_dataset(
    name: str,
    task_type: str,
    data: dict[str, pd.DataFrame],
    splits: dict[str, dict[str, list[int]]],
    out_dir: Path,
) -> None:
    """Write X_num, X_bin, X_cat, X_meta, Y parquets and splits.json to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for part_name, df in data.items():
        df.to_parquet(out_dir / f"{part_name}.parquet", index=False)
    meta = {"name": name, "task_type": task_type, "splits": splits}
    (out_dir / "splits.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_splits(data_dir: Path) -> dict[str, dict[str, list[int]]]:
    meta = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    return meta["splits"]
