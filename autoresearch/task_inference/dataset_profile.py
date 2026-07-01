"""Build a compact dataset profile from baseline code + CSV/parquet file.

The profile is injected into operator prompts so the LLM can reason about
columns, types, cardinalities, and value distributions without guessing.
Uses df.head(5) + df.describe(include='all') — no LLM involved.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# ── path extraction ─────────────────────────────────────────────────────────

_JOIN_BLOCK = re.compile(
    r"(?:DATA_PATH|DATA_DIR|data_path|data_dir)\s*=\s*os\.path\.join\s*\([^)]+\)",
    re.DOTALL | re.IGNORECASE,
)
_LITERAL_BLOCK = re.compile(
    r'(?:DATA_PATH|DATA_DIR|data_path|data_dir)\s*=\s*["\']([^"\'\\]+)["\']',
    re.IGNORECASE,
)
_QUOTED = re.compile(r'["\']([^"\'\\]+)["\']')


def _extract_data_path(code: str, project_root: Path) -> Path | None:
    """Extract the dataset path from baseline code.

    Handles both legacy `os.path.join(ROOT, "datasets", ...)` form and the new
    hardcoded literal form `DATA_PATH = "/abs/path/dataset.csv"`.
    """
    # New: hardcoded absolute/relative literal.
    for m in _LITERAL_BLOCK.finditer(code):
        candidate = Path(m.group(1))
        if not candidate.is_absolute():
            candidate = project_root.joinpath(candidate)
        if candidate.exists():
            return candidate

    # Legacy: os.path.join pattern.
    for m in _JOIN_BLOCK.finditer(code):
        parts = _QUOTED.findall(m.group(0))
        parts = [p for p in parts if "AUTORESEARCH" not in p and "/" not in p or "." in p or p.startswith("datasets")]
        if not parts:
            continue
        candidate = project_root.joinpath(*parts)
        if candidate.exists():
            return candidate
        if len(parts) > 1 and project_root.joinpath(*parts[:-1]).is_dir():
            return project_root.joinpath(*parts[:-1])
    return None


# ── dataframe loader ─────────────────────────────────────────────────────────

def _load_dataframe(path: Path, target_column: str | None, nrows: int) -> pd.DataFrame | None:
    """Load a dataframe from a file or directory, handling TabRed multi-file layout."""
    if path.is_file():
        if path.suffix == ".parquet":
            df = pd.read_parquet(path)
            if len(df) > nrows:
                df = df.sample(n=nrows, random_state=0)
            return df
        else:
            return pd.read_csv(path, nrows=nrows)

    if path.is_dir():
        # TabRed-style layout: X_num.parquet + X_bin.parquet (+ X_cat.parquet) + Y.parquet
        x_files = sorted(path.glob("X_*.parquet"))
        y_file = path / "Y.parquet"
        if x_files:
            parts = [pd.read_parquet(f) for f in x_files]
            df = pd.concat(parts, axis=1)
            if y_file.exists():
                y = pd.read_parquet(y_file)
                col_name = target_column or y.columns[0]
                df[col_name] = y.iloc[:, 0].values
            if len(df) > nrows:
                df = df.sample(n=nrows, random_state=0)
            return df

        # Fallback: first CSV or parquet in directory
        for ext in ("*.parquet", "*.csv", "*.csv.gz"):
            files = sorted(path.glob(ext))
            if files:
                return _load_dataframe(files[0], target_column, nrows)

    return None


# ── profile builder ──────────────────────────────────────────────────────────

def build_dataset_profile(
    baseline_code: str,
    project_root: Path,
    target_column: str | None = None,
    nrows: int = 20_000,
) -> str:
    """Return a profile string (head + describe), or '' on any error."""
    try:
        raw_path = _extract_data_path(baseline_code, project_root)
        if raw_path is None:
            return ""

        df = _load_dataframe(raw_path, target_column, nrows)
        if df is None:
            return ""

        n_rows, n_cols = df.shape

        target_note = f"  Target column: {target_column}" if target_column and target_column in df.columns else ""

        head_str = df.head(5).to_string()
        desc_str = df.describe(include="all").T.to_string()

        return (
            f"Rows (sample): {n_rows:,}   Columns: {n_cols}{target_note}\n\n"
            f"### head(5)\n{head_str}\n\n"
            f"### describe()\n{desc_str}"
        )

    except Exception:
        return ""
