"""Tools for the ReAct baseline-generator agent.

Each `make_*` helper returns a LangChain `@tool`-decorated callable whose
closures capture the per-run dataset path, output directory, evaluator config,
etc. so the tools can be safely re-imported across runs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from autoresearch.evaluator.factory import make_base_evaluator

# Sentinel returned by write_final_baseline; the agent's caller inspects the
# tool messages and treats this as a terminal signal.
WRITE_FINAL_SENTINEL = "__BASELINE_FINALIZED__"

# Required contract checks on candidate code before subprocess execution. The
# regexes are deliberately loose — we just want to catch obvious omissions.
# Allow both regular and raw string literals (r"..." / r'...') and any content
# (including escaped backslashes) inside the quotes.
_DATA_PATH_LITERAL = re.compile(
    r'DATA_PATH\s*=\s*r?(["\'])((?:\\.|(?!\1).)*)\1'
)
_FINAL_PRINT = re.compile(
    r'print\s*\(\s*json\.dumps\s*\(\s*\{\s*["\']score["\']'
)


def _normalize_for_compare(path_str: str) -> str:
    """Compare paths in a forgiving way (case + slash direction)."""
    try:
        return str(Path(path_str).resolve()).replace("\\", "/").lower()
    except Exception:
        return path_str.replace("\\", "/").lower()


def _load_dataframe(dataset_path: Path, nrows: int = 5000) -> pd.DataFrame:
    """Load a sample of the dataset for inspection. Read CSV/Parquet."""
    suffix = dataset_path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        df = pd.read_parquet(dataset_path)
        if len(df) > nrows:
            df = df.sample(n=nrows, random_state=0)
        return df
    if suffix in (".csv", ".tsv", ".txt"):
        sep = "\t" if suffix == ".tsv" else ","
        return pd.read_csv(dataset_path, nrows=nrows, sep=sep)
    if suffix in (".json", ".jsonl"):
        return pd.read_json(dataset_path, lines=suffix == ".jsonl", nrows=nrows if suffix == ".jsonl" else None)
    # Fallback: try CSV.
    return pd.read_csv(dataset_path, nrows=nrows)


def _profile_dataset(dataset_path: Path) -> str:
    if not dataset_path.exists():
        return f"ERROR: dataset path does not exist: {dataset_path}"
    df = _load_dataframe(dataset_path)
    n_rows, n_cols = df.shape

    parts: list[str] = []
    parts.append(f"Shape (sample): {n_rows:,} rows × {n_cols} columns")
    parts.append(f"Source file: {dataset_path}")
    parts.append("")
    parts.append("### dtypes")
    parts.append(df.dtypes.to_string())
    parts.append("")
    parts.append("### head(5)")
    parts.append(df.head(5).to_string())
    parts.append("")
    parts.append("### describe(include='all')")
    parts.append(df.describe(include="all").T.to_string())
    parts.append("")

    missing = df.isna().sum()
    missing = missing[missing > 0]
    if len(missing):
        parts.append("### missing-value counts")
        parts.append(missing.to_string())
    else:
        parts.append("### missing-value counts: none")
    parts.append("")

    obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if obj_cols:
        parts.append("### value_counts (top 10) for object/categorical columns")
        for col in obj_cols[:8]:  # cap to keep output bounded
            parts.append(f"\n-- {col} --")
            parts.append(df[col].value_counts(dropna=False).head(10).to_string())

    # Low-cardinality int columns are likely targets.
    int_cols = df.select_dtypes(include="integer").columns.tolist()
    candidate_targets = [c for c in int_cols if df[c].nunique(dropna=False) <= 20]
    if candidate_targets:
        parts.append("\n### candidate target columns (low-cardinality integer)")
        for col in candidate_targets[:5]:
            parts.append(f"\n-- {col} --")
            parts.append(df[col].value_counts(dropna=False).head(10).to_string())

    return "\n".join(parts)


def _validate_contract(code: str, dataset_path: str) -> str | None:
    """Return None on success, or a human-readable error message."""
    m = _DATA_PATH_LITERAL.search(code)
    if not m:
        return (
            "Missing `DATA_PATH = \"...\"` literal at module scope. "
            f"You MUST hardcode the dataset path exactly as: DATA_PATH = \"{dataset_path}\""
        )
    # Group 2 is the inner content of the literal; resolve escape sequences as
    # Python would. encode/decode unicode_escape handles \\ → \ and \U → unicode.
    raw = m.group(2)
    try:
        resolved = raw.encode("utf-8").decode("unicode_escape")
    except UnicodeDecodeError:
        resolved = raw

    if _normalize_for_compare(resolved) != _normalize_for_compare(dataset_path):
        return (
            f"DATA_PATH literal `{resolved}` does not match the required path `{dataset_path}`. "
            "Replace it verbatim."
        )
    if not _FINAL_PRINT.search(code):
        return (
            "Missing the required final stdout line. Last line must be exactly:\n"
            "  print(json.dumps({\"score\": <float>, \"fold_scores\": [<floats>]}))"
        )
    return None


def make_inspect_dataset_tool(dataset_path: Path):
    @tool("inspect_dataset")
    def _inspect_dataset() -> str:  # type: ignore[misc]
        """Return a compact text profile of the dataset (shape, columns, dtypes, head, describe, missing values, value counts).

        Call this once at the start to understand the schema and pick a target column.
        """
        try:
            return _profile_dataset(dataset_path)
        except Exception as exc:  # noqa: BLE001
            return f"ERROR while profiling dataset: {exc!r}"

    return _inspect_dataset


def make_evaluate_baseline_tool(
    dataset_path: str,
    k_folds: int,
    timeout_seconds: float,
    eval_mode: str,
):
    evaluator = make_base_evaluator(k_folds=k_folds, timeout_seconds=timeout_seconds)

    @tool("evaluate_baseline")
    def _evaluate_baseline(code: str) -> str:  # type: ignore[misc]
        """Run a candidate baseline.py through the autoresearch subprocess evaluator.

        Args:
            code: Full Python source of the candidate baseline. Must satisfy the
                required contract (hardcoded DATA_PATH literal, final
                json.dumps({"score":..., "fold_scores":[...]}) line, etc.).

        Returns:
            JSON string with keys: ok (bool), score (float | null),
            fold_scores (list), stderr (string, truncated), wall_seconds (float).
        """
        contract_err = _validate_contract(code, dataset_path)
        if contract_err is not None:
            return json.dumps({
                "ok": False,
                "score": None,
                "fold_scores": [],
                "stderr": f"CONTRACT VIOLATION: {contract_err}",
                "wall_seconds": 0.0,
            })

        result = evaluator.evaluate(code, mode=eval_mode)
        return json.dumps({
            "ok": bool(result.ok),
            "score": None if result.score != result.score else float(result.score),  # NaN -> None
            "fold_scores": list(result.fold_scores),
            "stderr": (result.stderr or "")[-2000:],
            "wall_seconds": float(result.wall_seconds),
        })

    return _evaluate_baseline


def make_write_final_baseline_tool(
    output_path: Path,
    dataset_path: str,
    state: dict,
):
    """Closure also writes the committed code into `state["final_code"]` so the
    agent driver can read it back without re-parsing tool messages."""

    @tool("write_final_baseline")
    def _write_final_baseline(code: str) -> str:  # type: ignore[misc]
        """Commit the given code as the final baseline.py and end the agent loop.

        Only call this AFTER evaluate_baseline has returned ok=true with a finite
        score. After this tool runs, do not call any more tools — your turn ends.

        Args:
            code: Full Python source of the final baseline (must satisfy contract).

        Returns:
            A short status string. The presence of the sentinel is what stops the loop.
        """
        contract_err = _validate_contract(code, dataset_path)
        if contract_err is not None:
            return f"REJECTED — contract violation: {contract_err}. Fix and call evaluate_baseline first, then retry."

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(code, encoding="utf-8")
        state["final_code"] = code
        state["final_path"] = str(output_path)
        return f"OK — wrote {output_path}. {WRITE_FINAL_SENTINEL}"

    return _write_final_baseline


def build_tools(
    *,
    dataset_path: Path,
    output_path: Path,
    k_folds: int,
    timeout_seconds: float,
    eval_mode: str,
) -> tuple[list[Callable], dict]:
    """Build the three ReAct tools and a mutable state dict for the caller."""
    state: dict = {"final_code": None, "final_path": None}
    tools = [
        make_inspect_dataset_tool(dataset_path),
        make_evaluate_baseline_tool(
            dataset_path=str(dataset_path),
            k_folds=k_folds,
            timeout_seconds=timeout_seconds,
            eval_mode=eval_mode,
        ),
        make_write_final_baseline_tool(
            output_path=output_path,
            dataset_path=str(dataset_path),
            state=state,
        ),
    ]
    return tools, state
