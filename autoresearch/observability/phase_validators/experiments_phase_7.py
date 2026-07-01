"""Runners for E7.1–E7.3. Each returns an ExperimentReport.

E7.1 (expensive): Main results across 3 datasets (Diabetes, Ionosphere, Sberbank Housing)
  × 5 seeds using the phase-6 qualitative-winner config.
  Table columns: Dataset | Baseline score | Final score (mean) | Delta (mean +- std) | N seeds | Metric

E7.2 (expensive): Search-policy comparison on Sberbank Housing.
  Policies: greedy (linear), beam-2, beam-3, UCB (tree).
  Table columns: Policy | Mean metric +- std | Best metric |
                 Successful cand. (mean +- std) | Iters to best (mean +- std)

E7.3 (expensive): Memory ablation on Sberbank Housing.
  Arms: no-memory, knowledge-every-3, knowledge-every-5, sibling-history-only, all-enabled.
  Table columns: Memory configuration | Mean metric +- std | N seeds
"""

from __future__ import annotations

import concurrent.futures
import os
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_BASELINES_DIR = ROOT / "experiments" / "baselines"

from .experiments import ExperimentReport  # noqa: E402
from .experiments_phase_5 import _sibling_edit_distance_mean  # noqa: E402

# ---------------------------------------------------------------------------
# Dataset registry
# (baseline_file, metric_name, direction)
# ---------------------------------------------------------------------------

_DATASETS: dict[str, tuple[str, str, str]] = {
    "Diabetes": ("sanity_a_baseline.py", "roc_auc", "maximize"),
    "Ionosphere": ("sanity_b_baseline.py", "roc_auc", "maximize"),
    "Sberbank Housing": ("anchor_baseline.py", "RMSE", "minimize"),
}

# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt_mean_std(values: list[float]) -> str:
    """Format list of floats as 'mean +- std' with 4 decimal places."""
    if not values:
        return "N/A"
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) >= 2 else 0.0
    return f"{mean:.4f} +- {std:.4f}"


def _fmt_mean_std_int(values: list[int | float]) -> str:
    """Format integer-valued list as 'mean +- std' with 1 decimal place."""
    if not values:
        return "N/A"
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) >= 2 else 0.0
    return f"{mean:.1f} +- {std:.1f}"


def _signed_delta(baseline: float, final: float, direction: str) -> float:
    """Positive = improvement in the metric's favorable direction."""
    if direction == "maximize":
        return final - baseline
    else:  # minimize
        return baseline - final


def _best(values: list[float], direction: str) -> float:
    """Return the favorable extreme (max for maximize, min for minimize)."""
    if not values:
        return float("nan")
    return max(values) if direction == "maximize" else min(values)


# ---------------------------------------------------------------------------
# Per-trace helpers (operate on final state from graph.invoke)
# ---------------------------------------------------------------------------

def _count_successful(final: object) -> int:
    """Count successful candidate improvements across all traces."""
    if final is None or not hasattr(final, "get"):
        return 0
    return sum(
        1 for t in (final.get("traces") or []) if getattr(t, "success", False)
    )


def _iters_to_best(final: object, direction: str) -> int:
    """Return the iteration index at which the best score was first achieved.

    Returns 0 when there are no successful traces (no improvement found).
    On ties (multiple iterations with the same best score) returns the earliest.
    """
    if final is None or not hasattr(final, "get"):
        return 0
    traces = [t for t in (final.get("traces") or []) if getattr(t, "success", False)]
    if not traces:
        return 0
    best_score = _best(
        [getattr(t, "child_score", float("-inf") if direction == "maximize" else float("inf")) for t in traces],
        direction,
    )
    for t in sorted(traces, key=lambda t: getattr(t, "iteration", 0)):
        if getattr(t, "child_score", None) == best_score:
            return getattr(t, "iteration", 0)
    return 0


# ---------------------------------------------------------------------------
# Parallel task runner
# ---------------------------------------------------------------------------

def _run_one_seed_task(
    cfg_and_seed: tuple,
) -> tuple[float | None, object | None]:
    """Run a single (cfg, baseline_code, run_id) triple and return (best_score, final)."""
    import sys
    import traceback

    cfg, baseline_code, run_id = cfg_and_seed
    from autoresearch.graph.build import build_autoresearch_subgraph, initial_state
    from autoresearch.observability.langfuse_callback import get_langfuse_handler
    try:
        graph = build_autoresearch_subgraph(cfg)
        handler = get_langfuse_handler(cfg, run_id)
        invoke_cfg: dict = {
            "configurable": {"thread_id": run_id},
            "recursion_limit": 250,
        }
        if handler:
            invoke_cfg["callbacks"] = [handler]
        final = graph.invoke(initial_state(cfg, baseline_code, run_id), config=invoke_cfg)
        return final.get("best_score"), final
    except Exception:
        print(f"\n[E7][FAIL] task {run_id} raised:", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        return None, None


def _run_tasks_parallel(
    tasks: list[tuple],  # (cfg, baseline_code, run_id, key)
) -> dict[str, list[tuple[float | None, object | None]]]:
    """Run tasks in parallel; results grouped by key.

    max_workers is capped by the AUTORESEARCH_MAX_WORKERS env var so callers
    can partition a fixed thread budget across multiple processes.

    Returns: {key: [(best_score, final), ...]}  (order within key = submission order)
    """
    max_workers_env = os.environ.get("AUTORESEARCH_MAX_WORKERS")
    max_workers = int(max_workers_env) if max_workers_env else len(tasks)

    results_ordered: list[tuple[str, float | None, object | None]] = []
    triples = [(cfg, code, run_id) for cfg, code, run_id, _ in tasks]
    keys = [key for _, _, _, key in tasks]

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_one_seed_task, t) for t in triples]
        # Wait for all; preserve submission order so per-seed indexing is stable.
        for i, fut in enumerate(futures):
            score, final = fut.result()
            results_ordered.append((keys[i], score, final))

    grouped: dict[str, list[tuple[float | None, object | None]]] = {}
    for key, score, final in results_ordered:
        grouped.setdefault(key, []).append((score, final))
    return grouped


# ---------------------------------------------------------------------------
# Markdown table writer
# ---------------------------------------------------------------------------

def _write_table_md(
    path: Path,
    columns: list[str],
    rows: list[list[str]],
    caption: str = "",
) -> None:
    """Write a GitHub-Markdown table to *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    header = "| " + " | ".join(columns) + " |"
    lines = [header, sep]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    if caption:
        lines.append("")
        lines.append(f"*{caption}*")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Baseline evaluation and code patching helpers
# ---------------------------------------------------------------------------

def _patch_file_based_root(code: str) -> str:
    """Replace Path(__file__).resolve().parents[2] with the real project root.

    The experiments/baselines/ scripts locate the project root via
    Path(__file__).resolve().parents[2]. When SubprocessEvaluator writes the
    code to a temp file, __file__ resolves to the temp directory, not the
    project root. Patch the source so it always finds the real root regardless
    of where the temp file lives.
    """
    root_repr = repr(str(ROOT))
    return code.replace(
        "Path(__file__).resolve().parents[2]",
        f"Path({root_repr})",
    )


def _eval_baseline_direct(baseline_path: Path, cfg) -> float | None:
    """Evaluate a baseline by running its file directly (preserves __file__ path).

    Runs the script at its actual location so Path(__file__).resolve() returns
    the real project path rather than a temp-dir path.
    """
    import json
    import os
    import subprocess
    import sys as _sys

    env = os.environ.copy()
    env["AUTORESEARCH_EVAL_MODE"] = "full"
    env["AUTORESEARCH_K_FOLDS"] = str(cfg.k_folds)

    try:
        proc = subprocess.run(
            [_sys.executable, str(baseline_path)],
            capture_output=True,
            text=True,
            env=env,
            timeout=cfg.eval_timeout_seconds,
            cwd=str(ROOT),
        )
    except subprocess.TimeoutExpired:
        print(
            f"\n[E7][FAIL] baseline eval timed out ({cfg.eval_timeout_seconds}s): {baseline_path.name}",
            file=_sys.stderr,
        )
        _sys.stderr.flush()
        return None

    if proc.returncode != 0:
        print(
            f"\n[E7][FAIL] baseline eval returned code {proc.returncode}: {baseline_path.name}",
            file=_sys.stderr,
        )
        if proc.stderr.strip():
            print("[E7][FAIL] stderr:", proc.stderr[-2000:], file=_sys.stderr)
        if proc.stdout.strip():
            print("[E7][FAIL] stdout:", proc.stdout[-500:], file=_sys.stderr)
        _sys.stderr.flush()
        return None

    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        print(
            f"\n[E7][FAIL] baseline eval produced no output: {baseline_path.name}",
            file=_sys.stderr,
        )
        _sys.stderr.flush()
        return None

    try:
        payload = json.loads(lines[-1])
        return float(payload["score"])
    except Exception as exc:
        print(
            f"\n[E7][FAIL] baseline eval: could not parse score from last line"
            f" ({exc}): {baseline_path.name}\n  last line: {lines[-1]!r}",
            file=_sys.stderr,
        )
        _sys.stderr.flush()
        return None


# ---------------------------------------------------------------------------
# E7.1 — Main results across 3 datasets
# ---------------------------------------------------------------------------

def run_e7_1(cfg) -> ExperimentReport:
    """Main results: 3 datasets x 5 seeds using the phase-7 base config."""
    seeds = cfg.seeds

    # Build all tasks upfront so they all run in parallel.
    tasks: list[tuple] = []
    dataset_meta: dict[str, dict] = {}  # name -> {baseline_code, metric, direction, baseline_score}

    for ds_name, (baseline_file, metric, direction) in _DATASETS.items():
        baseline_path = _BASELINES_DIR / baseline_file
        if not baseline_path.exists():
            dataset_meta[ds_name] = {"error": f"baseline not found: {baseline_file}"}
            continue
        # Run directly for baseline eval (preserves __file__ resolution).
        baseline_score = _eval_baseline_direct(baseline_path, cfg)
        # Patch __file__-based root so the code also works inside SubprocessEvaluator
        # (which writes it to a temp file where __file__ would resolve incorrectly).
        baseline_code = _patch_file_based_root(baseline_path.read_text(encoding="utf-8"))
        dataset_meta[ds_name] = {
            "baseline_code": baseline_code,
            "metric": metric,
            "direction": direction,
            "baseline_score": baseline_score,
        }
        for seed in seeds:
            run_id = f"E7.1-{ds_name.replace(' ', '_')}-seed{seed}"
            c = cfg.model_copy(update={"run_id": run_id, "seeds": [seed]})
            tasks.append((c, baseline_code, run_id, ds_name))

    grouped = _run_tasks_parallel(tasks)

    runs: list[dict] = []
    summary: dict = {}
    table_rows: list[list[str]] = []
    all_deltas_positive = True

    for ds_name, (_, metric, direction) in _DATASETS.items():
        meta = dataset_meta.get(ds_name, {})
        if "error" in meta:
            table_rows.append([ds_name, "ERROR", "ERROR", "ERROR", str(len(seeds)), metric])
            all_deltas_positive = False
            continue

        baseline_score = meta.get("baseline_score")
        pairs = grouped.get(ds_name, [])
        best_scores = [s for s, _ in pairs if s is not None]

        if baseline_score is None or not best_scores:
            table_rows.append([ds_name, str(baseline_score), "N/A", "N/A", str(len(seeds)), metric])
            all_deltas_positive = False
            continue

        deltas = [_signed_delta(baseline_score, s, direction) for s in best_scores]
        mean_final = statistics.mean(best_scores)
        delta_mean = statistics.mean(deltas)
        delta_std = statistics.stdev(deltas) if len(deltas) >= 2 else 0.0

        direction_arrow = "up" if direction == "maximize" else "down"
        metric_label = f"{metric} ({direction_arrow})"
        delta_str = f"{delta_mean:.4f} +- {delta_std:.4f}"
        final_str = f"{mean_final:.4f}"
        baseline_str = f"{baseline_score:.4f}"

        table_rows.append([ds_name, baseline_str, final_str, delta_str, str(len(best_scores)), metric_label])

        if delta_mean < 0:
            all_deltas_positive = False

        # Per-seed rows for .runs.csv
        for i, (s, _) in enumerate(pairs):
            if s is not None:
                d = _signed_delta(baseline_score, s, direction)
                runs.append({
                    "dataset": ds_name,
                    "seed": seeds[i] if i < len(seeds) else i,
                    "metric": metric,
                    "direction": direction,
                    "baseline_score": baseline_score,
                    "best_score": s,
                    "delta": d,
                })

        summary[f"{ds_name}_baseline"] = baseline_score
        summary[f"{ds_name}_final_mean"] = mean_final
        summary[f"{ds_name}_delta_mean"] = delta_mean
        summary[f"{ds_name}_delta_std"] = delta_std
        summary[f"{ds_name}_n_seeds"] = len(best_scores)
        summary[f"{ds_name}_metric"] = metric

    # Write thesis table
    out_dir = ROOT / "experiments" / "results" / "phase_7"
    _write_table_md(
        out_dir / "E7.1.table.md",
        columns=["Dataset", "Baseline score", "Final score (mean)", "Delta (mean +- std)", "N seeds", "Metric"],
        rows=table_rows,
        caption="N=5 seeds for all rows. Delta is positive when final score improves over baseline.",
    )

    passed = all_deltas_positive and bool(runs)
    return ExperimentReport(
        "E7.1",
        passed,
        (
            f"main results across 3 datasets; "
            f"all deltas positive={all_deltas_positive}; "
            f"n_runs={len(runs)}"
        ),
        {"dataset_meta": {k: {kk: vv for kk, vv in v.items() if kk != "baseline_code"}
                          for k, v in dataset_meta.items()}},
        description_ru=(
            "Основные результаты по трём датасетам: Diabetes, Ionosphere, Sberbank Housing.\n"
            "Конфиг: phase_6_qualitative (beam_k=2, aggressive ensemble, use_sibling_history=true).\n"
            "Первичный критерий: среднее delta >= 0 для всех датасетов (нет регрессии).\n"
            "Таблица: Dataset | Baseline score | Final score (mean) | Delta (mean +- std) | N seeds | Metric"
        ),
        runs=runs,
        summary=summary,
        key_metric="Sberbank Housing_delta_mean",
    )


# ---------------------------------------------------------------------------
# E7.2 — Search-policy comparison (Sberbank Housing)
# ---------------------------------------------------------------------------

def run_e7_2(cfg) -> ExperimentReport:
    """Compare greedy/beam-2/beam-3/UCB on Sberbank Housing x 5 seeds."""
    from autoresearch.config import SearchConfig

    seeds = cfg.seeds
    baseline_file, metric, direction = _DATASETS["Sberbank Housing"]
    baseline_path = _BASELINES_DIR / baseline_file
    baseline_code = _patch_file_based_root(baseline_path.read_text(encoding="utf-8"))

    _policies: list[tuple[str, SearchConfig]] = [
        ("greedy", SearchConfig(policy="linear")),
        ("beam-2", SearchConfig(policy="beam", beam_k=2)),
        ("beam-3", SearchConfig(policy="beam", beam_k=3)),
        ("UCB",    SearchConfig(policy="tree",  ucb_c=cfg.search.ucb_c)),
    ]

    tasks: list[tuple] = []
    for arm_label, sc in _policies:
        arm_cfg = cfg.model_copy(update={"search": sc})
        for seed in seeds:
            run_id = f"E7.2-{arm_label}-seed{seed}"
            c = arm_cfg.model_copy(update={"run_id": run_id, "seeds": [seed]})
            tasks.append((c, baseline_code, run_id, arm_label))

    grouped = _run_tasks_parallel(tasks)

    runs: list[dict] = []
    summary: dict = {}
    table_rows: list[list[str]] = []

    for arm_label, _ in _policies:
        pairs = grouped.get(arm_label, [])
        best_scores = [s for s, _ in pairs if s is not None]
        finals = [f for _, f in pairs if f is not None]

        successful_counts = [_count_successful(f) for f in finals]
        iters_to_best_list = [_iters_to_best(f, direction) for f in finals]

        mean_std_str = _fmt_mean_std(best_scores)
        best_score_str = f"{_best(best_scores, direction):.4f}" if best_scores else "N/A"
        succ_str = _fmt_mean_std_int(successful_counts) if successful_counts else "N/A"
        iters_str = _fmt_mean_std_int(iters_to_best_list) if iters_to_best_list else "N/A"

        table_rows.append([arm_label, mean_std_str, best_score_str, succ_str, iters_str])

        for i, (s, f) in enumerate(pairs):
            if s is not None:
                runs.append({
                    "policy": arm_label,
                    "seed": seeds[i] if i < len(seeds) else i,
                    "best_score": s,
                    "successful_candidates": successful_counts[i] if i < len(successful_counts) else None,
                    "iters_to_best": iters_to_best_list[i] if i < len(iters_to_best_list) else None,
                })

        summary[f"{arm_label}_mean"] = statistics.mean(best_scores) if best_scores else None
        summary[f"{arm_label}_std"] = statistics.stdev(best_scores) if len(best_scores) >= 2 else 0.0
        summary[f"{arm_label}_best"] = _best(best_scores, direction) if best_scores else None
        summary[f"{arm_label}_succ_mean"] = statistics.mean(successful_counts) if successful_counts else None
        summary[f"{arm_label}_iters_mean"] = statistics.mean(iters_to_best_list) if iters_to_best_list else None

    # Write thesis table
    out_dir = ROOT / "experiments" / "results" / "phase_7"
    direction_label = "lower is better" if direction == "minimize" else "higher is better"
    _write_table_md(
        out_dir / "E7.2.table.md",
        columns=[
            "Policy",
            f"Mean {metric} +- std",
            f"Best {metric}",
            "Successful cand. (mean +- std)",
            "Iters to best (mean +- std)",
        ],
        rows=table_rows,
        caption=f"Sberbank Housing, metric {metric} ({direction_label}), N=5 seeds per policy.",
    )

    return ExperimentReport(
        "E7.2",
        True,
        "search-policy comparison on Sberbank Housing (diagnostic, no hard criterion)",
        {"direction": direction, "metric": metric},
        description_ru=(
            "Сравнение поисковых политик на датасете Sberbank Housing:\n"
            "greedy (linear), beam-2, beam-3, UCB (tree) x 5 seed.\n"
            "Таблица: Policy | Mean metric +- std | Best metric | "
            "Successful cand. (mean +- std) | Iters to best (mean +- std)"
        ),
        runs=runs,
        summary=summary,
        key_metric="beam-2_mean",
    )


# ---------------------------------------------------------------------------
# E7.3 — Memory ablation (Sberbank Housing)
# ---------------------------------------------------------------------------

def run_e7_3(cfg) -> ExperimentReport:
    """Memory ablation: 5 arms x 5 seeds on Sberbank Housing."""
    from autoresearch.config import MemoryConfig, SearchConfig

    seeds = cfg.seeds
    baseline_file, metric, direction = _DATASETS["Sberbank Housing"]
    baseline_path = _BASELINES_DIR / baseline_file
    baseline_code = _patch_file_based_root(baseline_path.read_text(encoding="utf-8"))

    # Force beam-2 search policy for all arms (isolate memory effect).
    beam2_search = SearchConfig(policy="beam", beam_k=2, ucb_c=cfg.search.ucb_c)

    def _flags(use_knowledge: bool, use_sibling: bool) -> dict[str, bool]:
        flags = dict(cfg.feature_flags)
        flags["use_knowledge"] = use_knowledge
        flags["use_sibling_history"] = use_sibling
        return flags

    def _memory(extract_every: int | None) -> MemoryConfig:
        base = cfg.memory
        if extract_every is None:
            return base
        return MemoryConfig(
            extract_every_n_iter=extract_every,
            top_k_per_prompt=base.top_k_per_prompt,
            last_n_traces_for_extractor=base.last_n_traces_for_extractor,
            last_n_codes_for_extractor=base.last_n_codes_for_extractor,
            soft_delete_after_stale_iters=base.soft_delete_after_stale_iters,
            soft_delete_conf_threshold=base.soft_delete_conf_threshold,
            wisdom_path=base.wisdom_path,
            share_to_wisdom=base.share_to_wisdom,
        )

    # (label_ru, use_knowledge, use_sibling, extract_every)
    _arms: list[tuple[str, bool, bool, int | None]] = [
        ("without memory",              False, False, None),
        ("knowledge every 3 iters",     True,  False, 3),
        ("knowledge every 5 iters",     True,  False, 5),
        ("sibling history only",        False, True,  None),
        ("all enabled",                 True,  True,  3),
    ]
    _arms_ru: list[str] = [
        "bez pamyati",
        "pamyat kazhdye 3 iteracii",
        "pamyat kazhdye 5 iteracii",
        "tolko istoriya sosedej",
        "vse vklyucheno",
    ]

    tasks: list[tuple] = []
    for (arm_label, use_k, use_s, extract_n), _arm_ru in zip(_arms, _arms_ru):
        arm_cfg = cfg.model_copy(update={
            "search": beam2_search,
            "feature_flags": _flags(use_k, use_s),
            "memory": _memory(extract_n),
        })
        for seed in seeds:
            safe_label = arm_label.replace(" ", "_")
            run_id = f"E7.3-{safe_label}-seed{seed}"
            c = arm_cfg.model_copy(update={"run_id": run_id, "seeds": [seed]})
            tasks.append((c, baseline_code, run_id, arm_label))

    grouped = _run_tasks_parallel(tasks)

    runs: list[dict] = []
    summary: dict = {}
    table_rows: list[list[str]] = []

    for (arm_label, _, _, _), arm_ru in zip(_arms, _arms_ru):
        pairs = grouped.get(arm_label, [])
        best_scores = [s for s, _ in pairs if s is not None]
        finals = [f for _, f in pairs if f is not None]
        n_seeds = len(best_scores)

        diversity = _sibling_edit_distance_mean(finals)  # mean pairwise edit-distance ratio
        diversity_str = f"{diversity:.4f}" if diversity is not None else "N/A"

        mean_std_str = _fmt_mean_std(best_scores)
        table_rows.append([arm_label, mean_std_str, diversity_str, str(n_seeds)])

        for i, (s, _) in enumerate(pairs):
            if s is not None:
                runs.append({
                    "arm": arm_label,
                    "arm_ru": arm_ru,
                    "seed": seeds[i] if i < len(seeds) else i,
                    "best_score": s,
                })

        summary[f"{arm_label}_mean"] = statistics.mean(best_scores) if best_scores else None
        summary[f"{arm_label}_std"] = statistics.stdev(best_scores) if len(best_scores) >= 2 else 0.0
        summary[f"{arm_label}_n"] = n_seeds
        summary[f"{arm_label}_diversity"] = diversity

    # Write thesis table
    out_dir = ROOT / "experiments" / "results" / "phase_7"
    direction_label = "lower is better" if direction == "minimize" else "higher is better"
    _write_table_md(
        out_dir / "E7.3.table.md",
        columns=[
            "Memory configuration",
            f"Mean {metric} +- std",
            "Sibling diversity (edit ratio)",
            "N seeds",
        ],
        rows=table_rows,
        caption=(
            f"Sberbank Housing, metric {metric} ({direction_label}), N=5 seeds per arm. "
            "Sibling diversity = mean pairwise edit-distance ratio (lower = more diverse)."
        ),
    )

    return ExperimentReport(
        "E7.3",
        True,
        "memory ablation on Sberbank Housing (diagnostic, no hard criterion)",
        {"direction": direction, "metric": metric},
        description_ru=(
            "Ablation-study pamyati na datasyete Sberbank Housing:\n"
            "bez pamyati / kazhdye 3 itera / kazhdye 5 itera / tolko sosedi / vse x 5 seed.\n"
            "Politika poiska: beam-2 (zafiksirована).\n"
            "Tablicza: Memory configuration | Mean metric +- std | Sibling diversity (edit ratio) | N seeds"
        ),
        runs=runs,
        summary=summary,
        key_metric="all enabled_mean",
    )


# ---------------------------------------------------------------------------
# E7.4 — Full-budget run on Sberbank Housing (50 iters, sibling history on)
# ---------------------------------------------------------------------------

def run_e7_4(cfg) -> ExperimentReport:
    """Full-budget run: 50 iterations, use_sibling_history=True, beam-2, 5 seeds."""
    from schemas.shared import Budget

    seeds = cfg.seeds
    baseline_file, metric, direction = _DATASETS["Sberbank Housing"]
    baseline_path = _BASELINES_DIR / baseline_file

    baseline_score = _eval_baseline_direct(baseline_path, cfg)
    baseline_code = _patch_file_based_root(baseline_path.read_text(encoding="utf-8"))

    budget_50 = Budget(
        max_iterations=50,
        max_wall_seconds=cfg.budget.max_wall_seconds,
        max_full_evals=cfg.budget.max_full_evals,
    )
    flags = dict(cfg.feature_flags)
    flags["use_sibling_history"] = True
    run_cfg = cfg.model_copy(update={"budget": budget_50, "feature_flags": flags})

    tasks: list[tuple] = []
    for seed in seeds:
        run_id = f"E7.4-full-budget-seed{seed}"
        c = run_cfg.model_copy(update={"run_id": run_id, "seeds": [seed]})
        tasks.append((c, baseline_code, run_id, "E7.4"))

    grouped = _run_tasks_parallel(tasks)
    pairs = grouped.get("E7.4", [])

    best_scores = [s for s, _ in pairs if s is not None]
    finals = [f for _, f in pairs if f is not None]
    n_seeds = len(best_scores)

    diversity = _sibling_edit_distance_mean(finals)
    diversity_str = f"{diversity:.4f}" if diversity is not None else "N/A"
    mean_std_str = _fmt_mean_std(best_scores)
    best_score_str = f"{_best(best_scores, direction):.4f}" if best_scores else "N/A"

    table_rows = [
        ["Sberbank Housing", mean_std_str, best_score_str, diversity_str, str(n_seeds)]
    ]

    runs: list[dict] = []
    for i, (s, _) in enumerate(pairs):
        if s is not None:
            runs.append({
                "seed": seeds[i] if i < len(seeds) else i,
                "best_score": s,
            })

    summary: dict = {
        "baseline_score": baseline_score,
        "mean": statistics.mean(best_scores) if best_scores else None,
        "std": statistics.stdev(best_scores) if len(best_scores) >= 2 else 0.0,
        "best": _best(best_scores, direction) if best_scores else None,
        "diversity": diversity,
        "n_seeds": n_seeds,
    }

    out_dir = ROOT / "experiments" / "results" / "phase_7"
    direction_label = "lower is better" if direction == "minimize" else "higher is better"
    _write_table_md(
        out_dir / "E7.4.table.md",
        columns=[
            "Dataset",
            f"Mean {metric} +- std",
            f"Best {metric}",
            "Sibling diversity (edit ratio)",
            "N seeds",
        ],
        rows=table_rows,
        caption=(
            f"Sberbank Housing, 50 iterations, use_sibling_history=True, "
            f"metric {metric} ({direction_label}), N=5 seeds. "
            "Sibling diversity = mean pairwise edit-distance ratio (lower = more diverse)."
        ),
    )

    return ExperimentReport(
        "E7.4",
        True,
        "full-budget run on Sberbank Housing (diagnostic, no hard criterion)",
        {
            "direction": direction,
            "metric": metric,
            "baseline_score": baseline_score,
            "max_iterations": 50,
            "use_sibling_history": True,
        },
        description_ru=(
            "Polnyj byudzhet (50 iteraczij, use_sibling_history=True, beam-2) na Sberbank Housing.\n"
            "Cziel: luchshij dostizhimyj RMSE pri bolshem byudzhete.\n"
            "Tablicza: Dataset | Mean metric +- std | Best metric | Sibling diversity | N seeds"
        ),
        runs=runs,
        summary=summary,
        key_metric="mean",
    )
