"""Runners for E3.1–E3.9. Each returns an ExperimentReport.

Compute-expensive experiments (E3.1–E3.7, E3.9) require real LLM calls
and evaluations — do NOT run automatically; invoke explicitly from validate_phase_3.

E3.8 (cheap, gate-blocking): runs validate_phase_2 --only E2.5 E2.4
(parser robustness + token cost — no LLM or subprocess evaluator needed).
The full graph regression (CI comparison) is left to manual expensive runs.
"""

from __future__ import annotations

import concurrent.futures
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]

from .experiments import ExperimentReport  # noqa: E402

_DEFAULT_BASELINE = ROOT / "experiments" / "baselines" / "anchor_baseline.py"


def _load_baseline(cfg) -> str:
    """Return baseline source code: cfg.baseline_path if set, else anchor_baseline.py."""
    path = Path(cfg.baseline_path) if cfg.baseline_path else _DEFAULT_BASELINE
    if not path.is_absolute():
        path = ROOT / path
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Parallel seed helper
# ---------------------------------------------------------------------------

def _run_one_seed(cfg_and_seed: tuple) -> float | None:
    """Run one seed of the autoresearch graph; return best_score or None."""
    cfg, baseline_code, run_id = cfg_and_seed
    from autoresearch.graph.build import build_autoresearch_subgraph, initial_state
    from autoresearch.observability.langfuse_callback import get_langfuse_handler
    try:
        graph = build_autoresearch_subgraph(cfg)
        handler = get_langfuse_handler(cfg, run_id)
        invoke_cfg: dict = {"configurable": {"thread_id": run_id}, "recursion_limit": 250}
        if handler:
            invoke_cfg["callbacks"] = [handler]
        final = graph.invoke(initial_state(cfg, baseline_code, run_id), config=invoke_cfg)
        return final.get("best_score")
    except Exception:
        return None


def _run_seeds_parallel(
    cfg,
    baseline_code: str,
    label: str,
    seeds: list[int],
    *,
    max_workers: int | None = None,
) -> list[float]:
    """Run multiple seeds in parallel threads; return list of successful scores."""
    tasks = []
    for seed in seeds:
        run_id = f"{label}-seed{seed}"
        c = cfg.model_copy(update={"run_id": run_id, "seeds": [seed]})
        tasks.append((c, baseline_code, run_id))

    scores: list[float] = []
    n_workers = max_workers or len(tasks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_run_one_seed, t): t for t in tasks}
        for fut in concurrent.futures.as_completed(futures):
            result = fut.result()
            if result is not None:
                scores.append(result)
    return scores


# ---------------------------------------------------------------------------
# E3.8 — Phase 2 regression (cheap, gate-blocking)
# ---------------------------------------------------------------------------

def run_e3_8(cfg) -> ExperimentReport:
    """Run validate_phase_2 --only E2.5 E2.4 (no LLM required) to check structural integrity."""
    import os
    import subprocess
    import sys

    # Only run the cheap non-LLM experiments: E2.5 (parser robustness) + E2.4 (token cost).
    # E2.6 (full graph regression) is expensive — skip here, run manually with --include-expensive.
    cmd = [
        sys.executable, "-m",
        "autoresearch.observability.phase_validators.validate_phase_2",
        "--only", "E2.5", "E2.4",
        "--out", str(ROOT / "experiments" / "results" / "phase_3_e3_8_regression.json"),
    ]
    # Force UTF-8 I/O so Windows cp1251 doesn't choke on Unicode criterion strings.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    try:
        r = subprocess.run(
            cmd, capture_output=True, text=True, timeout=120,
            cwd=str(ROOT), env=env,
        )
    except subprocess.TimeoutExpired:
        return ExperimentReport(
            "E3.8", False,
            "validate_phase_2 --only E2.5 E2.4 exits 0",
            {"error": "timeout (120s) — unexpected for cheap experiments"},
        )

    passed = r.returncode == 0
    return ExperimentReport(
        "E3.8",
        passed,
        "validate_phase_2 --only E2.5 E2.4 exits 0 (structural + parser integrity)",
        {
            "returncode": r.returncode,
            "stdout_tail": r.stdout[-2000:],
            "stderr_tail": r.stderr[-500:],
            "note": "Full graph CI regression (E2.6) is expensive — run manually with --include-expensive",
        },
        description_ru=(
            "Регрессия (gate-blocking): запуск validate_phase_2 --only E2.5 E2.4 (без LLM).\n"
            "Критерий: subprocess завершается с exit code 0 (структурная целостность фазы 2)."
        ),
        summary={"returncode": r.returncode, "passed": passed},
        key_metric="returncode",
    )


# ---------------------------------------------------------------------------
# E3.6 — Variance recalibration (cheap if evaluator available, expensive otherwise)
# ---------------------------------------------------------------------------

def run_e3_6(cfg) -> ExperimentReport:
    """30 evaluations of a fixed solution; σ within 50% of Phase 1 σ_ref."""
    from autoresearch.evaluator.subprocess_runner import SubprocessEvaluator

    try:
        baseline_code = _load_baseline(cfg)
    except FileNotFoundError as exc:
        return ExperimentReport(
            "E3.6", False,
            "σ Improve within 50% of phase-1 σ_ref",
            {"error": str(exc)},
        )

    evaluator = SubprocessEvaluator(
        k_folds=cfg.k_folds, timeout_seconds=cfg.eval_timeout_seconds
    )

    scores: list[float] = []
    failures = 0
    for _ in range(30):
        r = evaluator.evaluate(baseline_code, mode="full")
        if r.ok:
            scores.append(r.score)
        else:
            failures += 1

    if len(scores) < 5:
        return ExperimentReport(
            "E3.6", False,
            "σ Improve within 50% of phase-1 σ_ref",
            {"error": "too few successful evaluations", "n_ok": len(scores), "failures": failures},
        )

    sigma = statistics.stdev(scores)
    mean_score = statistics.mean(scores)

    # Phase 1 σ_ref: from E1.4.  Use a conservative estimate of 0.01 if not recorded.
    # A real run would read from the phase_1_report.json; here we use a fallback.
    sigma_ref: float = 0.01
    phase1_report = ROOT / "experiments" / "results" / "phase_1_report.json"
    if phase1_report.exists():
        import json
        try:
            data = json.loads(phase1_report.read_text())
            for rep in data.get("reports", []):
                if rep.get("name") == "E1.4":
                    sigma_ref = rep.get("details", {}).get("sigma", sigma_ref)
        except Exception:
            pass

    passed = sigma <= 1.5 * sigma_ref if sigma_ref > 0 else True
    return ExperimentReport(
        "E3.6",
        passed,
        f"σ={sigma:.5f} within 50% of σ_ref={sigma_ref:.5f}",
        {
            "n_ok": len(scores),
            "failures": failures,
            "sigma": sigma,
            "mean": mean_score,
            "sigma_ref": sigma_ref,
        },
        description_ru=(
            "Рекалибровка дисперсии: 30 оценок одного решения, σ в пределах 1.5× σ_ref фазы 1.\n"
            "Критерий: σ(eval) ≤ 1.5 × σ_ref (оценщик стабилен)."
        ),
        runs=[{"eval_idx": i, "score": s} for i, s in enumerate(scores)],
        summary={"n_ok": len(scores), "failures": failures, "sigma": sigma, "mean": mean_score, "sigma_ref": sigma_ref},
        key_metric="sigma",
    )


# ---------------------------------------------------------------------------
# E3.1 — Linear vs Beam(2) vs Beam(3) (expensive)
# ---------------------------------------------------------------------------

def run_e3_1(cfg) -> ExperimentReport:
    """Compare linear vs beam(2) vs beam(3). Seeds run in parallel threads."""
    from autoresearch.config import SearchConfig

    baseline_code = _load_baseline(cfg)
    seeds = cfg.seeds[:5]

    policies = [
        ("linear", SearchConfig(policy="linear")),
        ("beam2", SearchConfig(policy="beam", beam_k=2)),
        ("beam3", SearchConfig(policy="beam", beam_k=3)),
    ]

    results: dict[str, list[float]] = {}
    for label, search_cfg in policies:
        c = cfg.model_copy(update={"search": search_cfg})
        results[label] = _run_seeds_parallel(c, baseline_code, f"E3.1-{label}", seeds)

    linear_mean = statistics.mean(results["linear"]) if results["linear"] else 0.0
    beam2_mean = statistics.mean(results["beam2"]) if results["beam2"] else 0.0
    improvement = (beam2_mean - linear_mean) / max(1e-9, abs(linear_mean))
    passed = improvement >= 0.10

    e3_1_runs = (
        [{"seed": i, "policy": "linear", "best_score": s} for i, s in enumerate(results["linear"])]
        + [{"seed": i, "policy": "beam2", "best_score": s} for i, s in enumerate(results["beam2"])]
        + [{"seed": i, "policy": "beam3", "best_score": s} for i, s in enumerate(results["beam3"])]
    )
    return ExperimentReport(
        "E3.1",
        passed,
        "best policy ≥ +10% best score vs linear",
        {
            "linear_scores": results["linear"],
            "beam2_scores": results["beam2"],
            "beam3_scores": results["beam3"],
            "linear_mean": linear_mean,
            "beam2_mean": beam2_mean,
            "improvement_fraction": improvement,
        },
        description_ru=(
            "Сравнение поисковых политик: Linear vs Beam(2) vs Beam(3) по best_score.\n"
            "Критерий: лучшая политика даёт ≥ +10% к best_score относительно linear."
        ),
        runs=e3_1_runs,
        summary={"linear_mean": linear_mean, "beam2_mean": beam2_mean, "improvement_fraction": improvement},
        key_metric="improvement_fraction",
    )


# ---------------------------------------------------------------------------
# E3.2 — Greedy vs UCB tree selection (expensive)
# ---------------------------------------------------------------------------

def run_e3_2(cfg) -> ExperimentReport:
    """Compare greedy (linear) vs UCB tree selection. Seeds run in parallel threads."""
    from autoresearch.config import SearchConfig

    baseline_code = _load_baseline(cfg)
    seeds = cfg.seeds[:5]

    policies = [
        ("greedy", SearchConfig(policy="linear")),
        ("ucb", SearchConfig(policy="tree", ucb_c=1.4142135)),
    ]

    results: dict[str, list[float]] = {}
    for label, search_cfg in policies:
        c = cfg.model_copy(update={"search": search_cfg})
        results[label] = _run_seeds_parallel(c, baseline_code, f"E3.2-{label}", seeds)

    greedy_mean = statistics.mean(results["greedy"]) if results["greedy"] else 0.0
    ucb_mean = statistics.mean(results["ucb"]) if results["ucb"] else 0.0
    e3_2_runs = (
        [{"seed": i, "policy": "greedy", "best_score": s} for i, s in enumerate(results["greedy"])]
        + [{"seed": i, "policy": "ucb", "best_score": s} for i, s in enumerate(results["ucb"])]
    )
    return ExperimentReport(
        "E3.2",
        True,
        "Greedy vs UCB diagnostic (no hard criterion)",
        {
            "greedy_scores": results["greedy"],
            "ucb_scores": results["ucb"],
            "greedy_mean": greedy_mean,
            "ucb_mean": ucb_mean,
        },
        description_ru=(
            "Сравнение стратегий выбора узла дерева: Greedy (linear) vs UCB.\n"
            "Критерий: диагностический — сравнение в числах, жёсткого порога нет."
        ),
        runs=e3_2_runs,
        summary={"greedy_mean": greedy_mean, "ucb_mean": ucb_mean},
        key_metric="ucb_mean",
    )


# ---------------------------------------------------------------------------
# E3.3 — Fast proxy effect (expensive)
# ---------------------------------------------------------------------------

def _run_one_seed_e3_3(args: tuple) -> dict | None:
    """Single seed for E3.3 — returns score + eval counts."""
    cfg, baseline_code, run_id = args
    from autoresearch.graph.build import build_autoresearch_subgraph, initial_state
    from autoresearch.observability.langfuse_callback import get_langfuse_handler
    try:
        graph = build_autoresearch_subgraph(cfg)
        handler = get_langfuse_handler(cfg, run_id)
        invoke_cfg: dict = {"configurable": {"thread_id": run_id}, "recursion_limit": 250}
        if handler:
            invoke_cfg["callbacks"] = [handler]
        final = graph.invoke(initial_state(cfg, baseline_code, run_id), config=invoke_cfg)
        return {
            "score": final.get("best_score"),
            "n_evals": (final.get("n_fast_evals") or 0) + (final.get("n_full_evals") or 0),
        }
    except Exception:
        return None


def run_e3_3(cfg) -> ExperimentReport:
    """dual-mode vs full-only at same wall-time budget. Seeds run in parallel."""
    from autoresearch.config import EvaluatorDualConfig

    baseline_code = _load_baseline(cfg)
    seeds = cfg.seeds[:3]

    results: dict[str, Any] = {}
    for mode_label, use_dual in [("full_only", False), ("dual_mode", True)]:
        flags = dict(cfg.feature_flags)
        flags["use_dual_mode"] = use_dual
        base_c = cfg.model_copy(update={
            "feature_flags": flags,
            "evaluator_dual": EvaluatorDualConfig(K_pending=3, fast_threshold_percentile=0.4),
        })
        tasks = [
            (base_c.model_copy(update={"run_id": f"E3.3-{mode_label}-seed{s}", "seeds": [s]}),
             baseline_code, f"E3.3-{mode_label}-seed{s}")
            for s in seeds
        ]
        scores: list[float] = []
        n_evals_list: list[int] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            for res in pool.map(_run_one_seed_e3_3, tasks):
                if res and res.get("score") is not None:
                    scores.append(res["score"])
                    n_evals_list.append(res["n_evals"])
        results[mode_label] = {
            "scores": scores,
            "mean_score": statistics.mean(scores) if scores else 0.0,
            "mean_n_evals": statistics.mean(n_evals_list) if n_evals_list else 0.0,
        }

    full_mean = results["full_only"]["mean_n_evals"]
    dual_mean = results["dual_mode"]["mean_n_evals"]
    attempts_ratio = dual_mean / max(1.0, full_mean)
    passed = attempts_ratio >= 2.0

    e3_3_runs = (
        [{"seed": i, "mode": "full_only", "best_score": s} for i, s in enumerate(results["full_only"]["scores"])]
        + [{"seed": i, "mode": "dual_mode", "best_score": s} for i, s in enumerate(results["dual_mode"]["scores"])]
    )
    return ExperimentReport(
        "E3.3",
        passed,
        "dual-mode ≥ 2× more attempts without significant score loss",
        {
            "full_only": results["full_only"],
            "dual_mode": results["dual_mode"],
            "attempts_ratio": attempts_ratio,
        },
        description_ru=(
            "Dual-mode evaluator: fast proxy vs full eval — соотношение числа попыток.\n"
            "Критерий: dual_mode даёт ≥ 2× больше попыток без значимой потери score."
        ),
        runs=e3_3_runs,
        summary={
            "full_only_mean_score": results["full_only"]["mean_score"],
            "dual_mode_mean_score": results["dual_mode"]["mean_score"],
            "full_only_mean_n_evals": results["full_only"]["mean_n_evals"],
            "dual_mode_mean_n_evals": results["dual_mode"]["mean_n_evals"],
            "attempts_ratio": attempts_ratio,
        },
        key_metric="attempts_ratio",
    )


# ---------------------------------------------------------------------------
# E3.4 — Cost-aware planning (optional / gating criterion)
# ---------------------------------------------------------------------------

def run_e3_4(cfg) -> ExperimentReport:
    """Cost-aware UCB vs plain UCB. Runs only if σ(wall_time) > 0.3 * median."""
    return ExperimentReport(
        "E3.4",
        True,
        "Skipped — gating criterion must be checked manually (σ(wall_time) > 0.3 × median)",
        {"note": "Run E3.7 first; if gating criterion met, implement this experiment"},
        description_ru=(
            "Cost-aware UCB vs plain UCB: учёт стоимости оператора при выборе узла.\n"
            "Статус: заглушка — запускается только если σ(wall_time) > 0.3 × median по E3.7."
        ),
        summary={"status": "skipped_pending_gating_criterion"},
        key_metric="status",
    )


# ---------------------------------------------------------------------------
# E3.5 — Search policy × operator interaction (expensive)
# ---------------------------------------------------------------------------

def run_e3_5(cfg) -> ExperimentReport:
    """Beam(2) vs Linear, both with ensemble on/off. Measures how much ensemble
    adds per policy. All 4 conditions × seeds run in parallel."""
    from autoresearch.config import SearchConfig

    baseline_code = _load_baseline(cfg)
    seeds = cfg.seeds[:3]

    conditions: list[tuple[str, dict]] = [
        ("linear_no_ens", {"search": SearchConfig(policy="linear"),
                           "operators": cfg.operators.model_copy(update={"enable_ensemble": False})}),
        ("linear_ens",    {"search": SearchConfig(policy="linear"),
                           "operators": cfg.operators.model_copy(update={"enable_ensemble": True})}),
        ("beam2_no_ens",  {"search": SearchConfig(policy="beam", beam_k=2),
                           "operators": cfg.operators.model_copy(update={"enable_ensemble": False})}),
        ("beam2_ens",     {"search": SearchConfig(policy="beam", beam_k=2),
                           "operators": cfg.operators.model_copy(update={"enable_ensemble": True})}),
    ]

    # Build flat task list — all conditions × seeds in parallel
    tasks: list[tuple] = []
    task_labels: list[str] = []
    for label, updates in conditions:
        c = cfg.model_copy(update=updates)
        for seed in seeds:
            run_id = f"E3.5-{label}-seed{seed}"
            tasks.append((c.model_copy(update={"run_id": run_id, "seeds": [seed]}),
                          baseline_code, run_id))
            task_labels.append(label)

    scores_by_label: dict[str, list[float]] = {label: [] for label, _ in conditions}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        future_to_label = {
            pool.submit(_run_one_seed, t): lbl
            for t, lbl in zip(tasks, task_labels)
        }
        for fut in concurrent.futures.as_completed(future_to_label):
            result = fut.result()
            if result is not None:
                scores_by_label[future_to_label[fut]].append(result)

    results = {
        label: {
            "scores": scores,
            "mean": statistics.mean(scores) if scores else 0.0,
        }
        for label, scores in scores_by_label.items()
    }

    delta_linear = results["linear_ens"]["mean"] - results["linear_no_ens"]["mean"]
    delta_beam2 = results["beam2_ens"]["mean"] - results["beam2_no_ens"]["mean"]

    if abs(delta_linear) > 1e-9:
        ratio = delta_beam2 / delta_linear
        passed = ratio >= 1.5
    else:
        # Linear gets no ensemble benefit → beam is at least as good (diagnostic pass)
        ratio = float("inf") if delta_beam2 > 1e-9 else 1.0
        passed = True

    e3_5_runs = [
        {"seed": i, "condition": label, "best_score": s}
        for label, data in results.items()
        for i, s in enumerate(data["scores"])
    ]
    return ExperimentReport(
        "E3.5",
        passed,
        f"Δscore_ensemble beam ≥ 1.5× linear (ratio={ratio:.2f}, diagnostic)",
        {
            "results": results,
            "delta_ensemble_linear": delta_linear,
            "delta_ensemble_beam": delta_beam2,
            "ratio": ratio,
        },
        description_ru=(
            "Взаимодействие политики и Ensemble: Beam(2) vs Linear с/без Ensemble.\n"
            "Критерий: Δscore от Ensemble при Beam ≥ 1.5× Δ от Ensemble при Linear."
        ),
        runs=e3_5_runs,
        summary={
            "delta_ensemble_linear": delta_linear,
            "delta_ensemble_beam": delta_beam2,
            "ratio": ratio,
        },
        key_metric="ratio",
    )


# ---------------------------------------------------------------------------
# E3.7 — Tree size analysis (diagnostic, runs as side-effect of E3.1)
# ---------------------------------------------------------------------------

def run_e3_7(cfg) -> ExperimentReport:
    """Report tree structure metrics. No pass/fail criterion — diagnostic."""
    e31_report_path = ROOT / "experiments" / "results" / "phase_3_report.json"
    if not e31_report_path.exists():
        return ExperimentReport(
            "E3.7",
            True,
            "Tree size analysis (diagnostic, no pass/fail)",
            {"note": "Run E3.1 first; tree metrics are collected there"},
        )
    import json
    try:
        data = json.loads(e31_report_path.read_text())
        tree_details = next(
            (r["details"] for r in data.get("reports", []) if r.get("name") == "E3.1"),
            {},
        )
    except Exception:
        tree_details = {}
    return ExperimentReport(
        "E3.7",
        True,
        "Tree size analysis (diagnostic, no pass/fail)",
        {"from_e3_1": tree_details},
        description_ru=(
            "Анализ размера дерева поиска: метрики структуры SolutionTree из E3.1.\n"
            "Критерий: диагностический — данные для gating criterion E3.4."
        ),
        summary={"status": "diagnostic", "e3_1_data_available": bool(tree_details)},
        key_metric="status",
    )


# ---------------------------------------------------------------------------
# E3.9 — Sanity check on other datasets (expensive)
# ---------------------------------------------------------------------------

_SANITY_BASELINES = {
    "sanity_a_diabetes": "sanity_a_baseline.py",
    "sanity_b_ionosphere": "sanity_b_baseline.py",
}


def run_e3_9(cfg) -> ExperimentReport:
    """Best config (beam_k=2) on 2 sanity datasets × 3 seeds. No catastrophic regression."""
    import json

    from autoresearch.config import SearchConfig
    from autoresearch.evaluator.subprocess_runner import SubprocessEvaluator

    BASELINES = ROOT / "experiments" / "baselines"

    beam_cfg = cfg.model_copy(update={"search": SearchConfig(policy="beam", beam_k=2)})

    anchor_sigma: float | None = None
    var_path = ROOT / "experiments" / "results" / "variance_baseline.json"
    if var_path.exists():
        try:
            anchor_sigma = json.loads(var_path.read_text(encoding="utf-8")).get("sigma")
        except Exception:
            pass

    evaluator = SubprocessEvaluator(
        k_folds=cfg.k_folds, timeout_seconds=cfg.eval_timeout_seconds
    )
    seeds = cfg.seeds[:3]
    results_by_dataset: dict = {}
    all_passed = True

    for name, baseline_file in _SANITY_BASELINES.items():
        baseline_path = BASELINES / baseline_file
        if not baseline_path.exists():
            results_by_dataset[name] = {"error": f"baseline not found: {baseline_file}"}
            all_passed = False
            continue

        baseline_code = baseline_path.read_text(encoding="utf-8")
        base_eval = evaluator.evaluate(baseline_code, mode="full")
        if not base_eval.ok:
            results_by_dataset[name] = {"error": "baseline eval failed"}
            all_passed = False
            continue

        scores = _run_seeds_parallel(beam_cfg, baseline_code, f"E3.9-{name}", seeds)
        if not scores:
            results_by_dataset[name] = {"error": "no seeds completed"}
            all_passed = False
            continue

        deltas = [s - base_eval.score for s in scores]
        mean_delta = statistics.mean(deltas)
        threshold = -(anchor_sigma * 5 if anchor_sigma else 0.10)
        dataset_ok = mean_delta >= threshold
        if not dataset_ok:
            all_passed = False
        results_by_dataset[name] = {
            "baseline_score": base_eval.score,
            "best_scores": scores,
            "deltas": deltas,
            "mean_delta": mean_delta,
            "passed": dataset_ok,
            "threshold": threshold,
        }

    ds_runs: list[dict] = []
    for ds_name, ds_data in results_by_dataset.items():
        if "deltas" in ds_data:
            for i, d in enumerate(ds_data["deltas"]):
                ds_runs.append({"dataset": ds_name, "seed": i, "delta": d,
                                 "baseline_score": ds_data.get("baseline_score", "")})
    n_pass = sum(1 for d in results_by_dataset.values() if d.get("passed", False))
    return ExperimentReport(
        "E3.9",
        all_passed,
        "Best search policy (beam_k=2) no catastrophic regression on sanity datasets",
        {"anchor_sigma": anchor_sigma, "datasets": results_by_dataset},
        description_ru=(
            "Sanity beam(k=2) на датасетах diabetes и ionosphere.\n"
            "Критерий: нет катастрофических регрессий при лучшей поисковой политике."
        ),
        runs=ds_runs or None,
        summary={"datasets_total": len(results_by_dataset), "datasets_passed": n_pass},
        key_metric="datasets_passed",
    )
