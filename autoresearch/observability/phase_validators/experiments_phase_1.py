"""Runners for E1.1–E1.7. Each returns an ExperimentReport.

Reduced-budget defaults (per user decision): smaller N for all long experiments.
Override via kwargs for a full sweep.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from autoresearch.config import AutoresearchConfig, OperatorsConfig
from autoresearch.evaluator.subprocess_runner import SubprocessEvaluator
from autoresearch.graph.build import build_autoresearch_subgraph, initial_state
from autoresearch.llm.client import build_llm
from autoresearch.observability.langfuse_callback import get_langfuse_handler
from autoresearch.observability.metrics import SOTA
from autoresearch.observability.metrics import gap_closure as _gap_closure
from autoresearch.operators.debug import debug
from autoresearch.operators.ensemble import ensemble
from autoresearch.operators.improve import improve_result
from schemas.shared import Candidate, OperatorResult

from .experiments import ExperimentReport  # reuse dataclass

ROOT = Path(__file__).resolve().parents[3]
BASELINES = ROOT / "experiments" / "baselines"
CONFIGS = ROOT / "experiments" / "configs"
RESULTS = ROOT / "experiments" / "results"


def _read_baseline(name: str) -> str:
    return (BASELINES / name).read_text(encoding="utf-8")


def _run_subgraph(
    config: AutoresearchConfig,
    baseline_code: str,
    run_id: str,
) -> dict[str, Any]:
    graph = build_autoresearch_subgraph(config)
    handler = get_langfuse_handler(config, run_id)
    invoke_cfg: dict = {"configurable": {"thread_id": run_id}, "recursion_limit": 250}
    if handler is not None:
        invoke_cfg["callbacks"] = [handler]
    return graph.invoke(initial_state(config, baseline_code, run_id=run_id), config=invoke_cfg)


def _median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def _p10(values: list[float]) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    idx = max(0, int(len(s) * 0.1) - 1)
    return s[idx]


# ----------------------------------------------------------------------
# E1.1 — Operator effectiveness (reduced: 3 reps per operator)
# ----------------------------------------------------------------------

def run_e1_1(
    config: AutoresearchConfig,
    *,
    n_reps: int = 3,
) -> ExperimentReport:
    baseline_code = _read_baseline("anchor_baseline.py")
    evaluator = SubprocessEvaluator(
        k_folds=config.k_folds, timeout_seconds=config.eval_timeout_seconds
    )
    base_eval = evaluator.evaluate(baseline_code, mode="full")
    if not base_eval.ok:
        return ExperimentReport("E1.1", False, "Operator distributions defined",
                                {"error": "baseline eval failed"})

    llm = build_llm(config, None)

    from autoresearch.task_inference.extractor import extract_task_spec
    task_spec = extract_task_spec(baseline_code, llm)

    base_candidate = Candidate(code=baseline_code, iteration=0)
    improve_gap_closures: list[float] = []
    improve_tokens: list[int] = []

    for i in range(n_reps):
        res: OperatorResult = improve_result(
            parent=base_candidate,
            parent_score=base_eval.score,
            task_spec=task_spec,
            recent_traces=[],
            llm=llm,
        )
        if res.error:
            continue
        eval_r = evaluator.evaluate(res.new_code, mode="full")
        if eval_r.ok:
            improve_gap_closures.append(_gap_closure(base_eval.score, eval_r.score, SOTA))
            improve_tokens.append(res.tokens_in + res.tokens_out)

    # For ensemble: run n_reps improve iterations first to get candidate pool.
    candidate_pool: list[Candidate] = []
    pool_scores: list[float] = []
    for i in range(max(n_reps, config.operators.min_for_ensemble)):
        r = improve_result(
            parent=base_candidate,
            parent_score=base_eval.score,
            task_spec=task_spec,
            recent_traces=[],
            llm=llm,
        )
        if r.error:
            continue
        e = evaluator.evaluate(r.new_code, mode="full")
        if e.ok:
            candidate_pool.append(Candidate(code=r.new_code, iteration=i + 1))
            pool_scores.append(e.score)

    ensemble_gap_closures: list[float] = []
    ensemble_tokens: list[int] = []

    if len(candidate_pool) >= config.operators.min_for_ensemble:
        for i in range(n_reps):
            top_n = min(config.operators.ensemble_top_n, len(candidate_pool))
            # Sort best-first and take top_n.
            sorted_pairs = sorted(
                zip(pool_scores, candidate_pool), key=lambda x: x[0], reverse=True
            )
            top_cands = [c for _, c in sorted_pairs[:top_n]]
            top_sc = [s for s, _ in sorted_pairs[:top_n]]

            res = ensemble(
                top_candidates=top_cands,
                top_scores=top_sc,
                task_spec=task_spec,
                llm=llm,
                min_solutions=config.operators.min_for_ensemble,
            )
            if res.error:
                continue
            eval_r = evaluator.evaluate(res.new_code, mode="full")
            if eval_r.ok:
                ensemble_gap_closures.append(_gap_closure(base_eval.score, eval_r.score, SOTA))
                ensemble_tokens.append(res.tokens_in + res.tokens_out)

    details = {
        "n_reps": n_reps,
        "baseline_score": base_eval.score,
        "improve": {
            "gap_closures": improve_gap_closures,
            "median_gap_closure": _median(improve_gap_closures),
            "p10_gap_closure": _p10(improve_gap_closures),
            "median_tokens": _median(improve_tokens),
        },
        "ensemble": {
            "gap_closures": ensemble_gap_closures,
            "median_gap_closure": _median(ensemble_gap_closures),
            "p10_gap_closure": _p10(ensemble_gap_closures),
            "median_tokens": _median(ensemble_tokens),
        },
    }
    passed = (
        len(improve_gap_closures) >= 1 and len(ensemble_gap_closures) >= 1
        and not math.isnan(_median(improve_gap_closures))
        and not math.isnan(_median(ensemble_gap_closures))
    )
    e1_1_runs = (
        [{"op": "improve", "rep": i, "gap_closure": gc, "tokens": t}
         for i, (gc, t) in enumerate(zip(improve_gap_closures, improve_tokens))]
        + [{"op": "ensemble", "rep": i, "gap_closure": gc, "tokens": t}
           for i, (gc, t) in enumerate(zip(ensemble_gap_closures, ensemble_tokens))]
    )
    return ExperimentReport(
        "E1.1", passed, "Both operator distributions defined", details,
        description_ru=(
            "Эффективность операторов: сравнение Improve vs Ensemble по gap_closure.\n"
            "Критерий: обе операторные распределения определены (≥1 успешный запуск каждого)."
        ),
        runs=e1_1_runs,
        summary={
            "improve_median_gap_closure": details["improve"]["median_gap_closure"],
            "improve_median_tokens": details["improve"]["median_tokens"],
            "ensemble_median_gap_closure": details["ensemble"]["median_gap_closure"],
            "ensemble_median_tokens": details["ensemble"]["median_tokens"],
        },
        key_metric="improve_median_gap_closure",
    )


# ----------------------------------------------------------------------
# E1.2 — Debug validation (reduced: 5 broken candidates)
# ----------------------------------------------------------------------

_BROKEN_MUTATIONS = [
    # Syntax error: unclosed paren
    lambda code: code.replace("print(json.dumps", "print(json.dumps("),
    # Runtime error: wrong column name
    lambda code: code.replace("y = df.iloc[:, -1]", "y = df['nonexistent_column_xyz']"),
    # Intentional exception
    lambda code: code + "\nraise RuntimeError('intentional break')\n",
    # Missing import
    lambda code: "# missing import\n" + code.replace("import json\n", ""),
    # Syntax: remove colon from function def (if any) or corrupt last print
    lambda code: code.replace(
        "print(json.dumps", "print json.dumps"
    ),
]


def run_e1_2(
    config: AutoresearchConfig,
    *,
    n_broken: int = 5,
) -> ExperimentReport:
    baseline_code = _read_baseline("anchor_baseline.py")
    evaluator = SubprocessEvaluator(
        k_folds=config.k_folds, timeout_seconds=config.eval_timeout_seconds
    )

    llm = build_llm(config, None)
    from autoresearch.task_inference.extractor import extract_task_spec
    task_spec = extract_task_spec(baseline_code, llm)

    mutations = _BROKEN_MUTATIONS[:n_broken]
    fixed_count = 0
    results_detail = []

    for i, mutate in enumerate(mutations):
        broken_code = mutate(baseline_code)
        broken_eval = evaluator.evaluate(broken_code, mode="fast")
        # Confirm it's actually broken.
        stderr = broken_eval.stderr if not broken_eval.ok else "code ran ok (mutation may not have broken it)"

        parent = Candidate(code=broken_code, iteration=0)
        debug_result = debug(
            parent=parent,
            stderr=stderr,
            task_spec=task_spec,
            llm=llm,
        )

        if debug_result.error:
            results_detail.append({
                "mutation": i,
                "debug_llm_error": debug_result.error,
                "fixed": False,
            })
            continue

        fixed_eval = evaluator.evaluate(debug_result.new_code, mode="fast")
        fixed = fixed_eval.ok
        if fixed:
            fixed_count += 1
        results_detail.append({
            "mutation": i,
            "originally_ok": broken_eval.ok,
            "fixed": fixed,
            "fixed_score": fixed_eval.score if fixed else None,
            "fixed_stderr": fixed_eval.stderr if not fixed else "",
        })

    success_rate = fixed_count / n_broken if n_broken > 0 else 0.0
    passed = success_rate >= 0.60
    flat_runs = [
        {"mutation_id": d["mutation"], "fixed": d.get("fixed", False),
         "fixed_score": d.get("fixed_score", ""), "originally_ok": d.get("originally_ok", "")}
        for d in results_detail
    ]
    return ExperimentReport(
        "E1.2",
        passed,
        f"Debug success rate ≥ 60% (got {success_rate:.0%})",
        {"n_broken": n_broken, "fixed": fixed_count, "success_rate": success_rate,
         "details": results_detail},
        description_ru=(
            "Оператор Debug: исправление специально сломанных вариантов baseline.\n"
            "Гипотеза: LLM-Debug восстанавливает работоспособность кода по stderr.\n"
            "Критерий: успешность исправления ≥ 60% на 5 мутациях."
        ),
        runs=flat_runs,
        summary={"n_broken": n_broken, "fixed_count": fixed_count, "success_rate": success_rate},
        key_metric="success_rate",
    )


# ----------------------------------------------------------------------
# E1.3 — Cost analysis (tokens / Δscore)
# ----------------------------------------------------------------------

def run_e1_3(
    config: AutoresearchConfig,
    *,
    n_reps: int = 3,
) -> ExperimentReport:
    """Pure reporting: median_tokens / median_Δscore per operator."""
    baseline_code = _read_baseline("anchor_baseline.py")
    evaluator = SubprocessEvaluator(
        k_folds=config.k_folds, timeout_seconds=config.eval_timeout_seconds
    )
    base_eval = evaluator.evaluate(baseline_code, mode="full")
    if not base_eval.ok:
        return ExperimentReport("E1.3", False, "Cost table computed",
                                {"error": "baseline eval failed"})

    llm = build_llm(config, None)
    from autoresearch.task_inference.extractor import extract_task_spec
    task_spec = extract_task_spec(baseline_code, llm)

    base_candidate = Candidate(code=baseline_code, iteration=0)

    def _compute(op_name: str, apply_fn) -> dict:
        gap_closures = []
        tokens = []
        for _ in range(n_reps):
            res: OperatorResult = apply_fn()
            if res.error:
                continue
            e = evaluator.evaluate(res.new_code, mode="full")
            if e.ok and base_eval.score:
                gc = _gap_closure(base_eval.score, e.score, SOTA)
                t = res.tokens_in + res.tokens_out
                gap_closures.append(gc)
                tokens.append(t)
        med_gc = _median(gap_closures)
        med_tokens = _median(tokens)
        cost = med_tokens / med_gc if (med_gc and not math.isnan(med_gc) and med_gc > 0) else float("nan")
        return {"median_gap_closure": med_gc, "median_tokens": med_tokens, "cost_tokens_per_gap_closure": cost}

    improve_stats = _compute("improve", lambda: improve_result(
        parent=base_candidate, parent_score=base_eval.score,
        task_spec=task_spec, recent_traces=[], llm=llm,
    ))

    # For ensemble, build a quick pool first.
    pool = []
    pool_scores = []
    for _ in range(config.operators.min_for_ensemble + 1):
        r = improve_result(
            parent=base_candidate, parent_score=base_eval.score,
            task_spec=task_spec, recent_traces=[], llm=llm,
        )
        if not r.error:
            e = evaluator.evaluate(r.new_code, mode="full")
            if e.ok:
                pool.append(Candidate(code=r.new_code, iteration=1))
                pool_scores.append(e.score)

    top_n = min(config.operators.ensemble_top_n, len(pool))
    sorted_pairs = sorted(zip(pool_scores, pool), key=lambda x: x[0], reverse=True)
    top_cands = [c for _, c in sorted_pairs[:top_n]]
    top_sc = [s for s, _ in sorted_pairs[:top_n]]

    ensemble_stats = _compute("ensemble", lambda: ensemble(
        top_candidates=top_cands, top_scores=top_sc,
        task_spec=task_spec, llm=llm,
        min_solutions=config.operators.min_for_ensemble,
    ))

    details = {
        "baseline_score": base_eval.score,
        "improve": improve_stats,
        "ensemble": ensemble_stats,
    }
    # Always passes — pure reporting.
    return ExperimentReport(
        "E1.3", True, "Cost table computed (reporting only)", details,
        description_ru=(
            "Стоимость операторов: токены на единицу gap_closure для Improve и Ensemble.\n"
            "Критерий: диагностический, always-pass; результаты используются для планирования бюджета."
        ),
        summary={
            "improve_cost_tokens_per_gap_closure": details["improve"]["cost_tokens_per_gap_closure"],
            "improve_median_tokens": details["improve"]["median_tokens"],
            "ensemble_cost_tokens_per_gap_closure": details["ensemble"]["cost_tokens_per_gap_closure"],
            "ensemble_median_tokens": details["ensemble"]["median_tokens"],
        },
        key_metric="improve_cost_tokens_per_gap_closure",
    )


# ----------------------------------------------------------------------
# E1.4 — Variance estimation (reduced: 5 reps)
# ----------------------------------------------------------------------

def run_e1_4(
    config: AutoresearchConfig,
    *,
    n_reps: int = 5,
) -> ExperimentReport:
    baseline_code = _read_baseline("anchor_baseline.py")
    evaluator = SubprocessEvaluator(
        k_folds=config.k_folds, timeout_seconds=config.eval_timeout_seconds
    )
    base_eval = evaluator.evaluate(baseline_code, mode="full")
    if not base_eval.ok:
        return ExperimentReport("E1.4", False, "σ(Δscore) computed",
                                {"error": "baseline eval failed"})

    llm = build_llm(config, None)
    from autoresearch.task_inference.extractor import extract_task_spec
    task_spec = extract_task_spec(baseline_code, llm)

    base_candidate = Candidate(code=baseline_code, iteration=0)
    gap_closures: list[float] = []

    for _ in range(n_reps):
        res = improve_result(
            parent=base_candidate,
            parent_score=base_eval.score,
            task_spec=task_spec,
            recent_traces=[],
            llm=llm,
        )
        if res.error:
            continue
        e = evaluator.evaluate(res.new_code, mode="full")
        if e.ok:
            gap_closures.append(_gap_closure(base_eval.score, e.score, SOTA))

    if len(gap_closures) < 2:
        return ExperimentReport("E1.4", False, "σ(gap_closure) computed",
                                {"gap_closures": gap_closures, "error": "not enough successful reps"})

    sigma = statistics.stdev(gap_closures)

    variance_path = RESULTS / "variance_baseline.json"
    variance_path.parent.mkdir(parents=True, exist_ok=True)
    variance_path.write_text(
        json.dumps({
            "sigma": sigma,
            "mean_gap_closure": statistics.mean(gap_closures),
            "gap_closures": gap_closures,
            "n_reps": n_reps,
            "baseline_score": base_eval.score,
            "note": "reduced-budget-estimate",
        }, indent=2),
        encoding="utf-8",
    )

    passed = not math.isnan(sigma) and math.isfinite(sigma)
    mean_gc = statistics.mean(gap_closures)
    return ExperimentReport(
        "E1.4",
        passed,
        "σ(gap_closure) computed and written to variance_baseline.json",
        {"sigma": sigma, "mean_gap_closure": mean_gc, "n_reps": len(gap_closures), "gap_closures": gap_closures},
        description_ru=(
            "Оценка дисперсии gap_closure: повторные запуски Improve для измерения σ.\n"
            "Критерий: σ вычислена и конечна (диагностика стохастичности оператора)."
        ),
        runs=[{"rep": i, "gap_closure": gc} for i, gc in enumerate(gap_closures)],
        summary={"n_reps": len(gap_closures), "mean_gap_closure": mean_gc, "sigma": sigma},
        key_metric="sigma",
    )


# ----------------------------------------------------------------------
# E1.5 — Controller heuristic sanity (reduced: 2 seeds)
# ----------------------------------------------------------------------

def run_e1_5(
    config: AutoresearchConfig,
    *,
    n_seeds: int = 2,
) -> ExperimentReport:
    baseline_code = _read_baseline("anchor_baseline.py")
    ops = config.operators

    all_operator_distributions: list[dict] = []
    violations: list[str] = []

    for i in range(n_seeds):
        run_id = f"E1.5-seed-{i}"
        cfg = config.model_copy(update={"run_id": run_id, "seeds": [i]})
        final = _run_subgraph(cfg, baseline_code, run_id)
        traces = final.get("traces") or []
        if not traces:
            violations.append(f"seed={i}: no traces")
            continue

        by_op: dict[str, int] = {}
        for t in traces:
            by_op[t.operator] = by_op.get(t.operator, 0) + 1
        all_operator_distributions.append({"seed": i, "by_op": by_op})

        # Verify debug ran only when there were failures — check that debug
        # count is reasonable (at most max_debug_streak + 1 consecutive).
        debug_streaks: list[int] = []
        streak = 0
        for t in traces:
            if t.operator == "debug":
                streak += 1
            else:
                if streak > 0:
                    debug_streaks.append(streak)
                streak = 0
        if streak > 0:
            debug_streaks.append(streak)

        for s in debug_streaks:
            if s > ops.max_debug_streak:
                violations.append(
                    f"seed={i}: debug streak={s} > max_debug_streak={ops.max_debug_streak}"
                )

        # Verify ensemble period (approximate): check iterations between ensemble calls.
        ensemble_iters = [t.iteration for t in traces if t.operator == "ensemble"]
        if len(ensemble_iters) >= 2:
            gaps = [ensemble_iters[j] - ensemble_iters[j - 1] for j in range(1, len(ensemble_iters))]
            for g in gaps:
                if g < ops.ensemble_period - 1 or g > ops.ensemble_period + 2:
                    violations.append(f"seed={i}: ensemble gap={g}, expected ~{ops.ensemble_period}")

    passed = len(violations) == 0
    dist_runs = [
        {"seed": d["seed"], "op": op, "count": cnt}
        for d in all_operator_distributions
        for op, cnt in d["by_op"].items()
    ]
    return ExperimentReport(
        "E1.5",
        passed,
        "Invocation distribution matches heuristic; no zombie loops",
        {
            "operator_distributions": all_operator_distributions,
            "violations": violations,
            "ops_config": {
                "max_debug_streak": ops.max_debug_streak,
                "ensemble_period": ops.ensemble_period,
                "min_for_ensemble": ops.min_for_ensemble,
            },
        },
        description_ru=(
            "Sanity-проверка эвристики контроллера: распределение вызовов операторов по сидам.\n"
            "Критерий: нет нарушений max_debug_streak и ensemble_period."
        ),
        runs=dist_runs,
        summary={"n_seeds": len(all_operator_distributions), "n_violations": len(violations)},
        key_metric="n_violations",
    )


# ----------------------------------------------------------------------
# E1.6 — Phase 0 regression (slimmed E0.1 with operators disabled)
# ----------------------------------------------------------------------

def run_e1_6(
    config: AutoresearchConfig,
    *,
    n_seeds: int = 3,
) -> ExperimentReport:
    baseline_code = _read_baseline("anchor_baseline.py")
    evaluator = SubprocessEvaluator(
        k_folds=config.k_folds, timeout_seconds=config.eval_timeout_seconds
    )
    base_eval = evaluator.evaluate(baseline_code, mode="full")
    if not base_eval.ok:
        return ExperimentReport("E1.6", False, "Phase-0 CI overlaps",
                                {"error": "baseline eval failed"})

    # Disable new operators to replicate phase-0 behavior.
    ops_off = OperatorsConfig(enable_debug=False, enable_ensemble=False)
    gap_closures: list[float] = []

    for i in range(n_seeds):
        run_id = f"E1.6-seed-{i}"
        cfg = config.model_copy(update={
            "run_id": run_id,
            "seeds": [i],
            "operators": ops_off,
        })
        final = _run_subgraph(cfg, baseline_code, run_id)
        bs = final.get("best_score")
        if bs is not None:
            gap_closures.append(_gap_closure(base_eval.score, bs, SOTA))

    if len(gap_closures) < 1:
        return ExperimentReport("E1.6", False, "Phase-0 CI overlaps",
                                {"error": "no seeds completed"})

    # Load phase-0 variance as reference if available.
    phase0_report = RESULTS / "phase_0_report.json"
    phase0_note = "no phase-0 report found"
    if phase0_report.exists():
        try:
            p0 = json.loads(phase0_report.read_text())
            phase0_note = "phase-0 report found"
        except Exception:
            pass

    mean_gap_closure = sum(gap_closures) / len(gap_closures)
    # Pass: mean gap_closure ≥ -0.01 (no more than 1% SOTA-gap regression).
    passed = mean_gap_closure >= -0.01
    return ExperimentReport(
        "E1.6",
        passed,
        "Phase-0 score not regressed (mean gap_closure ≥ -0.01) with operators disabled",
        {
            "baseline_score": base_eval.score,
            "gap_closures": gap_closures,
            "mean_gap_closure": mean_gap_closure,
            "phase0_note": phase0_note,
        },
        description_ru=(
            "Регрессия фазы 0: прогон с отключёнными новыми операторами (debug/ensemble).\n"
            "Критерий: mean gap_closure ≥ −0.01 (не хуже фазы 0 более чем на 1% SOTA-gap)."
        ),
        runs=[{"seed": i, "gap_closure": gc} for i, gc in enumerate(gap_closures)],
        summary={"n_seeds": len(gap_closures), "mean_gap_closure": mean_gap_closure, "baseline_score": base_eval.score},
        key_metric="mean_gap_closure",
    )


# ----------------------------------------------------------------------
# E1.7 — Sanity on other datasets (1 seed each)
# ----------------------------------------------------------------------

_SANITY_BASELINES = {
    "sanity_a_diabetes": ("sanity_a_baseline.py", "diabetes.csv"),
    "sanity_b_ionosphere": ("sanity_b_baseline.py", "ionosphere.csv"),
}


def run_e1_7(
    config: AutoresearchConfig,
    *,
    n_seeds: int = 1,
) -> ExperimentReport:
    evaluator = SubprocessEvaluator(
        k_folds=config.k_folds, timeout_seconds=config.eval_timeout_seconds
    )

    # Load anchor σ for comparison.
    var_path = RESULTS / "variance_baseline.json"
    anchor_sigma: float | None = None
    if var_path.exists():
        try:
            anchor_sigma = json.loads(var_path.read_text()).get("sigma")
        except Exception:
            pass

    results_by_dataset: dict[str, Any] = {}
    all_passed = True

    for name, (baseline_file, _dataset) in _SANITY_BASELINES.items():
        baseline_path = BASELINES / baseline_file
        if not baseline_path.exists():
            results_by_dataset[name] = {"error": f"baseline file not found: {baseline_file}"}
            all_passed = False
            continue

        baseline_code = baseline_path.read_text(encoding="utf-8")
        base_eval = evaluator.evaluate(baseline_code, mode="full")
        if not base_eval.ok:
            results_by_dataset[name] = {"error": "baseline eval failed", "stderr": base_eval.stderr[:500]}
            all_passed = False
            continue

        deltas = []
        for i in range(n_seeds):
            run_id = f"E1.7-{name}-seed-{i}"
            cfg = config.model_copy(update={"run_id": run_id, "seeds": [i]})
            final = _run_subgraph(cfg, baseline_code, run_id)
            bs = final.get("best_score")
            if bs is not None:
                deltas.append(bs - base_eval.score)

        if not deltas:
            results_by_dataset[name] = {"error": "no seeds completed"}
            all_passed = False
            continue

        mean_delta = sum(deltas) / len(deltas)
        # Catastrophic failure = score dropped more than 5×σ (or 0.1 if no σ).
        threshold = -(anchor_sigma * 5 if anchor_sigma else 0.10)
        dataset_ok = mean_delta >= threshold
        if not dataset_ok:
            all_passed = False
        results_by_dataset[name] = {
            "baseline_score": base_eval.score,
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
        "E1.7",
        all_passed,
        "No catastrophic regressions on sanity datasets",
        {"anchor_sigma": anchor_sigma, "datasets": results_by_dataset},
        description_ru=(
            "Sanity-проверка на нескольких датасетах: diabetes и ionosphere.\n"
            "Критерий: нет катастрофических регрессий (mean_delta ≥ −5σ или −0.10)."
        ),
        runs=ds_runs or None,
        summary={"datasets_total": len(results_by_dataset), "datasets_passed": n_pass},
        key_metric="datasets_passed",
    )
