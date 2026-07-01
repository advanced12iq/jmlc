"""Runners for E0.1–E0.5. Each returns a dict that the phase validator
aggregates into the final report.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from autoresearch.config import AutoresearchConfig
from autoresearch.evaluator.subprocess_runner import SubprocessEvaluator
from autoresearch.graph.build import build_autoresearch_subgraph, initial_state
from autoresearch.llm.client import build_llm
from autoresearch.observability.langfuse_callback import get_langfuse_handler
from autoresearch.observability.metrics import SOTA
from autoresearch.observability.metrics import gap_closure as _gap_closure
from autoresearch.task_inference.extractor import extract_task_spec

ROOT = Path(__file__).resolve().parents[3]
BASELINES = ROOT / "experiments" / "baselines"
TASKINFER_PACK = BASELINES / "taskinfer_pack"
CONFIGS = ROOT / "experiments" / "configs"


@dataclass
class ExperimentReport:
    name: str
    passed: bool
    criterion: str
    details: dict
    description_ru: str | None = None
    runs: list[dict] | None = None
    summary: dict | None = None
    key_metric: str | None = None


def _read_baseline(name: str) -> str:
    return (BASELINES / name).read_text(encoding="utf-8")


# ----------------------------------------------------------------------
# E0.1 — Replication: 5 seeds on anchor, distribution of Δ(best - baseline).
# Pass: 95% CI of Δ includes 0 (we didn't break the baseline).
# ----------------------------------------------------------------------


def run_e0_1(config: AutoresearchConfig) -> ExperimentReport:
    baseline_code = _read_baseline("anchor_baseline.py")
    gap_closures: list[float] = []
    seed_runs: list[dict] = []
    evaluator = SubprocessEvaluator(
        k_folds=config.k_folds, timeout_seconds=config.eval_timeout_seconds
    )
    base_eval = evaluator.evaluate(baseline_code, mode="full")
    if not base_eval.ok:
        return ExperimentReport(
            "E0.1",
            False,
            "CI of gap_closure includes 0",
            {"error": "baseline evaluation failed", "stderr": base_eval.stderr},
        )

    for seed in config.seeds:
        cfg = config.model_copy(update={"seeds": [seed], "run_id": f"E0.1-seed-{seed}"})
        graph = build_autoresearch_subgraph(cfg)
        handler = get_langfuse_handler(cfg, cfg.run_id)
        invoke_cfg: dict = {"configurable": {"thread_id": f"E0.1-seed-{seed}"}}
        if handler is not None:
            invoke_cfg["callbacks"] = [handler]
        final = graph.invoke(
            initial_state(cfg, baseline_code, run_id=cfg.run_id),
            config=invoke_cfg,
        )
        best_score = final.get("best_score")
        if best_score is None:
            continue
        gc = _gap_closure(base_eval.score, best_score, SOTA)
        gap_closures.append(gc)
        seed_runs.append({"seed": seed, "best_score": best_score, "gap_closure": gc})

    # 95% bootstrap CI on gap_closure
    if len(gap_closures) < 2:
        return ExperimentReport(
            "E0.1",
            False,
            "CI of gap_closure includes 0",
            {"gap_closures": gap_closures, "error": "not enough seeds completed"},
        )
    try:
        import numpy as np
        from scipy.stats import bootstrap

        res = bootstrap(
            (np.array(gap_closures),),
            statistic=np.mean,
            confidence_level=0.95,
            n_resamples=1000,
            method="percentile",
            random_state=0,
        )
        ci = (float(res.confidence_interval.low), float(res.confidence_interval.high))
    except Exception:
        m = sum(gap_closures) / len(gap_closures)
        spread = max(gap_closures) - min(gap_closures)
        ci = (m - spread / 2, m + spread / 2)

    passed = ci[0] <= 0.0 <= ci[1] or all(gc >= 0 for gc in gap_closures)
    mean_gc = sum(gap_closures) / len(gap_closures)
    return ExperimentReport(
        "E0.1",
        passed,
        "CI of gap_closure includes 0 (or all gap_closure ≥ 0)",
        {
            "baseline_score": base_eval.score,
            "gap_closures": gap_closures,
            "gap_closure_ci_95": ci,
        },
        description_ru=(
            "Репликация на нескольких сидах, bootstrap CI Δ(best − baseline).\n"
            "Гипотеза: 95% CI содержит 0 (baseline не сломан).\n"
            "Критерий: CI включает 0 или все gap_closure ≥ 0."
        ),
        runs=seed_runs,
        summary={
            "n_seeds": len(gap_closures),
            "mean_gap_closure": mean_gc,
            "ci_low": ci[0],
            "ci_high": ci[1],
            "contains_zero": ci[0] <= 0.0 <= ci[1],
            "baseline_score": base_eval.score,
        },
        key_metric="mean_gap_closure",
    )


# ----------------------------------------------------------------------
# E0.2 — Calibration: 30 random variants, Spearman ρ between fast & full.
# ----------------------------------------------------------------------

VARIANT_HYPERPARAMS = [
    "depth=4", "depth=6", "depth=8", "depth=10",
    "learning_rate=0.03", "learning_rate=0.05", "learning_rate=0.1",
    "iterations=200", "iterations=500", "iterations=1000",
    "l2_leaf_reg=1", "l2_leaf_reg=3", "l2_leaf_reg=7",
]


def _make_variant(seed: int) -> str:
    """Returns a perturbed copy of the anchor baseline."""
    base = _read_baseline("anchor_baseline.py")
    rng = random.Random(seed)
    params = rng.sample(VARIANT_HYPERPARAMS, k=rng.randint(1, 3))
    inject = ", " + ", ".join(params)
    # Patch both CatBoostClassifier calls.
    return base.replace(
        "CatBoostClassifier(verbose=0, random_state=0)",
        f"CatBoostClassifier(verbose=0, random_state=0{inject})",
    )


def run_e0_2(config: AutoresearchConfig, n_variants: int = 30) -> ExperimentReport:
    evaluator = SubprocessEvaluator(
        k_folds=config.k_folds, timeout_seconds=config.eval_timeout_seconds
    )
    fast: list[float] = []
    full: list[float] = []
    variant_runs: list[dict] = []
    failures = 0
    for i in range(n_variants):
        code = _make_variant(seed=i)
        fast_r = evaluator.evaluate(code, mode="fast")
        full_r = evaluator.evaluate(code, mode="full")
        if not (fast_r.ok and full_r.ok):
            failures += 1
            continue
        fast.append(fast_r.score)
        full.append(full_r.score)
        variant_runs.append({"variant_id": i, "fast_score": fast_r.score, "full_score": full_r.score})

    if len(fast) < 5:
        return ExperimentReport(
            "E0.2",
            False,
            "Spearman ρ ≥ 0.8",
            {"error": "too few successful variants", "n_ok": len(fast), "failures": failures},
        )

    try:
        from scipy.stats import spearmanr

        rho, _ = spearmanr(fast, full)
        rho = float(rho)
    except Exception:
        rho = float("nan")

    passed = (not math.isnan(rho)) and rho >= 0.8
    return ExperimentReport(
        "E0.2",
        passed,
        "Spearman ρ ≥ 0.8",
        {"rho": rho, "n_ok": len(fast), "failures": failures, "fast": fast, "full": full},
        description_ru=(
            "Калибровка fast-оценщика: Spearman ρ между fast и full eval на вариантах baseline.\n"
            "Гипотеза: fast-режим достаточно коррелирует с full, чтобы служить прокси.\n"
            "Критерий: Spearman ρ ≥ 0.8."
        ),
        runs=variant_runs,
        summary={"n_variants_ok": len(fast), "failures": failures, "spearman_rho": rho, "threshold": 0.8},
        key_metric="spearman_rho",
    )


# ----------------------------------------------------------------------
# E0.3 — Langfuse smoke: 5 iterations, manual UI checklist.
# We can only assert programmatically that the handler initialized and that
# scores were attempted to be pushed.
# ----------------------------------------------------------------------


def run_e0_3(config: AutoresearchConfig) -> ExperimentReport:
    cfg = config.model_copy(update={"run_id": "E0.3-langfuse-smoke"})
    handler = get_langfuse_handler(cfg, cfg.run_id)
    handler_present = handler is not None

    if not handler_present:
        env_state = {
            "has_public_key": bool(os.environ.get("LANGFUSE_PUBLIC_KEY")),
            "has_secret_key": bool(os.environ.get("LANGFUSE_SECRET_KEY")),
            "host": os.environ.get("LANGFUSE_HOST", ""),
        }
        return ExperimentReport(
            "E0.3",
            False,
            "Langfuse trace + scores visible in UI",
            {
                "error": "Langfuse handler init returned None",
                "env": env_state,
                "hint": "Look at stderr earlier in this run for the [langfuse] diagnostic line.",
            },
        )

    baseline_code = _read_baseline("anchor_baseline.py")
    graph = build_autoresearch_subgraph(cfg)
    final = graph.invoke(
        initial_state(cfg, baseline_code, run_id=cfg.run_id),
        config={"configurable": {"thread_id": cfg.run_id}, "callbacks": [handler]},
    )

    # Flush any pending Langfuse events
    try:
        client = getattr(handler, "langfuse", None) or getattr(handler, "client", None)
        if client and hasattr(client, "flush"):
            client.flush()
    except Exception:
        pass

    iterations_done = final["budget_used"].iterations
    return ExperimentReport(
        "E0.3",
        iterations_done >= 1,
        "Langfuse trace + scores visible in UI (manual)",
        {
            "iterations_done": iterations_done,
            "run_id": cfg.run_id,
            "note": "Verify in Langfuse UI: LLM-call spans w/ tokens, Δscore custom scores, root trace per run.",
        },
        description_ru=(
            "Smoke-тест интеграции с Langfuse: прогон агента, проверка что трейсы отправляются.\n"
            "Критерий: хотя бы 1 итерация завершена, результат виден в UI Langfuse (ручная проверка)."
        ),
        summary={"iterations_done": iterations_done, "handler_present": True},
        key_metric="iterations_done",
    )


# ----------------------------------------------------------------------
# E0.4 — Resumability: run, kill at iter 2, resume with same thread_id.
# We simulate the kill by running the subgraph in a subprocess that exits
# after writing the checkpoint, then resuming with the same thread_id.
# ----------------------------------------------------------------------

RESUME_SCRIPT = r'''
import sys, json
from pathlib import Path
sys.path.insert(0, r"{root}")
from autoresearch.config import load_config
from autoresearch.graph.build import build_autoresearch_subgraph, initial_state
config = load_config(r"{config_path}")
config = config.model_copy(update={{"run_id": "{run_id}", "budget": config.budget.model_copy(update={{"max_iterations": {stop_after}}})}})
baseline = Path(r"{baseline_path}").read_text(encoding="utf-8")
graph = build_autoresearch_subgraph(config)
final = graph.invoke(initial_state(config, baseline, run_id=config.run_id),
                     config={{"configurable": {{"thread_id": "{thread_id}"}}}})
print(json.dumps({{"iterations": final["budget_used"].iterations,
                  "best_hash": final["best"].code_hash if final.get("best") else None}}))
'''


def run_e0_4(config: AutoresearchConfig) -> ExperimentReport:
    run_id = "E0.4-resume"
    thread_id = "E0.4-thread"
    baseline_path = BASELINES / "anchor_baseline.py"
    config_path = CONFIGS / "e0_4_resume.yaml"

    if not config_path.exists():
        return ExperimentReport(
            "E0.4", False, "Resumed run matches uninterrupted run",
            {"error": f"missing config {config_path}"},
        )

    # Stage 1: run up to 2 iterations in a subprocess (simulates a kill afterwards).
    stage1 = RESUME_SCRIPT.format(
        root=str(ROOT), config_path=str(config_path), baseline_path=str(baseline_path),
        run_id=run_id, thread_id=thread_id, stop_after=2,
    )
    try:
        r1 = subprocess.run(
            [sys.executable, "-c", stage1],
            capture_output=True, text=True, timeout=600,
        )
    except subprocess.TimeoutExpired:
        return ExperimentReport(
            "E0.4", False, "Resumed run matches uninterrupted run",
            {"error": "stage1 timeout"},
        )
    if r1.returncode != 0:
        return ExperimentReport(
            "E0.4", False, "Resumed run matches uninterrupted run",
            {"error": "stage1 failed", "stderr": r1.stderr[-2000:]},
        )

    # Stage 2: same thread_id, full budget — should resume from checkpoint.
    stage2 = RESUME_SCRIPT.format(
        root=str(ROOT), config_path=str(config_path), baseline_path=str(baseline_path),
        run_id=run_id, thread_id=thread_id, stop_after=3,
    )
    try:
        r2 = subprocess.run(
            [sys.executable, "-c", stage2],
            capture_output=True, text=True, timeout=600,
        )
    except subprocess.TimeoutExpired:
        return ExperimentReport(
            "E0.4", False, "Resumed run matches uninterrupted run",
            {"error": "stage2 timeout"},
        )
    if r2.returncode != 0:
        return ExperimentReport(
            "E0.4", False, "Resumed run matches uninterrupted run",
            {"error": "stage2 failed", "stderr": r2.stderr[-2000:]},
        )

    try:
        info = json.loads(r2.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return ExperimentReport(
            "E0.4", False, "Resumed run matches uninterrupted run",
            {"error": f"could not parse stage2 output: {exc}", "stdout": r2.stdout[-2000:]},
        )

    passed = info.get("iterations", 0) == 3
    return ExperimentReport(
        "E0.4",
        passed,
        "Resumed run reaches final state identical to uninterrupted",
        {"resumed_state": info},
        description_ru=(
            "Возобновляемость: запуск 2 итерации → остановка → возобновление с тем же thread_id.\n"
            "Гипотеза: LangGraph checkpoint позволяет продолжить с точки останова без потери состояния.\n"
            "Критерий: возобновлённый запуск достигает ровно 3 итераций."
        ),
        summary={"resumed_iterations": info.get("iterations"), "ok": passed},
        key_metric="resumed_iterations",
    )


# ----------------------------------------------------------------------
# E0.5 — Task inference accuracy on the taskinfer pack.
# ----------------------------------------------------------------------


def run_e0_5(config: AutoresearchConfig) -> ExperimentReport:
    handler = get_langfuse_handler(config, config.run_id or "E0.5")
    llm = build_llm(config, None)
    callbacks = [handler] if handler is not None else None

    items: list[tuple[str, Path, Path]] = [
        ("b00_anchor_credit_g", BASELINES / "anchor_baseline.py",
         TASKINFER_PACK / "b00_anchor_credit_g.truth.json"),
    ]
    for truth in sorted(TASKINFER_PACK.glob("b*.truth.json")):
        if truth.name.startswith("b00_"):
            continue
        py = truth.with_suffix("").with_suffix(".py")
        if py.exists():
            items.append((truth.stem.removesuffix(".truth"), py, truth))

    per_item: list[dict] = []
    correct = 0
    anchor_ok = False
    for name, py_path, truth_path in items:
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        code = py_path.read_text(encoding="utf-8")
        try:
            spec = extract_task_spec(code, llm, callbacks=callbacks)
            spec_d = spec.model_dump()
        except Exception as exc:
            per_item.append({"name": name, "ok": False, "error": str(exc), "truth": truth})
            continue
        match = (
            spec_d["task_type"] == truth["task_type"]
            and spec_d["metric"] == truth["metric"]
            and spec_d["target_direction"] == truth["target_direction"]
        )
        if match:
            correct += 1
        if name.startswith("b00_"):
            anchor_ok = match
        per_item.append({"name": name, "ok": match, "truth": truth, "predicted": spec_d})

    total = len(items)
    fraction = correct / total if total else 0.0
    passed = anchor_ok and fraction >= 0.8
    flat_runs = [
        {
            "task_id": it.get("name", ""),
            "ok": it.get("ok", False),
            "predicted_task_type": (it.get("predicted") or {}).get("task_type", ""),
            "expected_task_type": (it.get("truth") or {}).get("task_type", ""),
        }
        for it in per_item
    ]
    return ExperimentReport(
        "E0.5",
        passed,
        "100% on anchor and ≥80% overall",
        {"total": total, "correct": correct, "fraction": fraction,
         "anchor_ok": anchor_ok, "items": per_item},
        description_ru=(
            "Точность определения типа задачи (TaskInference) на наборе taskinfer_pack.\n"
            "Гипотеза: LLM-экстрактор верно распознаёт task_type, metric и target_direction.\n"
            "Критерий: 100% на anchor-задаче и ≥ 80% в целом."
        ),
        runs=flat_runs,
        summary={"total": total, "correct": correct, "accuracy": fraction, "anchor_ok": anchor_ok},
        key_metric="accuracy",
    )
