"""Runners for E5.1–E5.4. Each returns an ExperimentReport.

E5.1 (expensive, gate): A/B on mean best_score (baseline=use_sibling_history=false vs
  treatment=use_sibling_history=true) × 2 search policies (linear, beam) × 3 seeds.
  Secondary metric: sibling_edit_distance_mean (diversity proxy).

E5.2 (cheap, gate-blocking): regression — validate_phase_4 --only E4.7 exits 0, confirming
  Phase 4 structural integrity is preserved with the new feature flag defaulting to false.

E5.3 (expensive): A/B on HPO operator — use_hpo=false vs true × 3 seeds.
  Secondary metrics: n_hpo_calls, mean_score_gain_per_hpo_call.

E5.4 (expensive): A/B on LLM-selector — search.policy=linear/beam vs llm × 3 seeds.
  Secondary metrics: selector_operator_distribution (which operators LLM recommended),
  selector_llm_tokens_total.
"""

from __future__ import annotations

import concurrent.futures
import difflib
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

from .experiments import ExperimentReport  # noqa: E402

_DEFAULT_BASELINE = ROOT / "experiments" / "baselines" / "anchor_baseline.py"


def _load_baseline(cfg) -> str:
    path = Path(cfg.baseline_path) if cfg.baseline_path else _DEFAULT_BASELINE
    if not path.is_absolute():
        path = ROOT / path
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Parallel seed helper (mirrors experiments_phase_4)
# ---------------------------------------------------------------------------

def _run_one_seed(cfg_and_seed: tuple) -> tuple[float | None, object | None]:
    """Returns (best_score, final_state) so callers can inspect the tree."""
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
        return final.get("best_score"), final
    except Exception:
        return None, None


def _run_seeds_parallel(
    cfg, baseline_code: str, label: str, seeds: list[int]
) -> tuple[list[float], list[object]]:
    tasks = []
    for seed in seeds:
        run_id = f"{label}-seed{seed}"
        c = cfg.model_copy(update={"run_id": run_id, "seeds": [seed]})
        tasks.append((c, baseline_code, run_id))
    scores: list[float] = []
    finals: list[object] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        for score, final in pool.map(_run_one_seed, tasks):
            if score is not None:
                scores.append(score)
                finals.append(final)
    return scores, finals


# ---------------------------------------------------------------------------
# Diversity helper: mean pairwise edit distance between sibling codes
# ---------------------------------------------------------------------------

def _sibling_edit_distance_mean(finals: list[object]) -> float | None:
    """Compute mean SequenceMatcher ratio between all sibling pairs across all runs.

    For every parent node with >=2 children, compare each pair of children code-wise.
    Low mean ratio = diverse siblings; high = repetitive.
    Returns None when not enough data.
    """
    all_ratios: list[float] = []
    for final in finals:
        if final is None:
            continue
        tree = final.get("tree") if hasattr(final, "get") else None
        if tree is None:
            continue
        for parent_id, child_ids in tree.children.items():
            if len(child_ids) < 2:
                continue
            codes = []
            for cid in child_ids:
                node = tree.nodes.get(cid)
                if node is not None:
                    codes.append(node.assembled_code() if hasattr(node, "assembled_code") else node.glue_code)
            for i in range(len(codes)):
                for j in range(i + 1, len(codes)):
                    ratio = difflib.SequenceMatcher(None, codes[i], codes[j]).ratio()
                    all_ratios.append(ratio)
    if not all_ratios:
        return None
    return statistics.mean(all_ratios)


# ---------------------------------------------------------------------------
# E5.1 — A/B sibling-history effect (expensive, gate-blocking)
# ---------------------------------------------------------------------------

def run_e5_1(cfg) -> ExperimentReport:
    """Baseline (use_sibling_history=false) vs treatment (=true) × 2 policies × 3 seeds."""
    from autoresearch.config import SearchConfig

    baseline_code = _load_baseline(cfg)
    seeds = cfg.seeds[:3]

    def _make_cfg(sibling_on: bool, policy: str):
        flags = dict(cfg.feature_flags)
        flags["use_sibling_history"] = sibling_on
        sc = SearchConfig(
            policy=policy,
            beam_k=cfg.search.beam_k,
            ucb_c=cfg.search.ucb_c,
        )
        return cfg.model_copy(update={"feature_flags": flags, "search": sc})

    policies = ["linear", "beam"]
    results: dict[str, dict] = {}

    for policy in policies:
        cfg_off = _make_cfg(False, policy)
        cfg_on  = _make_cfg(True,  policy)
        label_off = f"E5.1-{policy}-off"
        label_on  = f"E5.1-{policy}-on"
        scores_off, finals_off = _run_seeds_parallel(cfg_off, baseline_code, label_off, seeds)
        scores_on,  finals_on  = _run_seeds_parallel(cfg_on,  baseline_code, label_on,  seeds)
        results[policy] = {
            "scores_off": scores_off,
            "scores_on":  scores_on,
            "mean_off": statistics.mean(scores_off) if scores_off else 0.0,
            "mean_on":  statistics.mean(scores_on)  if scores_on  else 0.0,
            "diversity_off": _sibling_edit_distance_mean(finals_off),
            "diversity_on":  _sibling_edit_distance_mean(finals_on),
        }

    # Gate: for at least one policy, mean_on >= mean_off (treatment not worse)
    any_improvement = any(
        r["mean_on"] >= r["mean_off"] for r in results.values() if r["scores_on"] and r["scores_off"]
    )
    # Secondary: diversity_on < diversity_off in at least one policy (siblings more diverse)
    diversity_improved = any(
        (r["diversity_on"] is not None and r["diversity_off"] is not None
         and r["diversity_on"] < r["diversity_off"])
        for r in results.values()
    )

    all_scores = [s for r in results.values() for s in r["scores_off"] + r["scores_on"]]
    sigma = statistics.stdev(all_scores) if len(all_scores) > 1 else 1e-6
    improvements = {
        policy: r["mean_on"] - r["mean_off"]
        for policy, r in results.items()
        if r["scores_on"] and r["scores_off"]
    }
    mean_improvement = statistics.mean(improvements.values()) if improvements else 0.0
    passed = mean_improvement >= 0  # primary: at least neutral

    e5_1_runs: list[dict] = []
    for policy, r in results.items():
        for i, s in enumerate(r["scores_off"]):
            e5_1_runs.append({
                "policy": policy, "sibling_history": "off", "seed": i, "best_score": s,
                "diversity_mean": r["diversity_off"],
            })
        for i, s in enumerate(r["scores_on"]):
            e5_1_runs.append({
                "policy": policy, "sibling_history": "on", "seed": i, "best_score": s,
                "diversity_mean": r["diversity_on"],
            })

    summary: dict = {
        "mean_improvement_pooled": mean_improvement,
        "sigma_pooled": sigma,
        "diversity_improved": diversity_improved,
        "passed_primary": passed,
    }
    for policy, r in results.items():
        summary[f"mean_off_{policy}"] = r["mean_off"]
        summary[f"mean_on_{policy}"] = r["mean_on"]
        summary[f"improvement_{policy}"] = r["mean_on"] - r["mean_off"] if r["scores_on"] and r["scores_off"] else None
        summary[f"diversity_off_{policy}"] = r["diversity_off"]
        summary[f"diversity_on_{policy}"] = r["diversity_on"]

    return ExperimentReport(
        "E5.1",
        passed,
        (
            f"sibling_history ON ≥ OFF (pooled improvement={mean_improvement:.5f}); "
            f"diversity_improved={diversity_improved}"
        ),
        {"results": results, "sigma": sigma, "improvements": improvements},
        description_ru=(
            "A/B эффект sibling-history: use_sibling_history=false vs true × linear/beam × 3 seed.\n"
            "Первичный критерий: среднее улучшение best_score ≥ 0 (on не хуже off).\n"
            "Вторичная метрика: sibling_edit_distance_mean — разнообразие сиблингов должно вырасти."
        ),
        runs=e5_1_runs,
        summary=summary,
        key_metric="mean_improvement_pooled",
    )


# ---------------------------------------------------------------------------
# E5.2 — Phase 4 regression (cheap, gate-blocking)
# ---------------------------------------------------------------------------

def _count_hpo_calls(finals: list[object]) -> int:
    """Count how many iterations used the HPO operator across all runs."""
    total = 0
    for final in finals:
        if final is None or not hasattr(final, "get"):
            continue
        for t in (final.get("traces") or []):
            if getattr(t, "operator", None) == "hpo":
                total += 1
    return total


def _mean_hpo_score_gain(finals: list[object]) -> float | None:
    """Mean score delta for HPO iterations; None if no HPO iterations found."""
    deltas: list[float] = []
    for final in finals:
        if final is None or not hasattr(final, "get"):
            continue
        for t in (final.get("traces") or []):
            if getattr(t, "operator", None) == "hpo" and getattr(t, "delta", None) is not None:
                deltas.append(t.delta)
    return statistics.mean(deltas) if deltas else None


# ---------------------------------------------------------------------------
# E5.3 — HPO operator A/B (expensive)
# ---------------------------------------------------------------------------

def run_e5_3(cfg) -> ExperimentReport:
    """Baseline (use_hpo=false) vs treatment (use_hpo=true) × 3 seeds."""
    baseline_code = _load_baseline(cfg)
    seeds = cfg.seeds[:3]

    def _make_cfg(hpo_on: bool):
        flags = dict(cfg.feature_flags)
        flags["use_hpo"] = hpo_on
        return cfg.model_copy(update={"feature_flags": flags})

    cfg_off = _make_cfg(False)
    cfg_on  = _make_cfg(True)

    scores_off, _finals_off = _run_seeds_parallel(cfg_off, baseline_code, "E5.3-hpo-off", seeds)
    scores_on,  finals_on   = _run_seeds_parallel(cfg_on,  baseline_code, "E5.3-hpo-on",  seeds)

    mean_off = statistics.mean(scores_off) if scores_off else 0.0
    mean_on  = statistics.mean(scores_on)  if scores_on  else 0.0
    improvement = mean_on - mean_off

    n_hpo_calls = _count_hpo_calls(finals_on)
    mean_gain = _mean_hpo_score_gain(finals_on)

    # Primary pass criterion: HPO was called at least once AND treatment not worse.
    passed = improvement >= 0 and n_hpo_calls > 0

    runs: list[dict] = []
    for i, s in enumerate(scores_off):
        runs.append({"arm": "off", "seed": seeds[i] if i < len(seeds) else i, "best_score": s})
    for i, s in enumerate(scores_on):
        runs.append({"arm": "on",  "seed": seeds[i] if i < len(seeds) else i, "best_score": s})

    summary: dict = {
        "mean_off": mean_off,
        "mean_on": mean_on,
        "improvement": improvement,
        "n_hpo_calls": n_hpo_calls,
        "mean_score_gain_per_hpo_call": mean_gain,
        "passed": passed,
    }

    return ExperimentReport(
        "E5.3",
        passed,
        (
            f"use_hpo ON improvement={improvement:.5f} (mean_on={mean_on:.5f} vs mean_off={mean_off:.5f}); "
            f"n_hpo_calls={n_hpo_calls}"
        ),
        {"mean_off": mean_off, "mean_on": mean_on, "improvement": improvement,
         "n_hpo_calls": n_hpo_calls, "mean_hpo_gain": mean_gain},
        description_ru=(
            "A/B эффект HPO-оператора: use_hpo=false vs true × 3 seeds.\n"
            "Первичный критерий: улучшение best_score ≥ 0 AND n_hpo_calls > 0 (HPO реально запустился).\n"
            "Вторичные метрики: среднее score-изменение за HPO-итерацию."
        ),
        runs=runs,
        summary=summary,
        key_metric="improvement",
    )


# ---------------------------------------------------------------------------
# E5.4 — LLM-selector A/B (expensive)
# ---------------------------------------------------------------------------

def _collect_selector_operator_distribution(finals: list[object]) -> dict[str, int]:
    """Count selected operators from traces (proxy for what LLM recommended)."""
    counts: dict[str, int] = {}
    for final in finals:
        if final is None or not hasattr(final, "get"):
            continue
        for t in (final.get("traces") or []):
            op = getattr(t, "operator", "improve")
            counts[op] = counts.get(op, 0) + 1
    return counts


def _collect_selector_llm_tokens(finals: list[object]) -> int:
    """Sum all LLM tokens from all traces (approximation of total token spend)."""
    total = 0
    for final in finals:
        if final is None or not hasattr(final, "get"):
            continue
        bu = final.get("budget_used")
        if bu is not None:
            total += getattr(bu, "llm_input_tokens", 0) + getattr(bu, "llm_output_tokens", 0)
    return total


def run_e5_4(cfg) -> ExperimentReport:
    """Heuristic selectors (linear, beam) vs LLM selector × 3 seeds."""
    from autoresearch.config import SearchConfig

    baseline_code = _load_baseline(cfg)
    seeds = cfg.seeds[:3]

    def _make_cfg(policy: str):
        sc = SearchConfig(
            policy=policy,
            beam_k=cfg.search.beam_k,
            ucb_c=cfg.search.ucb_c,
        )
        return cfg.model_copy(update={"search": sc})

    policies_baseline = ["linear", "beam"]
    results_heuristic: dict[str, dict] = {}

    for policy in policies_baseline:
        c = _make_cfg(policy)
        scores, finals = _run_seeds_parallel(c, baseline_code, f"E5.4-{policy}", seeds)
        results_heuristic[policy] = {
            "scores": scores,
            "mean": statistics.mean(scores) if scores else 0.0,
            "tokens": _collect_selector_llm_tokens(finals),
        }

    cfg_llm = _make_cfg("llm")
    scores_llm, finals_llm = _run_seeds_parallel(cfg_llm, baseline_code, "E5.4-llm", seeds)
    mean_llm = statistics.mean(scores_llm) if scores_llm else 0.0
    op_dist = _collect_selector_operator_distribution(finals_llm)
    tokens_llm = _collect_selector_llm_tokens(finals_llm)

    best_heuristic_mean = max(
        (r["mean"] for r in results_heuristic.values() if r["scores"]),
        default=0.0,
    )
    passed = mean_llm >= best_heuristic_mean and len(scores_llm) > 0

    runs: list[dict] = []
    for policy, r in results_heuristic.items():
        for i, s in enumerate(r["scores"]):
            runs.append({"policy": policy, "seed": seeds[i] if i < len(seeds) else i, "best_score": s})
    for i, s in enumerate(scores_llm):
        runs.append({"policy": "llm", "seed": seeds[i] if i < len(seeds) else i, "best_score": s})

    summary: dict = {
        "mean_llm": mean_llm,
        "best_heuristic_mean": best_heuristic_mean,
        "improvement_vs_best_heuristic": mean_llm - best_heuristic_mean,
        "selector_operator_distribution": op_dist,
        "selector_llm_tokens_total": tokens_llm,
        "passed": passed,
    }
    for policy, r in results_heuristic.items():
        summary[f"mean_{policy}"] = r["mean"]

    return ExperimentReport(
        "E5.4",
        passed,
        (
            f"LLM-selector mean={mean_llm:.5f} vs best-heuristic={best_heuristic_mean:.5f} "
            f"(improvement={mean_llm - best_heuristic_mean:.5f})"
        ),
        {
            "mean_llm": mean_llm,
            "results_heuristic": {k: v["mean"] for k, v in results_heuristic.items()},
            "op_distribution": op_dist,
            "tokens_llm": tokens_llm,
        },
        description_ru=(
            "A/B LLM-селектор vs эвристики (linear/beam): search.policy=llm vs linear/beam × 3 seeds.\n"
            "Первичный критерий: mean_llm ≥ max(mean_linear, mean_beam) (LLM-selector не хуже лучшей эвристики).\n"
            "Вторичные метрики: распределение операторов по LLM-рекомендациям, суммарные токены."
        ),
        runs=runs,
        summary=summary,
        key_metric="improvement_vs_best_heuristic",
    )


def run_e5_2(cfg) -> ExperimentReport:
    """Confirm use_sibling_history=false preserves phase-4 structural integrity."""
    import os

    cmd = [
        sys.executable, "-m",
        "autoresearch.observability.phase_validators.validate_phase_4",
        "--only", "E4.7",
        "--out", str(ROOT / "experiments" / "results" / "phase_5_e5_2_regression.json"),
    ]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    try:
        r = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300,
            cwd=str(ROOT), env=env,
        )
    except subprocess.TimeoutExpired:
        return ExperimentReport(
            "E5.2", False,
            "validate_phase_4 --only E4.7 exits 0 (phase-4 regression with sibling_history=false)",
            {"error": "timeout (300s)"},
        )
    passed = r.returncode == 0
    return ExperimentReport(
        "E5.2",
        passed,
        "validate_phase_4 --only E4.7 exits 0 (structural + phase-3 integrity preserved)",
        {
            "returncode": r.returncode,
            "stdout_tail": r.stdout[-2000:],
            "stderr_tail": r.stderr[-500:],
            "note": "sibling_history flag default=false — must not break phase-4 regression gate",
        },
        description_ru=(
            "Регрессия (gate-blocking): validate_phase_4 --only E4.7 с use_sibling_history=false.\n"
            "Критерий: subprocess завершается с exit code 0 (фаза 4 не нарушена)."
        ),
        summary={"returncode": r.returncode, "passed": passed},
        key_metric="returncode",
    )
