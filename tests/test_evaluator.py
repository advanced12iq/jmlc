"""End-to-end test for the subprocess-based CatBoost evaluator using a tiny
self-contained code string (no external dataset required)."""

from __future__ import annotations

import textwrap

import pytest

from autoresearch.evaluator.subprocess_runner import SubprocessEvaluator

SELF_CONTAINED_BASELINE = textwrap.dedent("""
    import json
    import os
    import numpy as np
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split, StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X, y = make_classification(n_samples=300, n_features=10, random_state=0)
    mode = os.environ.get("AUTORESEARCH_EVAL_MODE", "fast")
    if mode == "fast":
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
        s = StandardScaler().fit(Xtr)
        m = LogisticRegression(max_iter=500).fit(s.transform(Xtr), ytr)
        score = float(roc_auc_score(yte, m.predict_proba(s.transform(Xte))[:, 1]))
        print(json.dumps({"score": score, "fold_scores": [score]}))
    else:
        k = int(os.environ.get("AUTORESEARCH_K_FOLDS", "3"))
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
        scores = []
        for tr, te in skf.split(X, y):
            s = StandardScaler().fit(X[tr])
            m = LogisticRegression(max_iter=500).fit(s.transform(X[tr]), y[tr])
            scores.append(float(roc_auc_score(y[te], m.predict_proba(s.transform(X[te]))[:, 1])))
        print(json.dumps({"score": float(sum(scores)/len(scores)), "fold_scores": scores}))
""").strip()


@pytest.mark.timeout(60)
def test_fast_mode():
    ev = SubprocessEvaluator(k_folds=3, timeout_seconds=60)
    res = ev.evaluate(SELF_CONTAINED_BASELINE, mode="fast")
    assert res.ok, res.stderr
    assert 0.5 <= res.score <= 1.0
    assert res.ci_lo == res.ci_hi == res.score


@pytest.mark.timeout(60)
def test_full_mode():
    ev = SubprocessEvaluator(k_folds=3, timeout_seconds=60)
    res = ev.evaluate(SELF_CONTAINED_BASELINE, mode="full")
    assert res.ok, res.stderr
    assert len(res.fold_scores) == 3
    assert res.ci_lo <= res.score <= res.ci_hi


@pytest.mark.timeout(30)
def test_failure_captured():
    ev = SubprocessEvaluator(k_folds=3, timeout_seconds=20)
    res = ev.evaluate("raise RuntimeError('boom')", mode="fast")
    assert not res.ok
    assert "boom" in res.stderr or "RuntimeError" in res.stderr
