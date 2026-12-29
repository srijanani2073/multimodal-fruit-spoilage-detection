"""Open-set (semester 4) checks on small synthetic features.

    pytest -q tests/test_openset.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trimodal.openset import loco as L  # noqa: E402


def _toy(sep=3.0, seed=0):
    rng = np.random.default_rng(seed)
    rows, X = [], []
    centres = {}
    for f in ("A", "B", "C"):
        for lab, days in (("not_spoiled", range(1, 7)), ("spoiled", range(7, 11))):
            c = f"{f}/{lab}"
            centres[c] = rng.normal(size=32) * sep
            for d in days:
                for i in range(5):
                    rows.append({"fruit": f, "label": lab, "cls": c, "date": f"2025{d:04d}", "day": d})
                    X.append(centres[c] + rng.normal(size=32))
    return np.array(X, dtype=np.float32), pd.DataFrame(rows)


def test_day_folds_group_days():
    X, t = _toy()
    rows = np.flatnonzero(t["cls"] != "A/spoiled")
    fold = L.day_folds(t, rows, 5, seed=0)
    tt = t.iloc[rows].assign(fold=fold)
    assert (tt.groupby(["cls", "date"])["fold"].nunique() == 1).all()
    assert set(fold) == set(range(5))


def test_metrics_match_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=300), rng.normal(0.7, size=120)
    y = np.r_[np.zeros(300), np.ones(120)]
    assert L.auroc(a, b) == pytest.approx(roc_auc_score(y, np.r_[a, b]))
    assert L.aupr(a, b) == pytest.approx(average_precision_score(y, np.r_[a, b]))
    assert L.fpr95(a, b) == pytest.approx((a >= np.quantile(b, 0.05)).mean())


def test_round_separates_a_distinct_class():
    X, t = _toy(sep=3.0)
    df = L.run_round(X, t, "B/spoiled", k=3, seed=0)
    assert len(df) == len(t) and set(df["row"]) == set(range(len(t)))
    assert (df.loc[df["role"] == "id", "fold"] >= 0).all()
    assert df[list(L.FITTED)].notna().all().all()
    res = L.evaluate(df, t, "B/spoiled", L.FITTED).set_index("method")
    assert (res.loc[["knn", "mahalanobis", "class_gauss"], "auroc"] > 0.95).all()
    same = L.evaluate(df, t, "B/spoiled", L.FITTED, view="same", level="day")
    assert (same["n_id"] == 6).all() and (same["n_ood"] == 4).all()


def test_round_is_chance_without_signal():
    rng = np.random.default_rng(0)
    _, t = _toy()
    X = rng.normal(size=(len(t), 32)).astype(np.float32)
    df = L.run_round(X, t, "C/spoiled", k=3, seed=0)
    res = L.evaluate(df, t, "C/spoiled", L.FITTED)
    assert res["auroc"].between(0.3, 0.7).all()


def test_cluster_bootstrap_brackets_estimate():
    X, t = _toy(sep=0.4)
    df = L.run_round(X, t, "A/spoiled", k=3, seed=0)
    tt = t.iloc[df["row"].to_numpy()].reset_index(drop=True)
    o = (df["role"] == "ood").to_numpy()
    v = df["knn"].to_numpy()
    day = (tt["cls"] + "|" + tt["date"]).to_numpy()
    ci = L.cluster_bootstrap(v[~o], v[o], day[~o], day[o], n_boot=300)
    est = L.auroc(v[~o], v[o])
    assert ci["auroc_lo"] <= est <= ci["auroc_hi"]


def test_late_day_control():
    X, t = _toy()
    late = L.late_days(t, "A/not_spoiled", 2)
    assert sorted(t.loc[late, "day"].unique()) == [5, 6] and set(t.loc[late, "cls"]) == {"A/not_spoiled"}
    drop = (t["cls"] == "A/spoiled").to_numpy()
    df = L.run_masked(X, t, late, drop=drop, k=3, seed=0)
    assert set(df["row"]).isdisjoint(np.flatnonzero(drop))
    assert (df["role"] == "ood").sum() == late.sum()
    same = L.evaluate(df, t, "A/late_fresh", L.FITTED, view="same", level="day")
    assert (same["n_id"] == 4).all() and (same["n_ood"] == 2).all()


def test_run_round_equals_masked():
    X, t = _toy()
    a = L.run_round(X, t, "C/spoiled", k=3, seed=2)
    b = L.run_masked(X, t, (t["cls"] == "C/spoiled").to_numpy(), k=3, seed=2)
    pd.testing.assert_frame_equal(a, b)


def test_drift_curve():
    X, t = _toy(sep=3.0)
    c = L.drift_curve(X, t, "B")
    assert len(c) == 10 and list(c["day"]) == list(range(1, 11))
    assert c.loc[c["label"] == "spoiled", "dist"].mean() > c.loc[c["label"] == "not_spoiled", "dist"].mean()
