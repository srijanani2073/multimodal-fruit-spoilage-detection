"""Phase 1's task on frozen features: spoiled / not spoiled and days until spoilage on the manifest split.

Models are fitted on the train days' images; settings and the decision threshold are chosen on the val days;
everything is reported on the test days. Image predictions are averaged per day; a trajectory (one class's
test days, as in Phase 1) is scored by the mean of its days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from .features import l2
from .loco import auroc

C_GRID = (0.01, 0.1, 1.0)
ALPHA_GRID = (1.0, 10.0, 100.0, 1000.0)


def day_table(t: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """Mean prediction per (class, day) with the day's label, target and split."""
    d = t.assign(pred=pred).groupby(["cls", "date"], as_index=False).agg(
        fruit=("fruit", "first"), label=("label", "first"), day=("day", "first"), split=("split", "first"),
        days_until=("days_until", "first"), pred=("pred", "mean"))
    d["y"] = (d["label"] == "spoiled").astype(int)
    return d


def _auc(y, s):
    y = np.asarray(y)
    return auroc(s[y == 0], s[y == 1]) if 0 < y.sum() < len(y) else np.nan


def best_threshold(y, s) -> float:
    """Threshold with the highest F1 on (y, s); ties go to the middle of the best range."""
    cand = np.unique(s)
    f1 = np.array([f1_score(y, s >= c, zero_division=0) for c in cand])
    best = cand[f1 == f1.max()]
    return float((best.min() + best.max()) / 2)


def classify(X: np.ndarray, t: pd.DataFrame) -> dict:
    """Day scores for every day, the chosen C and threshold; trained on train images, tuned on val days."""
    Z = l2(X)
    y = (t["label"] == "spoiled").to_numpy().astype(int)
    tr, va = (t["split"] == "train").to_numpy(), (t["split"] == "val").to_numpy()
    sc = StandardScaler().fit(Z[tr])
    best = None
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Z[tr]), y[tr])
        days = day_table(t, clf.predict_proba(sc.transform(Z))[:, 1])
        v = days[days["split"] == "val"]
        a = _auc(v["y"], v["pred"].to_numpy())
        if best is None or a > best[0]:
            best = (a, C, days)
    _, C, days = best
    v = days[days["split"] == "val"]
    return {"days": days, "C": C, "threshold": best_threshold(v["y"].to_numpy(), v["pred"].to_numpy())}


def class_metrics(days: pd.DataFrame, thr: float, split: str = "test") -> dict:
    d = days[days["split"] == split]
    traj = d.groupby("cls", as_index=False).agg(y=("y", "first"), pred=("pred", "mean"))
    out = {"n_days": len(d), "day_auc": _auc(d["y"], d["pred"].to_numpy()),
           "day_f1": f1_score(d["y"], d["pred"] >= thr, zero_division=0),
           "n_traj": len(traj), "traj_auc": _auc(traj["y"], traj["pred"].to_numpy()),
           "traj_f1": f1_score(traj["y"], traj["pred"] >= thr, zero_division=0)}
    return out


def fuse_days(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Late fusion: mean of two modalities' day scores on the days both have."""
    m = a.merge(b[["cls", "date", "pred"]], on=["cls", "date"], suffixes=("", "_b"))
    return m.assign(pred=(m["pred"] + m["pred_b"]) / 2).drop(columns="pred_b")


def regress(X: np.ndarray, t: pd.DataFrame, target: str = "days_until") -> dict:
    """Ridge on train images; alpha chosen on val days (lowest MAE); day predictions for every day."""
    Z = l2(X)
    tr = (t["split"] == "train").to_numpy()
    sc = StandardScaler().fit(Z[tr])
    best = None
    for a in ALPHA_GRID:
        reg = Ridge(alpha=a).fit(sc.transform(Z[tr]), t[target].to_numpy()[tr])
        days = day_table(t, reg.predict(sc.transform(Z)))
        v = days[days["split"] == "val"]
        mae = mean_absolute_error(v["days_until"], v["pred"])
        if best is None or mae < best[0]:
            best = (mae, a, days)
    return {"days": best[2], "alpha": best[1]}


def reg_metrics(days: pd.DataFrame, split: str = "test") -> dict:
    d = days[days["split"] == split]
    last = d.sort_values("day").groupby("cls").tail(1)

    def m(x, prefix):
        return {f"{prefix}_mae": mean_absolute_error(x["days_until"], x["pred"]),
                f"{prefix}_rmse": float(np.sqrt(mean_squared_error(x["days_until"], x["pred"]))),
                f"{prefix}_r2": r2_score(x["days_until"], x["pred"]) if len(x) > 1 else np.nan}
    return {"n_days": len(d), **m(d, "day"), "n_traj": len(last), **m(last, "traj")}


def bootstrap_day_auc(days: pd.DataFrame, n_boot: int = 2000, seed: int = 0, split: str = "test") -> tuple:
    """95% interval of the test-day AUC, resampling days."""
    d = days[days["split"] == split]
    y, s = d["y"].to_numpy(), d["pred"].to_numpy()
    rng = np.random.default_rng(seed)
    vals = [_auc(y[i], s[i]) for i in (rng.integers(len(d), size=len(d)) for _ in range(n_boot))]
    vals = np.array([v for v in vals if np.isfinite(v)])
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
