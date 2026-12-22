"""Temperature scaling, split and leave-one-out conformal prediction (C5), and cost-sensitive decisions (E5).

Binary task: class 1 = spoiled. Probabilities are P(spoiled) unless stated otherwise.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import beta


# ----------------------------------------------------------------------------- temperature scaling
def _log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def nll(logits, labels, T: float = 1.0) -> float:
    lp = _log_softmax(np.asarray(logits, float) / T)
    return float(-lp[np.arange(len(labels)), np.asarray(labels)].mean())


def fit_temperature(logits, labels, bounds=(0.05, 20.0)) -> float:
    """T minimising the negative log-likelihood of ``logits`` (N, 2), searched on log T."""
    res = minimize_scalar(lambda lt: nll(logits, labels, math.exp(lt)), bounds=tuple(map(math.log, bounds)),
                          method="bounded")
    return float(math.exp(res.x))


def prob_spoiled(logits, T: float = 1.0) -> np.ndarray:
    return np.exp(_log_softmax(np.asarray(logits, float) / T))[:, 1]


def reliability_bins(labels, probs, n_bins: int = 10) -> list[dict]:
    """Per bin of the predicted class's confidence: count, mean confidence, accuracy (for the diagram)."""
    y, p = np.asarray(labels), np.asarray(probs, float)
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    out = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            out.append({"bin": b, "lo": b / n_bins, "hi": (b + 1) / n_bins, "n": int(m.sum()),
                        "confidence": float(conf[m].mean()), "accuracy": float((pred[m] == y[m]).mean())})
    return out


# ----------------------------------------------------------------------------- conformal prediction
def nonconformity(probs, labels) -> np.ndarray:
    """1 - p(y|x)."""
    p, y = np.asarray(probs, float), np.asarray(labels)
    return np.where(y == 1, 1 - p, p)


def conformal_quantile(cal_scores, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest calibration score; +inf when that rank exceeds n."""
    s = np.sort(np.asarray(cal_scores, float))
    k = math.ceil((len(s) + 1) * (1 - alpha))
    return float("inf") if k > len(s) else float(s[k - 1])


def prediction_sets(probs, qhat: float) -> list[tuple]:
    """For each input, the labels whose nonconformity is at most qhat: (), (0,), (1,) or (0, 1)."""
    out = []
    for p in np.asarray(probs, float):
        out.append(tuple(y for y, s in ((0, p), (1, 1 - p)) if s <= qhat))
    return out


def set_summary(sets, labels) -> dict:
    y = np.asarray(labels)
    covered = np.array([yy in s for s, yy in zip(sets, y)])
    sizes = np.array([len(s) for s in sets])
    k, n = int(covered.sum()), len(y)
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return {"n": n, "coverage": float(covered.mean()), "coverage 95% CI": [float(lo), float(hi)],
            "mean set size": float(sizes.mean()), "share {both}": float((sizes == 2).mean()),
            "share empty": float((sizes == 0).mean()),
            "share {spoiled}": float(np.mean([s == (1,) for s in sets])),
            "share {not spoiled}": float(np.mean([s == (0,) for s in sets]))}


def coverage_bounds(n_cal: int, alpha: float) -> tuple[float, float]:
    """Marginal coverage of split conformal with n_cal exchangeable calibration points:
    1 - alpha <= coverage <= 1 - alpha + 1/(n_cal + 1) (the upper bound holds without ties)."""
    return 1 - alpha, min(1.0, 1 - alpha + 1 / (n_cal + 1))


def loo_conformal_sets(probs, labels, alpha: float) -> list[tuple]:
    """Each item's set from the quantile of the other items' scores (pooled leave-one-out calibration)."""
    s = nonconformity(probs, labels)
    sets = []
    for i in range(len(s)):
        q = conformal_quantile(np.delete(s, i), alpha)
        sets.append(prediction_sets([probs[i]], q)[0])
    return sets


# ----------------------------------------------------------------------------- cost-sensitive decisions
def decide(probs, threshold: float, ood=None, ood_cut: float = np.inf) -> np.ndarray:
    """0 / 1 prediction, or -1 for 'route to a human' when the OOD score exceeds ``ood_cut``."""
    d = (np.asarray(probs) >= threshold).astype(int)
    if ood is not None:
        d = np.where(np.asarray(ood) > ood_cut, -1, d)
    return d


def expected_cost(labels, decisions, c_fn: float, c_fp: float = 1.0, c_manual: float = 0.5) -> float:
    """Mean cost per item: c_fn for a missed spoiled item, c_fp for a false alarm, c_manual per routed item."""
    y, d = np.asarray(labels), np.asarray(decisions)
    cost = np.where(d == -1, c_manual, np.where((d == 0) & (y == 1), c_fn, np.where((d == 1) & (y == 0), c_fp, 0.0)))
    return float(cost.mean())


def optimal_policy(labels, probs, c_fn, c_fp=1.0, c_manual=0.5, ood=None, thresholds=None, abstain=True) -> dict:
    """Threshold (and OOD cut-off) minimising expected cost on the given data.
    Ties are broken towards the threshold closest to 0.5 and the fewest routed items."""
    thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2) if thresholds is None else thresholds
    cuts = [np.inf]
    if abstain and ood is not None:
        cuts += sorted(set(np.asarray(ood, float)), reverse=True)
    best = None
    for t in thresholds:
        for c in cuts:
            d = decide(probs, t, ood, c)
            key = (expected_cost(labels, d, c_fn, c_fp, c_manual), abs(t - 0.5), int((d == -1).sum()))
            if best is None or key < best[0]:
                best = (key, float(t), float(c))
    return {"cost": best[0][0], "threshold": best[1], "ood_cut": best[2]}


def budget_routing(probs, threshold, ood, budget: float = 0.10) -> np.ndarray:
    """Route the floor(budget * n) items with the highest OOD score (at least one if n >= 1/budget)."""
    d = decide(probs, threshold)
    k = int(math.floor(budget * len(d) + 1e-9))
    if k > 0:
        d[np.argsort(-np.asarray(ood, float), kind="stable")[:k]] = -1
    return d
