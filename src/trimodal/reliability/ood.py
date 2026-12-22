"""Out-of-distribution scores, thresholds, detection metrics and abstention (C2, E3).

Every score is oriented so that a higher value means "more likely out of distribution".
Model outputs come with a leading seed axis: logits (S, N, 2), final-day representation H (S, N, d).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from ..data import TrajectoryDataset, collate
from ..model import load_checkpoint


# ----------------------------------------------------------------------------- single-day inputs
def single_day_dataset(dataset: TrajectoryDataset, drop: tuple = ()) -> TrajectoryDataset:
    """Every day of every trajectory as its own one-day trajectory; ``drop`` removes sensors
    ('rgb', 'ir', 'gas') from every day (masked-modality controls)."""
    out = []
    for t in dataset.trajectories:
        for d in t["days"]:
            d1 = dict(d, delta=0.0)
            if "rgb" in drop:
                d1["rgb"] = None
            if "ir" in drop:
                d1["ir"] = None
            if "gas" in drop:
                d1["gas_avail"] = False
            out.append({"fruit": t["fruit"], "label": t["label"], "days": [d1], "trajectory": t["fruit"] + f"_{t['label']}"})
    return TrajectoryDataset(None, f"{dataset.split}_days", trajectories=out)


@torch.no_grad()
def run_ensemble(checkpoints: dict, variant: str, dataset, device: str, batch_size: int = 32,
                 features: bool = True, log=print) -> dict:
    """Logits (S, N, 2) and, for intermediate-fusion models with ``features``, H_T (S, N, d)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    logits, H = [], []
    for seed in sorted(checkpoints):
        model = load_checkpoint(checkpoints[seed], variant, device).eval()
        use_f = features and model.fusion_type == "intermediate"
        lg, hs = [], []
        for batch in loader:
            out = model(batch, return_features=use_f)
            lg.append(out["cls_logits"].float().cpu())
            if use_f:
                hs.append(out["H_T"].float().cpu())
        logits.append(torch.cat(lg).numpy())
        if use_f:
            H.append(torch.cat(hs).numpy())
        del model
        if device == "mps":
            torch.mps.empty_cache()
        log(f"  seed {seed} done")
    return {"logits": np.stack(logits), "H": np.stack(H) if H else None}


# ----------------------------------------------------------------------------- scores
def _softmax(logits):
    z = logits - logits.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def mean_prob(logits) -> np.ndarray:
    """Seed-averaged P(class): (N, 2)."""
    return _softmax(logits).mean(0)


def msp_score(logits) -> np.ndarray:
    return 1.0 - mean_prob(logits).max(-1)


def energy_score(logits, T: float = 1.0) -> np.ndarray:
    f = logits.mean(0) / T
    m = f.max(-1)
    return -(T * (m + np.log(np.exp(f - m[:, None]).sum(-1))))


def ensemble_score(logits) -> np.ndarray:
    return _softmax(logits)[..., 1].var(0)


class Mahalanobis:
    """Class-conditional Mahalanobis distance with a shared Ledoit-Wolf covariance, fitted per seed;
    the score is the minimum distance over classes, averaged over seeds."""

    def __init__(self, classes=(0, 1)):
        self.classes = classes

    def fit(self, H, y) -> "Mahalanobis":
        y = np.asarray(y)
        self.means, self.precisions, self.shrinkage = [], [], []
        for Hs in H:
            mu = {c: Hs[y == c].mean(0) for c in self.classes}
            centred = np.concatenate([Hs[y == c] - mu[c] for c in self.classes])
            lw = LedoitWolf(assume_centered=True).fit(centred)
            self.means.append(mu)
            self.precisions.append(lw.precision_)
            self.shrinkage.append(float(lw.shrinkage_))
        return self

    def per_class(self, H) -> np.ndarray:
        """(S, N, C) squared distances."""
        out = []
        for Hs, mu, P in zip(H, self.means, self.precisions):
            out.append(np.stack([np.einsum("nd,de,ne->n", Hs - mu[c], P, Hs - mu[c]) for c in self.classes], -1))
        return np.stack(out)

    def score(self, H) -> np.ndarray:
        return self.per_class(H).min(-1).mean(0)


def all_scores(out: dict, maha: Optional[Mahalanobis]) -> dict:
    s = {"MSP": msp_score(out["logits"]), "Energy": energy_score(out["logits"]),
         "Ensemble": ensemble_score(out["logits"])}
    if maha is not None and out.get("H") is not None:
        s["Mahalanobis"] = maha.score(out["H"])
    return s


# ----------------------------------------------------------------------------- produce head (E3)
class ProduceHead:
    """Multinomial logistic regression on H_T per seed (gradients stopped by construction);
    u_prod = 1 - max_j q_j with q averaged over seeds."""

    def fit(self, H, produce) -> "ProduceHead":
        self.models = [LogisticRegression(max_iter=2000, C=1.0).fit(Hs, produce) for Hs in H]
        return self

    def score(self, H) -> np.ndarray:
        q = np.mean([m.predict_proba(Hs) for m, Hs in zip(self.models, H)], axis=0)
        return 1.0 - q.max(-1)


# ----------------------------------------------------------------------------- thresholds and metrics
def acceptance_threshold(val_scores, accept: float = 0.95) -> float:
    """The ceil(accept * n)-th smallest validation score: inputs scoring above it are flagged."""
    v = np.sort(np.asarray(val_scores, dtype=float))
    k = min(len(v), max(1, math.ceil(accept * len(v))))
    return float(v[k - 1])


def detection_metrics(id_scores, ood_scores) -> dict:
    y = np.r_[np.zeros(len(id_scores)), np.ones(len(ood_scores))]
    s = np.r_[id_scores, ood_scores]
    fpr, tpr, _ = roc_curve(y, s)
    fpr95 = float(fpr[np.searchsorted(tpr, 0.95, side="left")])
    return {"AUROC": float(roc_auc_score(y, s)), "FPR@95TPR": fpr95, "AUPR": float(average_precision_score(y, s))}


def fast_auroc(id_scores, ood_scores) -> float:
    """AUROC of OOD (positive) vs in-distribution, by counting pairs (ties count half)."""
    xs = np.sort(np.asarray(id_scores, dtype=float))
    z = np.asarray(ood_scores, dtype=float)
    lo, hi = np.searchsorted(xs, z, "left"), np.searchsorted(xs, z, "right")
    return float((lo.sum() + 0.5 * (hi - lo).sum()) / (len(xs) * len(z)))


class _Resampler:
    """Cluster bootstrap: clusters drawn with replacement, all their members kept."""

    def __init__(self, clusters):
        clusters = np.asarray(clusters)
        _, inv = np.unique(clusters, return_inverse=True)
        self.members = [np.flatnonzero(inv == k) for k in range(inv.max() + 1)]

    def draw(self, rng):
        pick = rng.integers(0, len(self.members), len(self.members))
        return np.concatenate([self.members[k] for k in pick])


def bootstrap_auroc(id_scores, ood_scores, id_clusters=None, ood_clusters=None, n_boot=10_000, seed=0) -> dict:
    """AUROC with a percentile CI; in- and out-of-distribution items resampled separately
    (by cluster where given)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(id_scores, float), np.asarray(ood_scores, float)
    ra = _Resampler(np.arange(len(a)) if id_clusters is None else id_clusters)
    rb = _Resampler(np.arange(len(b)) if ood_clusters is None else ood_clusters)
    vals = np.array([fast_auroc(a[ra.draw(rng)], b[rb.draw(rng)]) for _ in range(n_boot)])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"AUROC": fast_auroc(a, b), "ci_low": float(lo), "ci_high": float(hi)}


def paired_bootstrap_auroc(id_a, ood_a, id_b, ood_b, id_clusters=None, ood_clusters=None, n_boot=10_000, seed=0) -> dict:
    """AUROC(score A) - AUROC(score B) on the same resampled items; two-sided bootstrap p-value."""
    rng = np.random.default_rng(seed)
    id_a, ood_a, id_b, ood_b = (np.asarray(v, float) for v in (id_a, ood_a, id_b, ood_b))
    ra = _Resampler(np.arange(len(id_a)) if id_clusters is None else id_clusters)
    rb = _Resampler(np.arange(len(ood_a)) if ood_clusters is None else ood_clusters)
    obs = fast_auroc(id_a, ood_a) - fast_auroc(id_b, ood_b)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        x, z = ra.draw(rng), rb.draw(rng)
        diffs[k] = fast_auroc(id_a[x], ood_a[z]) - fast_auroc(id_b[x], ood_b[z])
    p = 1.0 if obs == 0 else min(1.0, 2 * float(np.mean(diffs <= 0) if obs > 0 else np.mean(diffs >= 0)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"delta_AUROC": float(obs), "ci_low": float(lo), "ci_high": float(hi), "p_value": p}


# ----------------------------------------------------------------------------- abstention
def risk_coverage(scores, labels, preds) -> dict:
    """Accept the lowest-scoring inputs first. Returns coverage, error rate and F1 on accepted inputs,
    and AURC (mean error rate over all coverages)."""
    order = np.argsort(np.asarray(scores), kind="stable")
    y, p = np.asarray(labels)[order], np.asarray(preds)[order]
    n = len(y)
    cov, risk, f1 = [], [], []
    for k in range(1, n + 1):
        cov.append(k / n)
        risk.append(float((y[:k] != p[:k]).mean()))
        f1.append(float(f1_score(y[:k], p[:k], zero_division=0)))
    return {"coverage": cov, "risk": risk, "f1": f1, "AURC": float(np.mean(risk))}


def f1_at_coverage(scores, labels, preds, coverage: float) -> float:
    order = np.argsort(np.asarray(scores), kind="stable")
    k = max(1, math.ceil(coverage * len(order)))
    keep = order[:k]
    return float(f1_score(np.asarray(labels)[keep], np.asarray(preds)[keep], zero_division=0))
