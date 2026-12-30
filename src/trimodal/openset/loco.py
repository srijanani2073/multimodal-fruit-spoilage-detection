"""Leave-one-class-out (LOCO) open-set evaluation on frozen image features.

A TR-6 class is one (produce, label) pair; each produce is a single specimen whose early days are
``not_spoiled`` and later days ``spoiled``. One LOCO round hides one class: the detectors are fitted on the
other (known) classes and must flag the hidden class as unfamiliar.

Known-class images get honest scores by day-grouped cross-fitting: the known days are split into ``k`` folds
(by day, stratified by class) and each fold is scored by detectors fitted on the other folds. Hidden-class
images are scored by every fold's detectors and the scores averaged. Every score is "higher = more unfamiliar".

Two views of each round:
    all   in-distribution = every known-class image
    same  in-distribution = the known classes of the hidden class's own produce (its fresh state)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .features import l2, zero_shot


def day_folds(table: pd.DataFrame, rows: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold id (0..k-1) for each of ``rows``; all images of a day share a fold, days spread per class."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(rows), dtype=int)
    t = table.iloc[rows]
    for _, g in t.groupby("cls"):
        days = rng.permutation(g["date"].unique())
        start = rng.integers(k)
        lookup = {d: (start + i) % k for i, d in enumerate(days)}
        pos = np.flatnonzero(t["cls"].to_numpy() == g["cls"].iloc[0])
        fold[pos] = g["date"].map(lookup).to_numpy()
    return fold


class KNN:
    """Mean cosine distance to the ``k`` nearest known images."""
    name = "knn"

    def __init__(self, k: int = 10):
        self.k = k

    def fit(self, X, y):
        self.X = l2(X).astype(np.float32)
        return self

    def score(self, X):
        sims = l2(X).astype(np.float32) @ self.X.T
        k = min(self.k, sims.shape[1])
        top = -np.partition(-sims, k - 1, axis=1)[:, :k]
        return 1.0 - top.mean(1)


class Mahalanobis:
    """Smallest class-conditional Mahalanobis distance, shared Ledoit-Wolf covariance."""
    name = "mahalanobis"

    def fit(self, X, y):
        X = l2(X)
        self.classes = np.unique(y)
        self.mu = np.stack([X[y == c].mean(0) for c in self.classes])
        resid = X - self.mu[np.searchsorted(self.classes, y)]
        vals, vecs = np.linalg.eigh(LedoitWolf().fit(resid).covariance_)
        self.W = vecs / np.sqrt(np.clip(vals, vals.max() * 1e-9, None))
        self.muW = self.mu @ self.W
        return self

    def score(self, X):
        XW = l2(X) @ self.W
        d = (XW ** 2).sum(1)[:, None] - 2 * XW @ self.muW.T + (self.muW ** 2).sum(1)[None]
        return d.min(1)


class LinearProbe:
    """Logistic regression over the known classes; scores ``msp`` (1 - max prob) and ``energy`` (-logsumexp)."""

    def fit(self, X, y):
        self.sc = StandardScaler().fit(l2(X))
        self.clf = LogisticRegression(C=1.0, max_iter=2000).fit(self.sc.transform(l2(X)), y)
        return self

    def logits(self, X):
        return self.clf.decision_function(self.sc.transform(l2(X)))

    def scores(self, X) -> dict:
        z = self.logits(X)
        if z.ndim == 1:
            z = np.stack([-z / 2, z / 2], 1)
        lse = logsumexp(z, axis=1)
        return {"msp": 1.0 - np.exp(z.max(1) - lse), "energy": -lse}


class GMMDensity:
    """Negative log-likelihood under one Gaussian mixture of all known images (PCA space)."""
    name = "gmm"

    def __init__(self, dim: int = 64, components: int | None = None, seed: int = 0):
        self.dim, self.components, self.seed = dim, components, seed

    def fit(self, X, y):
        X = l2(X)
        self.pca = PCA(min(self.dim, X.shape[1], len(X) - 1), random_state=self.seed).fit(X)
        n = self.components or len(np.unique(y))
        self.gmm = GaussianMixture(n, covariance_type="full", reg_covar=1e-3, random_state=self.seed,
                                   max_iter=300).fit(self.pca.transform(X))
        return self

    def score(self, X):
        return -self.gmm.score_samples(self.pca.transform(l2(X)))


class ClassGaussian:
    """Smallest negative log-density over per-class Gaussians (own Ledoit-Wolf covariance, PCA space)."""
    name = "class_gauss"

    def __init__(self, dim: int = 64, seed: int = 0):
        self.dim, self.seed = dim, seed

    def fit(self, X, y):
        X = l2(X)
        self.pca = PCA(min(self.dim, X.shape[1], len(X) - 1), random_state=self.seed).fit(X)
        Z = self.pca.transform(X)
        self.params = []
        for c in np.unique(y):
            lw = LedoitWolf().fit(Z[y == c])
            _, logdet = np.linalg.slogdet(lw.covariance_)
            self.params.append((lw.location_, lw.precision_, logdet))
        return self

    def score(self, X):
        Z = self.pca.transform(l2(X))
        nll = [0.5 * (np.einsum("ij,jk,ik->i", Z - m, P, Z - m) + ld) for m, P, ld in self.params]
        return np.min(np.stack(nll, 1), 1)


FITTED = ("knn", "mahalanobis", "msp", "energy", "gmm", "class_gauss")


def fit_and_score(Xfit, yfit, Xs: list, seed: int = 0) -> dict:
    """{method: [scores for each array in Xs]} for every fitted detector."""
    out = {}
    for det in (KNN(), Mahalanobis(), GMMDensity(seed=seed), ClassGaussian(seed=seed)):
        det.fit(Xfit, yfit)
        out[det.name] = [det.score(X) for X in Xs]
    lp = LinearProbe().fit(Xfit, yfit)
    per = [lp.scores(X) for X in Xs]
    for m in ("msp", "energy"):
        out[m] = [p[m] for p in per]
    return out


def run_round(X: np.ndarray, table: pd.DataFrame, hidden: str, k: int = 5, seed: int = 0,
              text: dict | None = None) -> pd.DataFrame:
    """Per-image scores of one LOCO round: columns row, role ('id'/'ood'), fold, one column per method."""
    return run_masked(X, table, (table["cls"] == hidden).to_numpy(), k=k, seed=seed, text=text)


def baseline_scorer(Xfit, tfit, Xs, ts, seed=0) -> dict:
    return fit_and_score(Xfit, tfit["cls"].to_numpy(), Xs, seed=seed)


def run_masked(X: np.ndarray, table: pd.DataFrame, hidden: np.ndarray, drop: np.ndarray | None = None,
               k: int = 5, seed: int = 0, text: dict | None = None, scorer=baseline_scorer) -> pd.DataFrame:
    """Like ``run_round`` with any set of hidden images; ``drop`` images take no part at all.

    ``scorer(Xfit, table_fit, [X_a, X_b], [table_a, table_b], seed) -> {method: [scores_a, scores_b]}`` fits on
    the fit images and scores the two sets; the default runs every baseline detector."""
    drop = np.zeros(len(table), bool) if drop is None else np.asarray(drop, bool)
    hidden = np.asarray(hidden, bool) & ~drop
    known = np.flatnonzero(~hidden & ~drop)
    ood = np.flatnonzero(hidden)
    fold = day_folds(table, known, k, seed)
    id_scores, ood_scores = {}, {}
    for f in range(k):
        fit, test = known[fold != f], known[fold == f]
        if len(test) == 0:
            continue
        s = scorer(X[fit], table.iloc[fit], [X[test], X[ood]], [table.iloc[test], table.iloc[ood]], seed)
        for m, (a, b) in s.items():
            id_scores.setdefault(m, np.full(len(known), np.nan))[fold == f] = a
            ood_scores[m] = ood_scores.get(m, 0) + b
    n_used = len(np.unique(fold))
    df = pd.DataFrame({"row": np.concatenate([known, ood]),
                       "role": ["id"] * len(known) + ["ood"] * len(ood),
                       "fold": np.concatenate([fold, np.full(len(ood), -1)])})
    for m in id_scores:
        df[m] = np.concatenate([id_scores[m], ood_scores[m] / n_used])
    if text is not None:
        df["zero_shot"] = zero_shot(X[df["row"].to_numpy()], text, table["fruit"].to_numpy()[df["row"].to_numpy()])
    return df


def late_days(table: pd.DataFrame, cls: str, n: int) -> np.ndarray:
    """Mask of the last ``n`` days of one class."""
    days = sorted(table.loc[table["cls"] == cls, "day"].unique())[-n:]
    return ((table["cls"] == cls) & table["day"].isin(days)).to_numpy()


def drift_curve(X: np.ndarray, table: pd.DataFrame, fruit: str, ref_days: int = 1) -> pd.DataFrame:
    """Per day of one produce: cosine distance of the day's mean feature to the mean of its first days."""
    t = table[table["fruit"] == fruit]
    Z = l2(X[t.index.to_numpy()])
    first = sorted(t["day"].unique())[:ref_days]
    ref = l2(Z[t["day"].isin(first).to_numpy()].mean(0))
    rows = []
    for (d, lab), g in t.reset_index(drop=True).groupby(["day", "label"]):
        dist = 1 - Z[g.index.to_numpy()] @ ref
        rows.append({"fruit": fruit, "day": d, "label": lab, "dist": float(dist.mean()), "sd": float(dist.std())})
    return pd.DataFrame(rows)


def auroc(id_s, ood_s) -> float:
    """P(score_ood > score_id), ties count half (OOD is the positive class)."""
    s = np.concatenate([id_s, ood_s])
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = len(ood_s), len(id_s)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def aupr(id_s, ood_s) -> float:
    s = np.concatenate([id_s, ood_s])
    y = np.r_[np.zeros(len(id_s)), np.ones(len(ood_s))]
    o = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[o])
    return float((tp / np.arange(1, len(s) + 1))[y[o] == 1].mean())


def fpr95(id_s, ood_s) -> float:
    """Share of in-distribution images flagged when the threshold catches 95% of the hidden class."""
    thr = np.quantile(ood_s, 0.05)
    return float((id_s >= thr).mean())


def metrics(id_s, ood_s) -> dict:
    return {"auroc": auroc(id_s, ood_s), "aupr": aupr(id_s, ood_s), "fpr95": fpr95(id_s, ood_s)}


def cluster_bootstrap(id_s, ood_s, id_days, ood_days, n_boot: int = 2000, seed: int = 0) -> dict:
    """95% interval of AUROC / AUPR / FPR95, resampling whole days within each side."""
    rng = np.random.default_rng(seed)

    def groups(days):
        _, inv = np.unique(days, return_inverse=True)
        return [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    gi, go = groups(id_days), groups(ood_days)
    vals = []
    for _ in range(n_boot):
        a = np.concatenate([gi[j] for j in rng.integers(len(gi), size=len(gi))])
        b = np.concatenate([go[j] for j in rng.integers(len(go), size=len(go))])
        vals.append(metrics(id_s[a], ood_s[b]))
    v = pd.DataFrame(vals)
    return {f"{m}_{q}": float(v[m].quantile(p)) for m in v for q, p in (("lo", 0.025), ("hi", 0.975))}


def evaluate(scores: pd.DataFrame, table: pd.DataFrame, hidden: str, methods, view: str = "all",
             level: str = "image") -> pd.DataFrame:
    """Metrics per method for one round. ``level='day'`` averages each day's image scores first."""
    t = table.iloc[scores["row"].to_numpy()].reset_index(drop=True)
    s = scores.reset_index(drop=True)
    keep = np.ones(len(s), bool)
    if view == "same":
        produce = hidden.split("/")[0]  # 'Fruit/anything' names the produce
        keep = (s["role"] == "ood").to_numpy() | (t["fruit"] == produce).to_numpy()
    s, t = s[keep].reset_index(drop=True), t[keep].reset_index(drop=True)
    day = (t["cls"] + "|" + t["date"].astype(str)).to_numpy()
    if level == "day":
        s = s.assign(day=day).groupby(["day", "role"], as_index=False)[list(methods)].mean()
        day = s["day"].to_numpy()
    is_ood = (s["role"] == "ood").to_numpy()
    rows = []
    for m in methods:
        v = s[m].to_numpy()
        rows.append({"method": m, "n_id": int((~is_ood).sum()), "n_ood": int(is_ood.sum()),
                     **metrics(v[~is_ood], v[is_ood])})
    return pd.DataFrame(rows)


def paired_bootstrap(id_a, ood_a, id_b, ood_b, id_days, ood_days, n_boot: int = 2000, seed: int = 0) -> dict:
    """AUROC of score a minus score b on the same images; days resampled within each side.

    Returns the observed difference, its 95% interval and the one-sided share of resamples with a <= b."""
    rng = np.random.default_rng(seed)

    def groups(days):
        _, inv = np.unique(days, return_inverse=True)
        return [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    gi, go = groups(id_days), groups(ood_days)
    diffs = []
    for _ in range(n_boot):
        a = np.concatenate([gi[j] for j in rng.integers(len(gi), size=len(gi))])
        b = np.concatenate([go[j] for j in rng.integers(len(go), size=len(go))])
        diffs.append(auroc(id_a[a], ood_a[b]) - auroc(id_b[a], ood_b[b]))
    diffs = np.array(diffs)
    return {"delta": auroc(id_a, ood_a) - auroc(id_b, ood_b), "delta_lo": float(np.quantile(diffs, 0.025)),
            "delta_hi": float(np.quantile(diffs, 0.975)), "p_le_0": float((diffs <= 0).mean())}
