"""Within-produce scores that need no other produce: trajectory extrapolation, and score fusion.

``trajectory_scorer`` fits, for each produce, a linear trend of its fresh images over days (whitened PCA
space) and scores an image by the Mahalanobis distance of its residual from the trend's prediction for the
image's own day. Normal ageing follows the trend; spoilage, which speeds the drift up, leaves it.

``fuse`` z-scores several scores against the known images of the scored image's produce (in-distribution
rows only, which are cross-fitted) and averages them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

from .features import l2
from .transfer import whitener


def trajectory_scorer(Xfit, tfit, Xs, ts, seed=0, pca_dim: int = 32) -> dict:
    tfit = tfit.reset_index(drop=True)
    Zfit = l2(Xfit)
    W = whitener(Zfit, tfit["cls"].to_numpy())
    pca = PCA(min(pca_dim, Zfit.shape[1], len(Zfit) - 1), random_state=seed).fit(Zfit @ W)
    Pfit = pca.transform(Zfit @ W)
    models = {}
    for f, g in tfit[tfit["label"] == "not_spoiled"].groupby("fruit"):
        idx = g.index.to_numpy()
        d = g["day"].to_numpy().astype(float)
        D = np.c_[np.ones_like(d), d] if len(np.unique(d)) > 1 else np.ones((len(d), 1))
        B, *_ = np.linalg.lstsq(D, Pfit[idx], rcond=None)
        resid = Pfit[idx] - D @ B
        models[f] = (B, LedoitWolf().fit(resid).precision_)
    res = {"traj_resid": [np.full(len(X), np.nan) for X in Xs]}
    for j, (X, t) in enumerate(zip(Xs, ts)):
        P = pca.transform(l2(X) @ W)
        fruits, days = t["fruit"].to_numpy(), t["day"].to_numpy().astype(float)
        for f, (B, prec) in models.items():
            rows = np.flatnonzero(fruits == f)
            if len(rows) == 0:
                continue
            D = np.c_[np.ones(len(rows)), days[rows]][:, :B.shape[0]]
            r = P[rows] - D @ B
            res["traj_resid"][j][rows] = np.einsum("ij,jk,ik->i", r, prec, r)
    return res


def fuse(dfs: dict, table: pd.DataFrame, parts: list) -> np.ndarray:
    """Mean z-score of several score columns.

    ``dfs`` maps a source name to a scores frame (all with the same ``row`` order); ``parts`` is a list of
    (source, column). Each part is standardised with the mean and SD of the in-distribution rows of the same
    produce."""
    ref = next(iter(dfs.values()))
    fruits = table["fruit"].to_numpy()[ref["row"].to_numpy()]
    is_id = (ref["role"] == "id").to_numpy()
    out = np.zeros(len(ref))
    for src, col in parts:
        df = dfs[src]
        assert (df["row"].to_numpy() == ref["row"].to_numpy()).all()
        v = df[col].to_numpy().astype(float)
        z = np.full(len(v), np.nan)
        for f in np.unique(fruits):
            m = fruits == f
            r = v[m & is_id]
            if len(r) < 2:
                continue
            z[m] = (v[m] - r.mean()) / (r.std() + 1e-12)
        out += z
    return out / len(parts)


def shift_similarity(X: np.ndarray, table: pd.DataFrame) -> pd.DataFrame:
    """Cosine similarity between every produce pair's spoilage shift (spoiled mean - fresh mean, whitened)."""
    Z = l2(X)
    Wz = Z @ whitener(Z, table["cls"].to_numpy())
    sh = {}
    for f, g in table.groupby("fruit"):
        sp, fr = g.index[g["label"] == "spoiled"], g.index[g["label"] == "not_spoiled"]
        if len(sp) and len(fr):
            v = Wz[sp].mean(0) - Wz[fr].mean(0)
            sh[f] = v / np.linalg.norm(v)
    names = sorted(sh)
    M = np.array([[sh[a] @ sh[b] for b in names] for a in names])
    return pd.DataFrame(M, index=names, columns=names)
