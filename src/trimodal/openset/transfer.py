"""Spoilage-shift transfer: scores for the spoiled state of a produce whose spoilage was never seen.

For every produce ``q`` with both states among the fit images, the spoilage shift is the move of its class
mean from fresh to spoiled. An image of produce ``p`` is scored by how far it has moved from ``p``'s own fresh
mean along a shift transferred from the other produce (never from ``p`` itself). Every score is z-scored
against the fit images of ``p``'s fresh class, so scores of different methods can be averaged.

Methods (higher = more spoiled-looking):
    shift_img            projection on the mean image-space shift of the other produce (whitened space)
    shift_text           CLIP only: projection on the "spoiled p" - "fresh p" text direction (raw CLIP space)
    shift_img_text       CLIP only: mean of the two above
    shift_img_perp       shift_img after removing the ageing subspace (fresh-period drift of every produce)
    shift_img_text_perp  CLIP only: shift_img_text, both directions with ageing removed
    generator_lr         a ridge generator learns image -> shift on the other produce's fresh images, makes
                         synthetic spoiled samples of ``p`` and scores the Gaussian log-likelihood ratio
                         log N(x; synthetic spoiled p) - log N(x; fresh p) (Ledoit-Wolf covariances, PCA space)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from .features import l2

METHODS_IMG = ("shift_img", "shift_img_perp", "generator_lr")
METHODS_TEXT = ("shift_text", "shift_img_text", "shift_img_text_perp")


def whitener(Z: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """W with (Z W) of identity within-class covariance (Ledoit-Wolf, tiny eigenvalues floored)."""
    classes = np.unique(cls)
    mu = np.stack([Z[cls == c].mean(0) for c in classes])
    vals, vecs = np.linalg.eigh(LedoitWolf().fit(Z - mu[np.searchsorted(classes, cls)]).covariance_)
    return vecs / np.sqrt(np.clip(vals, vals.max() * 1e-9, None))


def unit(v: np.ndarray) -> np.ndarray:
    return v / max(np.linalg.norm(v), 1e-12)


def class_means(Z: np.ndarray, t: pd.DataFrame) -> dict:
    """{(fruit, label): mean}"""
    keys = list(zip(t["fruit"], t["label"]))
    return {k: Z[[i for i, kk in enumerate(keys) if kk == k]].mean(0) for k in set(keys)}


def shifts(means: dict) -> dict:
    """{fruit: spoiled mean - fresh mean} for every produce with both states."""
    fruits = {f for f, _ in means}
    return {f: means[f, "spoiled"] - means[f, "not_spoiled"] for f in fruits
            if (f, "spoiled") in means and (f, "not_spoiled") in means}


def fresh_slopes(Z: np.ndarray, t: pd.DataFrame) -> list:
    """Unit drift direction over days of each produce's fresh images (produce with >= 2 fresh days)."""
    out = []
    for f, g in t[t["label"] == "not_spoiled"].groupby("fruit"):
        if g["day"].nunique() < 2:
            continue
        idx = np.flatnonzero((t["fruit"] == f).to_numpy() & (t["label"] == "not_spoiled").to_numpy())
        d = t["day"].to_numpy()[idx].astype(float)
        d -= d.mean()
        out.append(unit((d[:, None] * (Z[idx] - Z[idx].mean(0))).sum(0) / (d ** 2).sum()))
    return out


def remove(v: np.ndarray, basis: list) -> np.ndarray:
    """``v`` with its component in span(basis) removed."""
    if not basis:
        return v
    Q, _ = np.linalg.qr(np.stack(basis, 1))
    return v - Q @ (Q.T @ v)


def text_direction(text: dict, fruit: str) -> np.ndarray:
    tf, tfr, tst = l2(text["feats"]), text["fruit"], text["state"]
    return (l2(tf[(tfr == fruit) & (tst == "spoiled")].mean(0)) -
            l2(tf[(tfr == fruit) & (tst == "fresh")].mean(0)))


class Generator:
    """Ridge map image (PCA space) -> shift, trained on the fresh images of produce with a known shift."""

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def fit(self, P: np.ndarray, t: pd.DataFrame, shift_p: dict, exclude: str):
        rows = [i for i, (f, lab) in enumerate(zip(t["fruit"], t["label"]))
                if lab == "not_spoiled" and f in shift_p and f != exclude]
        Y = np.stack([shift_p[t["fruit"].iloc[i]] for i in rows])
        self.reg = Ridge(alpha=self.alpha).fit(P[rows], Y)
        return self

    def synth(self, P: np.ndarray) -> np.ndarray:
        return P + self.reg.predict(P)


def _gauss(P: np.ndarray):
    lw = LedoitWolf().fit(P)
    _, logdet = np.linalg.slogdet(lw.covariance_)
    return lw.location_, lw.precision_, logdet


def _loglik(P, g):
    mu, prec, logdet = g
    d = P - mu
    return -0.5 * (np.einsum("ij,jk,ik->i", d, prec, d) + logdet)


def transfer_scorer(Xfit, tfit, Xs, ts, seed=0, text: dict | None = None, pca_dim: int = 64,
                    alpha: float = 10.0) -> dict:
    """Scorer for ``loco.run_masked``: every transfer method for the images in each of ``Xs``."""
    tfit = tfit.reset_index(drop=True)
    Zfit = l2(Xfit)
    W = whitener(Zfit, tfit["cls"].to_numpy())
    Wfit = Zfit @ W
    means_w, means_r = class_means(Wfit, tfit), class_means(Zfit, tfit)
    shift_w = shifts(means_w)
    slopes_w, slopes_r = fresh_slopes(Wfit, tfit), fresh_slopes(Zfit, tfit)
    pca = PCA(min(pca_dim, Wfit.shape[1], len(Wfit) - 1), random_state=seed).fit(Wfit)
    Pfit = pca.transform(Wfit)
    shift_p = shifts(class_means(Pfit, tfit))
    fruits_fit = tfit["fruit"].to_numpy()
    fresh_fit = (tfit["label"] == "not_spoiled").to_numpy()

    def directions(fruit):
        others = [unit(v) for f, v in shift_w.items() if f != fruit]
        d = {"img": unit(np.mean(others, 0)) if others else None}
        d["img_perp"] = unit(remove(d["img"], slopes_w)) if others else None
        if text is not None:
            d["text"] = unit(text_direction(text, fruit))
            d["text_perp"] = unit(remove(d["text"], slopes_r))
        return d

    cache = {}

    def per_fruit(fruit):
        if fruit not in cache:
            d = directions(fruit)
            if d["img"] is not None:
                gen = Generator(alpha).fit(Pfit, tfit, shift_p, exclude=fruit)
                Pf = Pfit[fresh_fit & (fruits_fit == fruit)]
                d["gauss"] = (_gauss(gen.synth(Pf)), _gauss(Pf))
            cache[fruit] = d
        return cache[fruit]

    def raw(fruit, Z):
        """Unnormalised scores of images Z (raw l2 features) of one produce."""
        Wz = Z @ W
        d = per_fruit(fruit)
        out = {}
        if d["img"] is not None:
            base_w = means_w[fruit, "not_spoiled"]
            out["shift_img"] = (Wz - base_w) @ d["img"]
            out["shift_img_perp"] = (Wz - base_w) @ d["img_perp"]
            g_syn, g_fresh = d["gauss"]
            Pz = pca.transform(Wz)
            out["generator_lr"] = _loglik(Pz, g_syn) - _loglik(Pz, g_fresh)
        if text is not None:
            base_r = means_r[fruit, "not_spoiled"]
            out["shift_text"] = (Z - base_r) @ d["text"]
            out["text_perp"] = (Z - base_r) @ d["text_perp"]
        return out

    res = {}
    for fruit in np.unique(np.concatenate([t["fruit"].to_numpy() for t in ts])):
        if (fruit, "not_spoiled") not in means_w:
            continue
        ref = raw(fruit, Zfit[fresh_fit & (fruits_fit == fruit)])
        stats = {m: (v.mean(), v.std() + 1e-12) for m, v in ref.items()}
        for j, (X, t) in enumerate(zip(Xs, ts)):
            rows = np.flatnonzero(t["fruit"].to_numpy() == fruit)
            if len(rows) == 0:
                continue
            sc = raw(fruit, l2(X[rows]))
            z = {m: (v - stats[m][0]) / stats[m][1] for m, v in sc.items()}
            if text is not None:
                z["shift_img_text"] = (z["shift_img"] + z["shift_text"]) / 2
                z["shift_img_text_perp"] = (z["shift_img_perp"] + z["text_perp"]) / 2
                z.pop("text_perp")
            for m, v in z.items():
                res.setdefault(m, [np.full(len(XX), np.nan) for XX in Xs])[j][rows] = v
    return res
