"""Faulty-sensor simulation, per-modality fault detection and automatic masking (C3).

Gas features per day (normalised): [mean, std, left, right, |left - right|, session/2]. Faults act on days
where gas was recorded; drift, spike and noise move mean, left and right, and |left - right| is recomputed;
the std feature and the session index are never changed. Image faults act on the de-normalised image and
the result is normalised again, so the model sees them exactly as it would see a faulty camera.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf

from ..config import IMAGENET_MEAN, IMAGENET_STD

MEAN, STD, LEFT, RIGHT, ABSDIFF, SESSION = range(6)
GAS_FAULTS = ("drift", "spike", "stuck", "noise", "disagreement")
KAPPAS = (0.5, 1, 2, 4, 8)
SPIKE_Q = 0.3

# Severity parameters of the image faults (low, medium, high), fixed before any detector is scored.
IMAGE_FAULTS = {
    "rgb": {"colour_cast": (0.1, 0.25, 0.5),      # channel gains (1 + s, 1, 1 - s)
            "blur": (1.0, 3.0, 6.0),             # Gaussian sigma in pixels (224 x 224)
            "occlusion": (0.10, 0.25, 0.50),     # share of the frame covered by a black square, random position
            "background": (0.10, 0.20, 0.30)},   # outer ring (share of the side) replaced by one random colour
    "ir": {"offset": (0.10, 0.25, 0.50),         # added to every pixel value in [0, 1]
           "palette": (0.33, 0.66, 1.0),         # blend weight towards the inverted palette
           "blur": (1.0, 3.0, 6.0),
           "occlusion": (0.10, 0.25, 0.50)},
}
RANDOM_IMAGE_FAULTS = {"occlusion", "background"}


# ----------------------------------------------------------------------------- gas faults
def recompute_absdiff(g):
    g[..., ABSDIFF] = np.abs(g[..., LEFT] - g[..., RIGHT])
    return g


def gas_fault(gas_seq, gas_mask, pad_mask, kind: str, kappa: float, sigma, rng) -> tuple[np.ndarray, np.ndarray]:
    """Faulty copy of gas_seq (N, T, 6) and the (N, T) mask of days the fault touched."""
    g = np.array(gas_seq, dtype=np.float32, copy=True)
    on = (np.asarray(gas_mask) > 0) & ~np.asarray(pad_mask, bool)
    sigma = np.asarray(sigma, dtype=np.float32)
    moved = (MEAN, LEFT, RIGHT)
    touched = np.zeros_like(on)
    for n in range(g.shape[0]):
        days = np.flatnonzero(on[n])
        if len(days) == 0:
            continue
        T = (~np.asarray(pad_mask[n], bool)).sum()
        if kind == "drift":
            for t in days:
                for j in moved:
                    g[n, t, j] += kappa * sigma[j] * (t + 1) / T
            touched[n, days] = True
        elif kind == "spike":
            hit = days[rng.uniform(size=len(days)) < SPIKE_Q]
            for t in hit:
                for j in moved:
                    g[n, t, j] += kappa * sigma[j]
            touched[n, hit] = True
        elif kind == "stuck":
            t0 = days[0]
            g[n, days, :SESSION] = g[n, t0, :SESSION]
            touched[n, days[1:]] = True
        elif kind == "noise":
            for t in days:
                for j in moved:
                    g[n, t, j] += rng.normal(0.0, kappa * sigma[j])
            touched[n, days] = True
        elif kind == "disagreement":
            g[n, days, RIGHT] += kappa * sigma[RIGHT]
            touched[n, days] = True
        else:
            raise ValueError(kind)
    return recompute_absdiff(g), touched


def gas_delta(day_idx, gas_mask, pad_mask) -> np.ndarray:
    """Days since the previous gas reading, as the data pipeline computes it (0 before the first one)."""
    day_idx, gas_mask, pad = map(np.asarray, (day_idx, gas_mask, pad_mask))
    out = np.zeros(day_idx.shape, dtype=np.float32)
    for n in range(day_idx.shape[0]):
        last = None
        for t in range(day_idx.shape[1]):
            if pad[n, t]:
                continue
            out[n, t] = 0.0 if last is None else float(day_idx[n, t] - last)
            if gas_mask[n, t] > 0:
                last = day_idx[n, t]
    return out


# ----------------------------------------------------------------------------- image faults
_M = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_S = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def _gauss_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2)
    k = (k / k.sum()).to(x)
    x = x.unsqueeze(0)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)
    return x[0]


def image_fault(img: torch.Tensor, modality: str, kind: str, level: int, rng) -> torch.Tensor:
    """Fault applied to one normalised (3, H, W) image; level 0, 1 or 2."""
    s = IMAGE_FAULTS[modality][kind][level]
    x = (img * _S + _M).clamp(0, 1)
    H, W = x.shape[-2:]
    if kind == "colour_cast":
        x = x * torch.tensor([1 + s, 1.0, 1 - s]).view(3, 1, 1)
    elif kind == "offset":
        x = x + s
    elif kind == "palette":
        x = (1 - s) * x + s * (1 - x)
    elif kind == "blur":
        x = _gauss_blur(x, s)
    elif kind == "occlusion":
        side = int(round(math.sqrt(s) * H))
        y0, x0 = int(rng.integers(0, H - side + 1)), int(rng.integers(0, W - side + 1))
        x = x.clone()
        x[:, y0:y0 + side, x0:x0 + side] = 0.0
    elif kind == "background":
        b = int(round(s * H))
        colour = torch.tensor(rng.uniform(0, 1, 3), dtype=torch.float32).view(3, 1, 1)
        x = x.clone()
        ring = torch.ones(H, W, dtype=torch.bool)
        ring[b:H - b, b:W - b] = False
        x[:, ring] = colour.expand(3, H, W)[:, ring]
    else:
        raise ValueError(kind)
    return (x.clamp(0, 1) - _M) / _S


# ----------------------------------------------------------------------------- detection
class ModalityDetector:
    """Class-conditional Mahalanobis distance on one modality's embedding (shared Ledoit-Wolf covariance),
    one fit per seed; score = min over classes, averaged over seeds."""

    def fit(self, E, y):
        """E: list over seeds of (n_days, d); y: (n_days,) labels."""
        y = np.asarray(y)
        self.mu, self.P = [], []
        for Es in E:
            mu = {c: Es[y == c].mean(0) for c in (0, 1)}
            lw = LedoitWolf(assume_centered=True).fit(np.concatenate([Es[y == c] - mu[c] for c in (0, 1)]))
            self.mu.append(mu)
            self.P.append(lw.precision_)
        return self

    def score(self, E) -> np.ndarray:
        out = []
        for Es, mu, P in zip(E, self.mu, self.P):
            out.append(np.min([np.einsum("nd,de,ne->n", Es - mu[c], P, Es - mu[c]) for c in (0, 1)], axis=0))
        return np.mean(out, axis=0)


class RankCombiner:
    """Mean of each score's rank on a reference (validation) set, as a share in [0, 1]."""

    def fit(self, *ref_scores):
        self.ref = [np.sort(np.asarray(r, float)) for r in ref_scores]
        return self

    def score(self, *scores) -> np.ndarray:
        return np.mean([np.searchsorted(r, np.asarray(s, float), side="right") / len(r)
                        for r, s in zip(self.ref, scores)], axis=0)


def recon_residual(gas_recon, gas_seq) -> np.ndarray:
    """L2 distance between the gas predicted from the cameras and the recorded gas (measured features only)."""
    d = np.asarray(gas_recon)[..., :SESSION] - np.asarray(gas_seq)[..., :SESSION]
    return np.sqrt((d ** 2).sum(-1))


def recovery(f1_none, f1_auto, f1_oracle) -> float:
    """Share of the F1 lost to the fault (oracle - none) that auto-masking wins back; undefined when oracle masking does not beat no masking."""
    gap = f1_oracle - f1_none
    return float("nan") if gap < 1e-12 else float((f1_auto - f1_none) / gap)


# ----------------------------------------------------------------------------- one experiment condition
def _t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class FaultExperiment:
    """Runs the frozen models on test trajectories with one modality made faulty, and returns the per-day
    fault scores and the spoilage probability with no masking, automatic masking and oracle masking.

    ``base`` holds the clean test arrays from notebook 01: emb_rgb, emb_ir (S, N, T, d), gas_seq (N, T, 6),
    rgb_avail, ir_avail, gas_mask, pad_mask (N, T) and day_idx (N, T)."""

    def __init__(self, models, base: dict, detectors: dict, combiner: RankCombiner, taus: dict, device: str):
        self.models, self.base, self.det, self.comb, self.tau, self.device = models, base, detectors, combiner, taus, device
        self.valid = ~np.asarray(base["pad_mask"], bool)
        self.avail = {"rgb": np.asarray(base["rgb_avail"], bool) & self.valid,
                      "ir": np.asarray(base["ir_avail"], bool) & self.valid,
                      "gas": (np.asarray(base["gas_mask"]) > 0) & self.valid}

    def _day_scores(self, E, modality):
        """(S, N, T, d) -> (N, T) detector score (NaN where the modality is absent)."""
        out = np.full(self.valid.shape, np.nan)
        m = self.avail[modality]
        out[m] = self.det[modality].score([Es[m] for Es in E])
        return out

    @torch.no_grad()
    def run(self, emb_rgb=None, emb_ir=None, gas_seq=None, faulty: str = None, touched=None) -> dict:
        b, dev = self.base, self.device
        emb_rgb = b["emb_rgb"] if emb_rgb is None else emb_rgb
        emb_ir = b["emb_ir"] if emb_ir is None else emb_ir
        gas_seq = b["gas_seq"] if gas_seq is None else gas_seq
        pad = _t(b["pad_mask"], dev, torch.bool)
        av = {k: v.copy() for k, v in self.avail.items()}
        delta0 = gas_delta(b["day_idx"], av["gas"], b["pad_mask"])

        emb_gas, recon = [], []
        for s, m in enumerate(self.models):
            eg = m.encode_gas(_t(gas_seq, dev), _t(av["gas"], dev), _t(delta0, dev), pad)
            emb_gas.append(eg.cpu().numpy())
            out = m.decode(_t(emb_rgb[s], dev), _t(emb_ir[s], dev), eg, _t(av["rgb"], dev, torch.bool),
                           _t(av["ir"], dev, torch.bool), _t(av["gas"], dev), pad)
            recon.append(out["gas_recon_days"].cpu().numpy())
        emb_gas, recon = np.stack(emb_gas), np.stack(recon)

        scores = {"rgb": self._day_scores(emb_rgb, "rgb"), "ir": self._day_scores(emb_ir, "ir")}
        g_maha = self._day_scores(emb_gas, "gas")
        g_res = np.full(self.valid.shape, np.nan)
        g_res[av["gas"]] = recon_residual(recon.mean(0), gas_seq)[av["gas"]]
        scores["gas"] = np.full(self.valid.shape, np.nan)
        scores["gas"][av["gas"]] = self.comb.score(g_maha[av["gas"]], g_res[av["gas"]])

        flags = {"none": av}
        flags["auto"] = {k: av[k] & ~(np.nan_to_num(scores[k], nan=-np.inf) > self.tau[k]) for k in av}
        oracle = {k: v.copy() for k, v in av.items()}
        if faulty is not None:
            oracle[faulty] = av[faulty] & ~np.asarray(touched, bool)
        flags["oracle"] = oracle

        probs = {}
        for regime, f in flags.items():
            delta = gas_delta(b["day_idx"], f["gas"], b["pad_mask"])
            ps = []
            for s, m in enumerate(self.models):
                eg = m.encode_gas(_t(gas_seq, dev), _t(f["gas"], dev), _t(delta, dev), pad)
                out = m.decode(_t(emb_rgb[s], dev), _t(emb_ir[s], dev), eg, _t(f["rgb"], dev, torch.bool),
                               _t(f["ir"], dev, torch.bool), _t(f["gas"], dev), pad)
                ps.append(torch.softmax(out["cls_logits"], -1)[:, 1].cpu().numpy())
            probs[regime] = np.mean(ps, axis=0)
        all_off = ~(flags["auto"]["rgb"] | flags["auto"]["ir"] | flags["auto"]["gas"]) & self.valid
        return {"scores": scores, "flags": flags, "probs": probs, "abstain_days": all_off}


@torch.no_grad()
def faulty_image_embeddings(models, dataset, modality: str, kind: str, level: int, rng, T: int, device: str,
                            days_on=None) -> np.ndarray:
    """(S, N, T, d) embeddings of one camera after the fault, for every trajectory of ``dataset``
    (padded to T); ``days_on`` (N, T) limits the fault to those days."""
    key = "rgb_seq" if modality == "rgb" else "ir_seq"
    seqs = []
    for n in range(len(dataset)):
        seq = dataset[n][key].clone()
        for t in range(seq.shape[0]):
            if days_on is None or days_on[n, t]:
                seq[t] = image_fault(seq[t], modality, kind, level, rng)
        seqs.append(seq)
    out = []
    for m in models:
        per = []
        for seq in seqs:
            e = m.encode_image(seq.unsqueeze(0).to(device), modality)[0].cpu().numpy()
            per.append(np.pad(e, ((0, T - e.shape[0]), (0, 0))))
        out.append(np.stack(per))
    return np.stack(out)
