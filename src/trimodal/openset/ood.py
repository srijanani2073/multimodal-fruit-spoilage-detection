"""Classical out-of-distribution benchmark: TR-6 produce is in-distribution, other images are not.

OOD groups come from the public sets in ``external_data/`` (see ``external`` for FruitVision and guava)::

    organic/<Produce>/RGB/<group>/*.jpg        new produce, new camera
    fruits360/fruits-360/Test/<class>/*.jpg    studio shots on white; TR-6 produce and other produce

``phase1_scores`` runs the Phase 1 trimodal model on single RGB images (thermal and gas marked unavailable)
and returns seed-ensemble MSP and energy scores, plus MC-dropout predictive entropy (dropout layers kept on).
Every score is "higher = more out-of-distribution".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp

from ..config import IMAGE_SIZE
from ..data import load_image
from ..model import load_checkpoint
from .external import _cap, _images

TR6_NAMES = {"banana", "carrot", "guava", "mango", "tomato"}


def organic_table(root: Path, max_per_class: int | None = 400, seed: int = 0) -> pd.DataFrame:
    base, rows = Path(root) / "organic", []
    if not base.is_dir():
        return pd.DataFrame()
    for prod_dir in sorted(d for d in base.iterdir() if d.is_dir()):
        rgb = [d for d in prod_dir.iterdir() if d.is_dir() and d.name.strip().upper() == "RGB"]
        for p in (_images(rgb[0]) if rgb else []):
            rel = str(p.relative_to(root))
            rows.append({"dataset": "organic", "fruit": prod_dir.name.strip().title(),
                         "cls": f"organic/{prod_dir.name.strip().lower()}", "date": rel, "path": rel})
    return _cap(pd.DataFrame(rows), max_per_class, seed) if rows else pd.DataFrame()


def fruits360_table(root: Path, max_per_group: int | None = 400, seed: int = 0) -> pd.DataFrame:
    """Test images split into TR-6 produce ('fruits360_tr6') and everything else ('fruits360_other')."""
    base, rows = Path(root) / "fruits360" / "fruits-360" / "Test", []
    if not base.is_dir():
        return pd.DataFrame()
    for cls_dir in sorted(d for d in base.iterdir() if d.is_dir()):
        first = cls_dir.name.strip().split()[0].lower()
        group = "fruits360_tr6" if first in TR6_NAMES else "fruits360_other"
        for p in _images(cls_dir):
            rel = str(p.relative_to(root))
            rows.append({"dataset": "fruits360", "fruit": cls_dir.name.strip(), "cls": group, "date": rel, "path": rel})
    return _cap(pd.DataFrame(rows), max_per_group, seed) if rows else pd.DataFrame()


def day_sample(t: pd.DataFrame, per_day: int, seed: int = 0) -> pd.DataFrame:
    """At most ``per_day`` images of every (class, day), keeping the original row index."""
    shuffled = t.sample(frac=1.0, random_state=seed)
    keep = shuffled.groupby(["cls", "date"]).cumcount() < per_day
    return shuffled[keep.to_numpy()].sort_index()


def _batch(paths: list[str]) -> dict:
    B = len(paths)
    rgb = torch.stack([load_image(p) for p in paths]).unsqueeze(1)
    return {"rgb_seq": rgb, "ir_seq": torch.zeros(B, 1, 3, IMAGE_SIZE, IMAGE_SIZE),
            "rgb_avail": torch.ones(B, 1, dtype=torch.bool), "ir_avail": torch.zeros(B, 1, dtype=torch.bool),
            "gas_seq": torch.zeros(B, 1, 6), "gas_mask": torch.zeros(B, 1), "gas_delta": torch.zeros(B, 1),
            "pad_mask": torch.zeros(B, 1, dtype=torch.bool), "fruit_idx": torch.zeros(B, dtype=torch.long),
            "label": torch.zeros(B, dtype=torch.long), "days_until": torch.zeros(B)}


@torch.no_grad()
def _logits(model, paths, batch_size):
    out = []
    for i in range(0, len(paths), batch_size):
        out.append(model(_batch(paths[i:i + batch_size]))["cls_logits"].float().cpu())
    return torch.cat(out).numpy()


def _dropout_on(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()


def phase1_scores(checkpoints: dict, paths: list[str], device: str, variant: str = "full", batch_size: int = 32,
                  mc_seed: int | None = None, mc_passes: int = 10, progress=None) -> dict:
    """{'msp', 'energy', 'mc_entropy'} for every path (absolute image paths)."""
    seeds = sorted(checkpoints)
    per_seed = []
    for s in (progress(seeds) if progress else seeds):
        model = load_checkpoint(checkpoints[s], variant, device)
        per_seed.append(_logits(model, paths, batch_size))
        del model
        if device == "mps":
            torch.mps.empty_cache()
    L = np.stack(per_seed)
    probs = np.exp(L - logsumexp(L, axis=2, keepdims=True)).mean(0)
    out = {"msp": 1.0 - probs.max(1), "energy": (-logsumexp(L, axis=2)).mean(0)}
    mc_seed = seeds[0] if mc_seed is None else mc_seed
    model = load_checkpoint(checkpoints[mc_seed], variant, device)
    _dropout_on(model)
    torch.manual_seed(0)
    mc = np.stack([_logits(model, paths, batch_size) for _ in range(mc_passes)])
    p = np.exp(mc - logsumexp(mc, axis=2, keepdims=True)).mean(0)
    out["mc_entropy"] = -(p * np.log(np.clip(p, 1e-12, None))).sum(1)
    del model
    return out


def acceptance_rates(val_id, test_id, groups: dict, accept: float = 0.95) -> dict:
    """Threshold that accepts ``accept`` of the in-distribution validation images; the share of clean test
    images it rejects (false alarms) and the share of each OOD group it rejects (detections)."""
    thr = float(np.quantile(val_id, accept))
    return {"threshold": thr, "false_alarm": float((test_id > thr).mean()),
            **{f"detect_{g}": float((s > thr).mean()) for g, s in groups.items()}}
