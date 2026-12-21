"""Frozen-model features for the Phase 2 reliability layer.

``extract_split`` runs one trained intermediate-fusion model over a loader and returns, per trajectory and
day, the per-modality embeddings (before availability masking), the fused tokens, the temporal states and the
gas predicted from the two cameras, plus the final-day representation and the outputs. ``extract_ensemble``
does this for every seed and split and stacks the result into padded arrays:

    <split>/emb_rgb, emb_ir, emb_gas, z, H, gas_recon_days   (S, N, T, d)
    <split>/H_T, cls_logits                                   (S, N, d) / (S, N, 2)
    <split>/reg_output                                        (S, N)
    <split>/rgb_avail, ir_avail, gas_mask, pad_mask, gas_seq  (N, T) / (N, T, 6)
    <split>/label, days_until, fruit_idx                      (N,)

with S seeds, N trajectories and T the longest trajectory in the split (``pad_mask`` is True on padding).
Trajectory and day metadata go to a JSON next to the arrays (see ``trajectory_meta``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..model import load_checkpoint

PER_DAY = ("emb_rgb", "emb_ir", "emb_gas", "z", "H", "gas_recon_days")
PER_TRAJ = ("H_T", "cls_logits")
INPUTS = ("rgb_avail", "ir_avail", "gas_mask", "pad_mask", "gas_seq")


@torch.no_grad()
def extract_split(model, loader) -> dict:
    """Features of one model over one loader, padded to the split's longest trajectory."""
    model.eval()
    chunks = []
    for batch in loader:
        out = model(batch, return_features=True)
        rec = {k: out[k].float().cpu().numpy() for k in PER_DAY + PER_TRAJ}
        rec["reg_output"] = out["reg_output"].squeeze(1).float().cpu().numpy()
        for k in INPUTS:
            rec[k] = batch[k].float().cpu().numpy() if k != "pad_mask" else batch[k].cpu().numpy()
        rec["label"] = batch["label"].cpu().numpy()
        rec["days_until"] = batch["days_until"].cpu().numpy()
        rec["fruit_idx"] = batch["fruit_idx"].cpu().numpy()
        chunks.append(rec)

    T = max(c["pad_mask"].shape[1] for c in chunks)

    def pad(a, value=0.0):
        if a.ndim < 2 or a.shape[1] == T:
            return a
        width = [(0, 0), (0, T - a.shape[1])] + [(0, 0)] * (a.ndim - 2)
        return np.pad(a, width, constant_values=value)

    merged = {}
    for k in chunks[0]:
        per_day = k in PER_DAY or k in INPUTS
        parts = [pad(c[k], True if k == "pad_mask" else 0.0) if per_day else c[k] for c in chunks]
        merged[k] = np.concatenate(parts, axis=0)
    merged["pad_mask"] = merged["pad_mask"].astype(bool)
    return merged


def trajectory_meta(dataset) -> list[dict]:
    """Fruit, label and day list (day index, days until spoilage, which sensors were present) per trajectory."""
    meta = []
    for t in dataset.trajectories:
        meta.append({
            "fruit": t["fruit"], "label": int(t["label"]),
            "days": [{"day_idx": int(d["day_idx"]), "days_until": float(d["days_until"]),
                      "rgb": d["rgb"] is not None, "ir": d["ir"] is not None, "gas": bool(d["gas_avail"])}
                     for d in t["days"]],
        })
    return meta


def extract_ensemble(checkpoints: dict, loaders: dict, splits=("train", "val", "test"), device: str = "cpu",
                     variant: str = "full", log=print, **model_kwargs) -> dict:
    """{'<split>/<key>': array} over all seeds; model outputs get a leading seed axis, inputs do not.

    For 'train' the un-augmented, in-order ``train_plain`` loader is used when present (``train`` itself is
    augmented and randomly sampled)."""
    loaders = {s: loaders.get(f"{s}_plain", loaders[s]) for s in splits}
    per_seed = {s: [] for s in splits}
    seeds = sorted(checkpoints)
    for seed in seeds:
        log(f"  seed {seed}: {checkpoints[seed]}")
        model = load_checkpoint(checkpoints[seed], variant, device, **model_kwargs)
        for s in splits:
            per_seed[s].append(extract_split(model, loaders[s]))
        del model
        if device == "mps":
            torch.mps.empty_cache()

    arrays = {"seeds": np.array(seeds)}
    for s in splits:
        runs = per_seed[s]
        for k in PER_DAY + PER_TRAJ + ("reg_output",):
            arrays[f"{s}/{k}"] = np.stack([r[k] for r in runs]).astype(np.float32)
        for k in INPUTS + ("label", "days_until", "fruit_idx"):
            ref = runs[0][k]
            assert all(np.array_equal(r[k], ref) for r in runs[1:]), f"{s}/{k} differs between seeds"
            arrays[f"{s}/{k}"] = ref
    return arrays


def save(arrays: dict, meta: dict, out_dir: Path, name: str = "embeddings") -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz, js = out_dir / f"{name}.npz", out_dir / f"{name}_meta.json"
    np.savez_compressed(npz, **arrays)
    js.write_text(json.dumps(meta, indent=1))
    return npz, js


def load(out_dir: Path, name: str = "embeddings") -> tuple[dict, dict]:
    out_dir = Path(out_dir)
    with np.load(out_dir / f"{name}.npz") as f:
        arrays = {k: f[k] for k in f.files}
    return arrays, json.loads((out_dir / f"{name}_meta.json").read_text())
