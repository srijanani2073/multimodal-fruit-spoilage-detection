"""External datasets and control inputs for out-of-distribution evaluation.

The external sets have no gas sensor and some have one camera only; every sample is scored as a single-day
input with the missing sensors marked unavailable, exactly as the model sees a TR-6 day with missing sensors.
RGB and thermal images in the external sets are not taken of the same fruit at the same moment, so a two-camera
sample pairs an RGB and a thermal image at random within the same group (same produce, condition, day and
maturity where the set records them).

Folder layouts handled (``root`` = ``external_data/``)::

    guava/DIGITAL PHOTOS/DAY d/<maturity>/<15CM|30CM|45CM|MIXED DROP|HEALTHY|CHILLING...>/*.jpg
    guava/DIGITAL PHOTOS/DISEASED/*.jpg
    guava/TI IMAGES/DAY d/<maturity>/<condition>/*.jpg
    organic/<Apple|Mushroom|Cucumber>/<RGB|Thermal>/<Organic|Non-organic>- <produce>- <modality>/*.jpg
    fruitvision/Fruits Original/<fruit>/<Fresh|Rotten|Formalin-mixed>/*.jpg
    fruits360/fruits-360/Test/<class>/*.jpg
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from ..data import IMAGE_TRANSFORM, load_image

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
TR6_PRODUCE = {"banana", "carrot", "guava", "mango", "tomato"}  # Indian gooseberry has no external counterpart

REGISTRY = {
    "guava": {
        "title": "Guava (Psidium guajava) fruit digital and thermal images",
        "authors": "Pathmanaban, Gnanavel, Anandan (2023)", "doi": "10.17632/5kptnn7ycr.1",
        "article": "Data in Brief 50:109486", "licence": "CC BY 4.0",
        "modalities": ["rgb", "thermal"], "capture": "Samsung M31S 3000x3000; thermal 1440x1080; daily at 22:00, 7 days",
        "use": "same produce, new capture setup (near-OOD)",
    },
    "organic": {
        "title": "Thermal and visible database of organic and non-organic fruits and vegetables",
        "authors": "Mashayekhpour, Baleghi, Pazhoolideh (2024)", "doi": "10.17632/pwzk7dj5wf.1",
        "licence": "CC BY 4.0", "modalities": ["rgb", "thermal"],
        "capture": "iPhone 12 Pro 4032x3024; Dali-tech T4/T8 640x480",
        "use": "new produce, both cameras",
    },
    "fruitvision": {
        "title": "FruitVision: fresh, rotten and formalin-mixed fruit", "authors": "Bijoy et al. (2025)",
        "doi": "10.17632/xkbjx8959c.2", "licence": "CC BY-NC-ND 4.0 (no derivatives: not redistributed)",
        "modalities": ["rgb"], "capture": "smartphones, varied lighting", "subset": "Fruits Original only",
        "use": "same produce (banana, mango) and new produce (apple, grape, orange), RGB only",
    },
    "fruits360": {
        "title": "Fruits-360", "authors": "Muresan & Oltean (2018)", "doi": "10.17632/rp73yg93n8",
        "licence": "CC BY-SA 4.0", "modalities": ["rgb"], "capture": "100x100, white background, rotating fruit",
        "subset": "Test split", "use": "background shift (TR-6 produce) and new produce, RGB only",
    },
}


# ----------------------------------------------------------------------------- name normalisation
def _maturity(name: str) -> str:
    n = name.upper().replace(" ", "")
    if n.startswith("HALF"):
        return "half_mature"
    if n.startswith("IMMATURE"):
        return "immature"
    if n.startswith("MATURE"):
        return "mature"
    return "unknown"


def _guava_condition(name: Optional[str]) -> str:
    if name is None:
        return "unknown"
    n = name.upper().replace(" ", "")
    if "HEALTHY" in n:
        return "healthy"
    if "CHILL" in n:
        return "chilling_injury"
    if "MIXED" in n:
        return "drop_mixed"
    m = re.match(r"(\d+)CM", n)
    return f"drop_{m.group(1)}cm" if m else "unknown"


def _images(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXT
                  and not p.name.startswith("."))


# ----------------------------------------------------------------------------- per-dataset indexes
def index_guava(root: Path) -> list[dict]:
    base, recs = root / "guava", []
    for mod_dir, modality in (("DIGITAL PHOTOS", "rgb"), ("TI IMAGES", "thermal")):
        for p in _images(base / mod_dir):
            parts = p.relative_to(base / mod_dir).parts
            if parts[0].upper() == "DISEASED":
                day, maturity, condition = None, "unknown", "diseased"
            else:
                day = int(re.search(r"\d+", parts[0]).group())
                maturity = _maturity(parts[1]) if len(parts) > 2 else "unknown"
                condition = _guava_condition(parts[2] if len(parts) > 3 else None)
            recs.append({"dataset": "guava", "modality": modality, "produce": "guava", "condition": condition,
                         "day": day, "maturity": maturity, "path": str(p.relative_to(root))})
    return recs


def index_organic(root: Path) -> list[dict]:
    base, recs = root / "organic", []
    for p in _images(base):
        produce, mod, group = p.relative_to(base).parts[:3]
        recs.append({"dataset": "organic", "modality": "rgb" if mod.upper() == "RGB" else "thermal",
                     "produce": produce.lower(),
                     "condition": "non_organic" if group.lower().startswith("non") else "organic",
                     "day": None, "maturity": "unknown", "path": str(p.relative_to(root))})
    return recs


def index_fruitvision(root: Path) -> list[dict]:
    base, recs = root / "fruitvision" / "Fruits Original", []
    for p in _images(base):
        fruit, state = p.relative_to(base).parts[:2]
        recs.append({"dataset": "fruitvision", "modality": "rgb", "produce": fruit.lower(),
                     "condition": state.lower().replace("-", "_"), "day": None, "maturity": "unknown",
                     "path": str(p.relative_to(root))})
    return recs


def index_fruits360(root: Path) -> list[dict]:
    base, recs = root / "fruits360" / "fruits-360" / "Test", []
    for p in _images(base):
        cls = p.parent.name
        recs.append({"dataset": "fruits360", "modality": "rgb", "produce": cls.split()[0].lower(),
                     "condition": "rotten" if "rotten" in cls.lower() else "fresh", "day": None,
                     "maturity": "unknown", "class": cls, "path": str(p.relative_to(root))})
    return recs


def build_index(root) -> list[dict]:
    root = Path(root)
    recs = []
    for name, fn in (("guava", index_guava), ("organic", index_organic), ("fruitvision", index_fruitvision),
                     ("fruits360", index_fruits360)):
        if (root / name).is_dir():
            recs.extend(fn(root))
    return recs


# ----------------------------------------------------------------------------- spoilage label mapping
def tr6_label(dataset: str, condition: str) -> Optional[int]:
    """0 not spoiled, 1 spoiled, None where the external label has no TR-6 counterpart."""
    if dataset == "guava":
        return {"healthy": 0, "diseased": 1}.get(condition)
    if dataset in ("fruitvision", "fruits360"):
        return {"fresh": 0, "rotten": 1}.get(condition)
    return None


# ----------------------------------------------------------------------------- tiers
TIERS = {
    "guava_both":          dict(dataset="guava", cameras=("rgb", "thermal"), group=("condition", "day", "maturity")),
    "guava_rgb":           dict(dataset="guava", cameras=("rgb",)),
    "fruitvision_same":    dict(dataset="fruitvision", cameras=("rgb",), produce={"banana", "mango"}),
    "organic_both":        dict(dataset="organic", cameras=("rgb", "thermal"), group=("produce", "condition")),
    "fruitvision_new":     dict(dataset="fruitvision", cameras=("rgb",), produce={"apple", "grape", "orange"}),
    "fruits360_tr6":       dict(dataset="fruits360", cameras=("rgb",), produce=TR6_PRODUCE),
    "fruits360_new":       dict(dataset="fruits360", cameras=("rgb",), exclude_produce=TR6_PRODUCE),
}
CONTROLS = ("blank_black", "blank_white", "blank_grey", "noise", "blocked")


def _stratified(recs: list[dict], key, n: int, rng: random.Random) -> list[dict]:
    """Up to n records, spread as evenly as possible over the groups given by key(rec)."""
    groups = defaultdict(list)
    for r in recs:
        groups[key(r)].append(r)
    for g in groups.values():
        rng.shuffle(g)
    out, keys = [], sorted(groups, key=str)
    while len(out) < n and any(groups[k] for k in keys):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def make_tier(index: list[dict], tier: str, n: int, seed: int = 2026) -> list[dict]:
    """Samples of one tier: {'sample_id', 'tier', 'dataset', 'produce', 'condition', 'label', 'rgb', 'ir'}."""
    spec = TIERS[tier]
    rng = random.Random(f"{seed}-{tier}")
    recs = [r for r in index if r["dataset"] == spec["dataset"]]
    if "produce" in spec:
        recs = [r for r in recs if r["produce"] in spec["produce"]]
    if "exclude_produce" in spec:
        recs = [r for r in recs if r["produce"] not in spec["exclude_produce"]]
    if spec["dataset"] == "guava":
        recs = [r for r in recs if r["condition"] != "unknown"]

    if spec["cameras"] == ("rgb",):
        recs = [r for r in recs if r["modality"] == "rgb"]
        picked = _stratified(recs, lambda r: (r["produce"], r["condition"], r.get("class")), n, rng)
        pairs = [(r, None) for r in picked]
    else:
        keyf = lambda r: tuple(r[k] for k in spec["group"])
        by = defaultdict(lambda: {"rgb": [], "thermal": []})
        for r in recs:
            by[keyf(r)][r["modality"]].append(r)
        cands = []
        for k in sorted(by, key=str):
            rgb, th = by[k]["rgb"][:], by[k]["thermal"][:]
            rng.shuffle(rgb), rng.shuffle(th)
            cands.extend({"rgb": a, "thermal": b, "key": k} for a, b in zip(rgb, th))
        chosen = _stratified(cands, lambda c: c["key"], n, rng)
        pairs = [(c["rgb"], c["thermal"]) for c in chosen]

    out = []
    for i, (a, b) in enumerate(pairs):
        out.append({"sample_id": f"{tier}_{i:04d}", "tier": tier, "dataset": a["dataset"], "produce": a["produce"],
                    "condition": a["condition"], "day": a["day"], "maturity": a["maturity"],
                    "label": tr6_label(a["dataset"], a["condition"]), "rgb": a["path"],
                    "ir": b["path"] if b is not None else None})
    return out


def make_controls(n_per_kind: int, tr6_days: list[dict], seed: int = 2026) -> list[dict]:
    """Far-OOD inputs built from TR-6 days: both cameras replaced, gas absent.

    ``tr6_days``: [{'rgb': path, 'ir': path, 'fruit': ...}] (TR-6 test days, paths relative to the data root). 'blocked' covers 80% of the
    frame of the real day's images; the blank and noise kinds do not use the TR-6 image content."""
    rng = random.Random(f"{seed}-controls")
    out = []
    for kind in CONTROLS:
        if kind == "blocked":
            order = rng.sample(tr6_days, len(tr6_days))
            days = [order[i % len(order)] for i in range(n_per_kind)]   # each day reused with a new block position
        else:
            days = [{"rgb": None, "ir": None, "fruit": None}] * n_per_kind
        for i, d in enumerate(days):
            out.append({"sample_id": f"{kind}_{i:04d}", "tier": "far_ood", "dataset": "control", "produce": d["fruit"],
                        "condition": kind, "day": None, "maturity": "unknown", "label": None,
                        "rgb": d["rgb"], "ir": d["ir"], "seed": seed * 1000 + i})
    return out


# ----------------------------------------------------------------------------- images
def cache_path(cache_root: Path, rel: str) -> Path:
    return Path(cache_root) / (str(Path(rel).with_suffix("")) + ".png")


def cache_resized(rel_paths, external_root, cache_root) -> int:
    """Resize each image once to IMAGE_SIZE (as the model's transform does) and store it losslessly."""
    n = 0
    for rel in rel_paths:
        dst = cache_path(cache_root, rel)
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        img = Image.open(Path(external_root) / rel).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        img.save(dst)
        n += 1
    return n


_NORM_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_NORM_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def control_image(kind: str, source: Optional[torch.Tensor], seed: int) -> torch.Tensor:
    """A normalised (3, H, W) control image."""
    g = torch.Generator().manual_seed(seed)
    if kind == "blank_black":
        raw = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)
    elif kind == "blank_white":
        raw = torch.ones(3, IMAGE_SIZE, IMAGE_SIZE)
    elif kind == "blank_grey":
        raw = torch.full((3, IMAGE_SIZE, IMAGE_SIZE), 0.5)
    elif kind == "noise":
        raw = torch.rand(3, IMAGE_SIZE, IMAGE_SIZE, generator=g)
    elif kind == "blocked":
        assert source is not None
        img = source.clone()
        side = int(IMAGE_SIZE * np.sqrt(0.8))
        y, x = (torch.randint(0, IMAGE_SIZE - side + 1, (2,), generator=g)).tolist()
        black = (torch.zeros(3, 1, 1) - _NORM_MEAN) / _NORM_STD
        img[:, y:y + side, x:x + side] = black
        return img
    else:
        raise ValueError(kind)
    return (raw - _NORM_MEAN) / _NORM_STD


class OODDayDataset(Dataset):
    """Single-day inputs for the external tiers and controls, in the format ``trimodal.data.collate`` expects."""

    def __init__(self, samples: list[dict], cache_root, tr6_root=None):
        self.samples = samples
        self.cache_root = Path(cache_root)
        self.tr6_root = Path(tr6_root) if tr6_root is not None else None

    def _tr6(self, rel: Optional[str]) -> Optional[torch.Tensor]:
        if rel is None:
            return None
        p = Path(rel)
        if not p.is_absolute() and self.tr6_root is not None:
            p = self.tr6_root / p
        return load_image(str(p))

    def __len__(self) -> int:
        return len(self.samples)

    def _img(self, rel: Optional[str]) -> Optional[torch.Tensor]:
        if rel is None:
            return None
        return load_image(str(cache_path(self.cache_root, rel)))

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        blank = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)
        if s["dataset"] == "control":
            kind = s["condition"]
            src_rgb, src_ir = self._tr6(s["rgb"]), self._tr6(s["ir"])
            rgb, ir = control_image(kind, src_rgb, s["seed"]), control_image(kind, src_ir, s["seed"] + 1)
        else:
            rgb, ir = self._img(s["rgb"]), self._img(s["ir"])
        return {
            "rgb_seq": (rgb if rgb is not None else blank).unsqueeze(0),
            "ir_seq": (ir if ir is not None else blank).unsqueeze(0),
            "rgb_avail": torch.tensor([rgb is not None]),
            "ir_avail": torch.tensor([ir is not None]),
            "gas_seq": torch.zeros(1, 6), "gas_mask": torch.zeros(1), "gas_delta": torch.zeros(1),
            "T": 1, "fruit_idx": 0, "label": -1 if s["label"] is None else int(s["label"]), "days_until": 0.0,
        }
