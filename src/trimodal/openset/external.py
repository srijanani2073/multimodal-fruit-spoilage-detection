"""Public datasets for external validation, as image tables for ``features.extract`` and ``loco``.

Folder layouts (``root`` = ``external_data/``)::

    fruitvision/Fruits Original/<fruit>/<Fresh|Rotten|Formalin-mixed>/**/*.jpg
    guava/DIGITAL PHOTOS/DAY d/<maturity>/<condition>/*.jpg     and   guava/DIGITAL PHOTOS/DISEASED/*.jpg

FruitVision photographs a different fruit in every image, so each image is its own cluster (``date``).
The guava set photographs fruit daily, so images of one day, maturity and condition form a cluster.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
FRUITVISION_STATES = {"fresh": "not_spoiled", "rotten": "spoiled"}


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXT
                  and not p.name.startswith("."))


def _cap(t: pd.DataFrame, max_per_class: int | None, seed: int) -> pd.DataFrame:
    if not max_per_class:
        return t.reset_index(drop=True)
    parts = [g.sample(min(len(g), max_per_class), random_state=seed) for _, g in t.groupby("cls")]
    return pd.concat(parts).sort_values(["cls", "path"]).reset_index(drop=True)


def fruitvision_table(root: Path, max_per_class: int | None = 500, seed: int = 0) -> pd.DataFrame:
    """Fresh and rotten images of every fruit (formalin-mixed is not spoilage and is left out)."""
    base, rows = Path(root) / "fruitvision" / "Fruits Original", []
    if not base.is_dir():
        return pd.DataFrame()
    for fruit_dir in sorted(d for d in base.iterdir() if d.is_dir()):
        for state_dir in sorted(d for d in fruit_dir.iterdir() if d.is_dir()):
            label = FRUITVISION_STATES.get(state_dir.name.strip().lower())
            if label is None:
                continue
            fruit = fruit_dir.name.strip().replace(" ", "_").title()
            for p in _images(state_dir):
                rel = str(p.relative_to(root))
                rows.append({"dataset": "fruitvision", "fruit": fruit, "label": label, "cls": f"{fruit}/{label}",
                             "condition": state_dir.name.strip().lower(), "date": rel, "day": 0, "path": rel})
    return _cap(pd.DataFrame(rows), max_per_class, seed) if rows else pd.DataFrame()


def _guava_condition(name: str | None) -> str:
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


def guava_table(root: Path, max_per_class: int | None = 500, seed: int = 0) -> pd.DataFrame:
    """RGB guava images labelled by condition: healthy, drop injuries, chilling injury, diseased."""
    base, rows = Path(root) / "guava" / "DIGITAL PHOTOS", []
    if not base.is_dir():
        return pd.DataFrame()
    for p in _images(base):
        parts = p.relative_to(base).parts
        if parts[0].upper().startswith("DISEASED"):
            day, maturity, condition = 0, "unknown", "diseased"
        else:
            m = re.search(r"\d+", parts[0])
            day = int(m.group()) if m else 0
            maturity = parts[1].strip().lower() if len(parts) > 2 else "unknown"
            condition = _guava_condition(parts[2] if len(parts) > 3 else None)
        if condition == "unknown":
            continue
        label = "not_spoiled" if condition == "healthy" else "spoiled"
        rows.append({"dataset": "guava", "fruit": "Guava", "label": label, "cls": f"Guava/{condition}",
                     "condition": condition, "date": f"{day}|{maturity}|{condition}", "day": day,
                     "path": str(p.relative_to(root))})
    return _cap(pd.DataFrame(rows), max_per_class, seed) if rows else pd.DataFrame()
