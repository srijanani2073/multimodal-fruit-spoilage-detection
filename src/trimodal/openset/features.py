"""Frozen foundation-model features for every TR-6 image.

``image_table`` lists every sRGB and thermal image of the manifest's (non-excluded) days with its produce,
label, day, split and session. ``load_encoder`` returns a frozen backbone (CLIP through open_clip, DINOv2
through transformers) and ``extract`` runs it over the table. CLIP also embeds the text prompts of
``prompts`` for zero-shot scores.

Files written by ``save`` under ``out``:

    images_<modality>.csv            one row per image (row order = feature order)
    <backbone>_<modality>.npy        (N, d) float32 image features, not normalised
    <backbone>_text.npz              CLIP only: prompts, produce, state, (P, d) text features
    info.json                        backbone settings, dimensions and image counts
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ..config import FRUITS, Paths
from ..data import build_image_index, read_manifest

BACKBONES = {
    "clip_b16": {"lib": "open_clip", "arch": "ViT-B-16", "weights": "openai"},
    "clip_l14": {"lib": "open_clip", "arch": "ViT-L-14", "weights": "openai"},
    "dinov2_b14": {"lib": "hf", "repo": "facebook/dinov2-base"},
}
MODALITIES = {"rgb": "rgb", "thermal": "ir"}
PRODUCE_NAMES = {"Banana": "banana", "Carrot": "carrot", "Guava": "guava",
                 "Indian_Gooseberry": "Indian gooseberry", "Mango": "mango", "Tomato": "tomato"}
TEMPLATES = ["a photo of a {state} {produce}.", "a close-up photo of a {state} {produce}.",
             "a photo of a {state} {produce} on a table."]
STATES = {"fresh": ["fresh", "ripe", "healthy"], "spoiled": ["spoiled", "rotten", "decayed"]}
SESSION_ORDER = {"morning": 0, "afternoon": 1, "evening": 2}


def image_table(paths: Paths, index: Optional[dict] = None) -> dict[str, pd.DataFrame]:
    """{'rgb': table, 'thermal': table}, one row per image of every non-excluded manifest day."""
    index = index if index is not None else build_image_index(paths.data_root)
    out = {m: [] for m in MODALITIES}
    for r in read_manifest(paths.manifest):
        base = {"fruit": r["fruit"], "label": r["label"], "cls": f"{r['fruit']}/{r['label']}",
                "date": r["actual_date"], "day": int(float(r["corrected_day_index"])),
                "days_until": float(r["days_until_spoilage"] or "nan"),
                "split": r.get("split", "").strip().lower()}
        for s in SESSION_ORDER:
            entry = index.get((r["fruit"], r["label"], r["actual_date"], s), {})
            for m, key in MODALITIES.items():
                for i, p in enumerate(entry.get(key, [])):
                    out[m].append({**base, "session": s, "shot": i,
                                   "path": str(Path(p).relative_to(paths.data_root))})
    tables = {}
    for m, rows in out.items():
        t = pd.DataFrame(rows)
        if len(t):
            t["_s"] = t["session"].map(SESSION_ORDER)
            t = t.sort_values(["fruit", "label", "day", "_s", "shot"]).drop(columns="_s").reset_index(drop=True)
        tables[m] = t
    return tables


def table_hash(table: pd.DataFrame) -> str:
    return hashlib.md5("\n".join(table["path"]).encode()).hexdigest()


class Encoder:
    """A frozen image backbone: ``encode(list of PIL images) -> (n, d)``; CLIP also has ``encode_text``."""

    def __init__(self, name: str, device: str, image_fn: Callable, preprocess: Callable,
                 text_fn: Optional[Callable] = None):
        self.name, self.device = name, device
        self._image_fn, self._preprocess, self._text_fn = image_fn, preprocess, text_fn

    @torch.no_grad()
    def encode(self, images: list) -> np.ndarray:
        x = self._preprocess(images).to(self.device)
        return self._image_fn(x).float().cpu().numpy()

    @torch.no_grad()
    def encode_text(self, prompts: list[str]) -> np.ndarray:
        if self._text_fn is None:
            raise ValueError(f"{self.name} has no text encoder")
        return self._text_fn(prompts).float().cpu().numpy()

    @property
    def has_text(self) -> bool:
        return self._text_fn is not None


def load_encoder(name: str, device: str, pretrained: bool = True) -> Encoder:
    """``pretrained=False`` builds the architecture with random weights (tests only)."""
    cfg = BACKBONES[name]
    if cfg["lib"] == "open_clip":
        import open_clip
        model, _, tf = open_clip.create_model_and_transforms(
            cfg["arch"], pretrained=cfg["weights"] if pretrained else None)
        model = model.to(device).eval()
        tok = open_clip.get_tokenizer(cfg["arch"])
        return Encoder(name, device, model.encode_image, lambda ims: torch.stack([tf(im) for im in ims]),
                       lambda ps: model.encode_text(tok(ps).to(device)))
    from transformers import AutoImageProcessor, AutoModel, Dinov2Config, Dinov2Model
    if pretrained:
        model, proc = AutoModel.from_pretrained(cfg["repo"]), AutoImageProcessor.from_pretrained(cfg["repo"])
    else:
        model = Dinov2Model(Dinov2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                                         intermediate_size=128, image_size=224, patch_size=14))
        from transformers import BitImageProcessor
        proc = BitImageProcessor(size={"shortest_edge": 256}, crop_size={"height": 224, "width": 224},
                                 do_center_crop=True, image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])
    model = model.to(device).eval()
    return Encoder(name, device, lambda x: model(pixel_values=x).pooler_output,
                   lambda ims: proc(images=ims, return_tensors="pt")["pixel_values"])


def extract(encoder: Encoder, table: pd.DataFrame, data_root: Path, batch_size: int = 32,
            progress: Optional[Callable] = None) -> np.ndarray:
    """(N, d) features in the table's row order."""
    chunks = []
    starts = range(0, len(table), batch_size)
    for i in (progress(starts) if progress else starts):
        ims = [Image.open(Path(data_root) / p).convert("RGB") for p in table["path"].iloc[i:i + batch_size]]
        chunks.append(encoder.encode(ims))
    return np.concatenate(chunks).astype(np.float32)


def prompts(fruits=None, names: dict | None = None) -> pd.DataFrame:
    """Every template x state word x produce, with the produce and the state ('fresh' / 'spoiled')."""
    fruits = FRUITS if fruits is None else list(fruits)
    names = {**PRODUCE_NAMES, **(names or {})}
    rows = [{"fruit": f, "state": st, "prompt": t.format(state=w, produce=names.get(f, f.replace("_", " ").lower()))}
            for f in fruits for st, words in STATES.items() for w in words for t in TEMPLATES]
    return pd.DataFrame(rows)


def text_dict(encoder: "Encoder", fruits, names: dict | None = None) -> dict:
    """CLIP prompt features for ``zero_shot``: {'prompt', 'fruit', 'state', 'feats'}."""
    p = prompts(fruits, names)
    return {"prompt": p["prompt"].to_numpy(), "fruit": p["fruit"].to_numpy(), "state": p["state"].to_numpy(),
            "feats": encoder.encode_text(list(p["prompt"])).astype(np.float32)}


def save(out: Path, name: str, modality: str, feats: np.ndarray, table: pd.DataFrame) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"images_{modality}.csv", index=False)
    np.save(out / f"{name}_{modality}.npy", feats)
    info_path = out / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info.setdefault(name, {**BACKBONES[name], "dim": int(feats.shape[1])})
    info[name][modality] = {"n": int(len(table)), "table_md5": table_hash(table)}
    info_path.write_text(json.dumps(info, indent=2))


def save_text(out: Path, name: str, encoder: Encoder) -> pd.DataFrame:
    p = prompts()
    np.savez(Path(out) / f"{name}_text.npz", prompt=p["prompt"].to_numpy(), fruit=p["fruit"].to_numpy(),
             state=p["state"].to_numpy(), feats=encoder.encode_text(list(p["prompt"])).astype(np.float32))
    return p


def load(out: Path, name: str, modality: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Features and their image table; checks that the table is the one the features were made from."""
    out = Path(out)
    table = pd.read_csv(out / f"images_{modality}.csv", dtype={"date": str})
    feats = np.load(out / f"{name}_{modality}.npy")
    info = json.loads((out / "info.json").read_text())[name][modality]
    if len(table) != len(feats) or table_hash(table) != info["table_md5"]:
        raise ValueError(f"{name}_{modality}: features do not match images_{modality}.csv")
    return feats, table


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def zero_shot(img: np.ndarray, text: dict, fruits) -> np.ndarray:
    """P(spoiled) per image from CLIP prompts of the image's own produce (mean prompt per state, scale 100)."""
    tf, tfruit, tstate = l2(text["feats"]), text["fruit"], text["state"]
    img = l2(img)
    out = np.empty(len(img))
    fruits = np.asarray(fruits)
    for f in np.unique(fruits):
        proto = np.stack([l2(tf[(tfruit == f) & (tstate == st)].mean(0)) for st in ("fresh", "spoiled")])
        logits = 100.0 * img[fruits == f] @ proto.T
        logits -= logits.max(1, keepdims=True)
        e = np.exp(logits)
        out[fruits == f] = e[:, 1] / e.sum(1)
    return out
