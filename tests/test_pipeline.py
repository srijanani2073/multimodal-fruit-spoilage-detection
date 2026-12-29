"""Smoke tests on a synthetic TR-6: data pipeline, every model variant, one training epoch, evaluation.

    pytest -q tests/
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic_tr6 import make_synthetic_tr6  # noqa: E402
from trimodal.config import VARIANTS, Paths, TrainConfig  # noqa: E402
from trimodal.data import make_loaders  # noqa: E402
from trimodal.model import TrimodalModel, dummy_batch  # noqa: E402


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("tr6")
    data_root, manifest = make_synthetic_tr6(root)
    paths = Paths(data_root, manifest, root / "outputs")
    return paths, make_loaders(paths, batch_size=4)


def test_trajectories(synthetic):
    _, loaders = synthetic
    ds = loaders["datasets"]
    assert len(ds["train"]) == 12 and len(ds["test"]) == 12
    assert len(ds["calib"]) == 24
    traj = ds["train"].trajectories[0]
    days = [d["day_idx"] for d in traj["days"]]
    assert days == sorted(days)


def test_collate_shapes(synthetic):
    _, loaders = synthetic
    b = next(iter(loaders["train"]))
    B, T = b["pad_mask"].shape
    assert b["rgb_seq"].shape == (B, T, 3, 224, 224)
    assert b["gas_seq"].shape == (B, T, 6)
    assert b["rgb_avail"].dtype == torch.bool and b["gas_mask"].dtype == torch.float32


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_variant_forward(variant):
    torch.manual_seed(0)
    model = TrimodalModel(variant, pretrained=False).eval()
    batch = dummy_batch(B=2, T=3)
    batch["pad_mask"][1, 2] = True     # second trajectory is one day shorter
    batch["rgb_avail"][0, 1] = False   # a missing image
    batch["gas_mask"][:, 0] = 0.0      # missing gas on day one
    with torch.no_grad():
        out = model(batch)
    assert out["cls_logits"].shape == (2, 2)
    assert out["reg_output"].shape == (2, 1)
    assert out["last_idx"].tolist() == [2, 1]
    assert torch.isfinite(out["cls_logits"]).all()


def test_state_dict_names_match_notebooks():
    keys = set(TrimodalModel("full", pretrained=False).state_dict())
    for k in ("gas_encoder.cell.x_mean", "fusion.attn.in_proj_weight", "temporal.pos_enc.pe",
              "rgb_encoder.cbam.channel_attn.mlp.0.weight", "gas_recon_head.3.weight"):
        assert k in keys, k


def test_train_and_evaluate(synthetic, tmp_path):
    from trimodal.evaluation import evaluate_ensemble, find_checkpoints
    from trimodal.training import train_one_seed

    paths, loaders = synthetic
    cfg = TrainConfig(epochs=1, pretrained=False, unfreeze_epochs=(1, 2, 3))
    for seed in (0, 1):
        s = train_one_seed("full", seed, loaders, cfg, tmp_path / "full" / f"seed_{seed}", "cpu", log=lambda _: None)
        assert (tmp_path / "full" / f"seed_{seed}" / "model_state.pt").exists()
        assert 0.0 <= s["best_val_f1"] <= 1.0
    ckpts = find_checkpoints(tmp_path / "full")
    assert sorted(ckpts) == [0, 1]
    res = evaluate_ensemble(ckpts, "full", loaders, "cpu", log=lambda _: None)
    assert 0.1 <= res["threshold"]["threshold"] <= 0.9
    assert len(res["per_trajectory"]) == 12


def test_robustness_is_deterministic(synthetic):
    from trimodal.robustness import corrupt_batch, corruption_generator

    _, loaders = synthetic
    b = next(iter(loaders["test"]))
    a1 = corrupt_batch(b, "joint", 0.5, corruption_generator("full", 0, "joint", 0.5, 0))
    a2 = corrupt_batch(b, "joint", 0.5, corruption_generator("full", 0, "joint", 0.5, 0))
    assert torch.equal(a1["rgb_avail"], a2["rgb_avail"]) and torch.equal(a1["gas_mask"], a2["gas_mask"])
    assert not (a1["rgb_avail"] & b["pad_mask"]).any()
    assert corrupt_batch(b, "rgb", 0.0, corruption_generator(1)) is b


def test_stats():
    from trimodal.stats import benjamini_hochberg, bootstrap_f1_ci, paired_bootstrap

    y = [0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1]
    ci = bootstrap_f1_ci(y, y, n_boot=200)
    assert ci["f1"] == 1.0 and ci["ci_low"] == 1.0
    r = paired_bootstrap(y, y, [1] * len(y), n_boot=200)
    assert r["delta_f1"] > 0 and 0 <= r["p_value"] <= 1
    bh = benjamini_hochberg([0.01, 0.04, 0.03, 0.5])
    assert [x["significant"] for x in bh] == [True, False, False, False]
    assert np.allclose([x["p_adj"] for x in bh], [0.04, 0.16 / 3, 0.16 / 3, 0.5])


# --- Phase 2 reproduction fixes -------------------------------------------------------------------
def _notebook04_fusion_reference(fusion, rgb, ir, gas, rgb_av, ir_av, gas_av):
    """CrossModalFusion.forward exactly as it ran in notebook 04 on 27 Aug 2026 (commit 23b6a75)."""
    tokens = torch.stack([rgb, ir, gas], dim=1)
    avail = torch.stack([rgb_av, ir_av, gas_av], dim=1)
    kpm = ~avail
    fully_missing = kpm.all(dim=1)
    if fully_missing.any():
        kpm = kpm.clone()
        kpm[fully_missing] = False
    attended, _ = fusion.attn(tokens, tokens, tokens, key_padding_mask=kpm,
                              need_weights=True, average_attn_weights=True)
    return fusion.norm(tokens + attended).mean(dim=1)


def test_fusion_pooling_matches_notebook04():
    from trimodal.model import CrossModalFusion
    torch.manual_seed(0)
    fusion = CrossModalFusion(64, 4, 0.1, True).eval()
    assert fusion.pooling == "all"
    B = 6
    x = [torch.randn(B, 64) for _ in range(3)]
    av = [torch.tensor([1, 1, 0, 1, 0, 0], dtype=torch.bool), torch.tensor([1, 0, 1, 1, 0, 0], dtype=torch.bool),
          torch.tensor([1, 1, 1, 0, 1, 0], dtype=torch.bool)]
    with torch.no_grad():
        ours, _ = fusion(*x, *av)
        ref = _notebook04_fusion_reference(fusion, *x, *av)
        fusion.pooling = "available"
        masked, _ = fusion(*x, *av)
    assert torch.allclose(ours, ref, atol=1e-6)
    full = torch.stack(av).all(dim=0)
    assert torch.allclose(masked[full], ours[full], atol=1e-6)      # identical when nothing is missing
    assert not torch.allclose(masked[~full], ours[~full], atol=1e-4)  # differ when something is


def test_gas_normalisation():
    from trimodal.data import normalize_gas
    stats = {"Banana": {"morning": {"mean_ppm": {"mean": 10.0, "std": 2.0}, "std_ppm": {"mean": 1.0, "std": 0.5},
                                    "left_ppm": {"mean": 9.0, "std": 3.0}, "right_ppm": {"mean": 11.0, "std": 1.0}}}}
    assert normalize_gas(stats, "Banana", "morning", 12.0, 2.0, 12.0, 10.0) == (1.0, 2.0, 1.0, -1.0)
    assert normalize_gas(stats, "Mango", "morning", 12.0, 2.0, 12.0, 10.0) == (12.0, 2.0, 12.0, 10.0)
    assert normalize_gas(None, "Banana", "morning", 12.0, 2.0, 12.0, 10.0) == (12.0, 2.0, 12.0, 10.0)


def test_repo_gas_norm_stats_are_real():
    """The stats the reported models were trained with (27 Aug 2026), not the identity file of 18 Sep."""
    import json
    from trimodal.config import DEFAULT_GAS_NORM
    stats = json.load(open(DEFAULT_GAS_NORM))["stats"]
    assert all(v["n"] > 0 for fruit in stats.values() for v in fruit.values())
    assert stats["Banana"]["morning"]["mean_ppm"]["mean"] != 0.0


def test_matched_baseline_variants(synthetic):
    from trimodal.config import VARIANTS
    paths, loaders = synthetic
    batch = next(iter(loaders["test"]))
    for name, mods in (("rgb", ("rgb",)), ("thermal", ("ir",)), ("gas", ("gas",)), ("thermal_gas", ("ir", "gas"))):
        assert VARIANTS[name]["modalities"] == mods
        torch.manual_seed(0)
        m = TrimodalModel(name, pretrained=False).eval()
        with torch.no_grad():
            out = m(batch, return_features=True)
        for k, key in (("rgb", "emb_rgb"), ("ir", "emb_ir"), ("gas", "emb_gas")):
            assert (out[key].abs().sum() == 0) == (k not in mods), (name, k)
        changed = dict(batch); changed["rgb_seq"] = torch.randn_like(batch["rgb_seq"])
        with torch.no_grad():
            out2 = m(changed)
        assert torch.allclose(out["cls_logits"], out2["cls_logits"]) == ("rgb" not in mods)


def test_loso_loaders(synthetic):
    from trimodal.data import make_loso_loaders, specimens
    paths, _ = synthetic
    spec = specimens(paths)
    assert len(spec) == 12
    held = spec[3]
    lo = make_loso_loaders(paths, held)
    ds = lo["datasets"]
    assert len(ds["test"]) == 1 and (ds["test"].trajectories[0]["fruit"], ) == (held[0],)
    keys = {(t["fruit"], t["label"]) for s in ("train", "val") for t in ds[s].trajectories}
    from trimodal.config import LABELS
    assert (held[0], LABELS[held[1]]) not in keys and len(ds["train"]) == 11
    assert ds["test"].n_days() > max(len(t["days"]) for t in ds["val"].trajectories)


def test_calibration_stats():
    from trimodal.stats import expected_calibration_error, brier_score, paired_bootstrap_auc, bootstrap_auc_ci
    y = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    p = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7, 0.6, 0.4])
    assert expected_calibration_error(y, p) < 0.35 and brier_score(y, p) < 0.1
    assert expected_calibration_error(y, 1 - p) > 0.5
    r = paired_bootstrap_auc(y, p, 1 - p, n_boot=500)
    assert r["delta_auc"] == 1.0 and r["p_value"] < 0.05
    assert bootstrap_auc_ci(y, p, n_boot=200)["auc"] == 1.0


def test_training_stops_on_nan(synthetic, tmp_path, monkeypatch):
    import trimodal.training as T
    from trimodal.config import TrainConfig
    paths, loaders = synthetic
    real = T.multitask_loss
    def bad(*a, **k):
        loss, parts = real(*a, **k)
        return loss * float("nan"), parts
    monkeypatch.setattr(T, "multitask_loss", bad)
    import pytest
    with pytest.raises(FloatingPointError):
        T.train_one_seed("gas", 0, loaders, TrainConfig(epochs=1, pretrained=False), tmp_path / "r", "cpu", log=lambda *_: None)
    assert not (tmp_path / "r" / "model_state.pt").exists()


def test_safe_layernorm2d_matches_torchvision():
    from torchvision.models.convnext import LayerNorm2d
    from trimodal.model import SafeLayerNorm2d, build_backbone
    torch.manual_seed(0)
    ref = LayerNorm2d(96, eps=1e-6)
    with torch.no_grad():
        ref.weight.normal_(); ref.bias.normal_()
    safe = SafeLayerNorm2d(ref)
    x1 = torch.randn(3, 96, 7, 7, requires_grad=True); x2 = x1.detach().clone().requires_grad_(True)
    y1, y2 = ref(x1), safe(x2)
    assert torch.allclose(y1, y2, atol=1e-5)
    g = torch.randn_like(y1)
    (y1 * g).sum().backward(); gw_ref, gb_ref = ref.weight.grad.clone(), ref.bias.grad.clone()
    ref.weight.grad = None; ref.bias.grad = None
    (y2 * g).sum().backward()
    assert torch.allclose(ref.weight.grad, gw_ref, atol=1e-4) and torch.allclose(ref.bias.grad, gb_ref, atol=1e-4)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-4)
    bb, _ = build_backbone("convnext_tiny", pretrained=False)
    assert sum(isinstance(m, SafeLayerNorm2d) for m in bb.modules()) == 4
    assert not any(isinstance(m, LayerNorm2d) for m in bb.modules())
    assert "6.0.weight" in bb.state_dict() and "0.1.bias" in bb.state_dict()


@pytest.mark.parametrize("backbone", ["clip_b16", "dinov2_b14"])
def test_openset_features(synthetic, tmp_path, backbone):
    from trimodal.openset import features as F
    paths, _ = synthetic
    tables = F.image_table(paths)
    assert set(tables) == {"rgb", "thermal"} and len(tables["rgb"]) > 0
    t = tables["rgb"]
    assert (t["path"].map(lambda p: (paths.data_root / p).is_file())).all()
    assert t.groupby("cls")["day"].apply(lambda d: d.is_monotonic_increasing).all()
    enc = F.load_encoder(backbone, "cpu", pretrained=False)
    for m, tab in tables.items():
        feats = F.extract(enc, tab, paths.data_root, batch_size=8)
        assert feats.shape[0] == len(tab) and np.isfinite(feats).all()
        F.save(tmp_path, backbone, m, feats, tab)
        f2, t2 = F.load(tmp_path, backbone, m)
        assert np.array_equal(f2, feats) and t2["date"].equals(tab["date"])
    if enc.has_text:
        F.save_text(tmp_path, backbone, enc)
        text = dict(np.load(tmp_path / f"{backbone}_text.npz", allow_pickle=True))
        p = F.zero_shot(feats, text, tab["fruit"])
        assert p.shape == (len(tab),) and ((p >= 0) & (p <= 1)).all()
