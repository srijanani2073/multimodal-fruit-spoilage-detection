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


def test_return_features_and_extraction(synthetic, tmp_path):
    from trimodal.reliability import embeddings as E
    paths, loaders = synthetic
    torch.manual_seed(0)
    model = TrimodalModel("full", pretrained=False).eval()
    batch = next(iter(loaders["test"]))
    with torch.no_grad():
        plain = model(batch)
        feats = model(batch, return_features=True)
    assert torch.allclose(plain["cls_logits"], feats["cls_logits"])
    B, T = batch["pad_mask"].shape
    for k in ("emb_rgb", "emb_ir", "emb_gas", "z", "H"):
        assert feats[k].shape == (B, T, 64)
    assert feats["gas_recon_days"].shape == (B, T, 6)
    rows = torch.arange(B)
    assert torch.allclose(feats["H"][rows, feats["last_idx"]], feats["H_T"])

    ckpts = {}
    for seed in (0, 1):
        torch.manual_seed(seed)
        p = tmp_path / f"seed_{seed}" / "model_state.pt"
        p.parent.mkdir()
        torch.save(TrimodalModel("full", pretrained=False).state_dict(), p)
        ckpts[seed] = p
    arrays = E.extract_ensemble(ckpts, loaders, log=lambda *_: None)
    n_test = len(loaders["datasets"]["test"])
    assert arrays["test/H_T"].shape == (2, n_test, 64)
    assert arrays["test/emb_rgb"].shape[:2] == (2, n_test)
    meta = {s: E.trajectory_meta(loaders["datasets"][s]) for s in ("train", "val", "test")}
    E.save(arrays, meta, tmp_path / "out")
    back, meta_back = E.load(tmp_path / "out")
    assert np.array_equal(back["test/H_T"], arrays["test/H_T"]) and len(meta_back["test"]) == n_test
    # padded days are exactly where pad_mask says
    lens = [len(t["days"]) for t in meta["test"]]
    assert ((~arrays["test/pad_mask"]).sum(axis=1) == np.array(lens)).all()
