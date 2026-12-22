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


def _fake_external(root):
    from PIL import Image
    def img(p):
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 30), (120, 80, 40)).save(p)
    for mod in ("DIGITAL PHOTOS", "TI IMAGES"):
        for day in (1, 2):
            for mat, cond in (("HALF MATURED", "15cm"), ("IMMATURE", "HEALTHY"), ("MATURED", "30CM DROP"),
                              ("MATURE", "CHILLING INJURED MATURED")):
                for k in range(3):
                    img(root / "guava" / mod / f"DAY {day}" / mat / cond / f"{mod[:2]}_{day}_{k}.jpg")
    for k in range(4):
        img(root / "guava" / "DIGITAL PHOTOS" / "DISEASED" / f"d{k}.jpg")
    for prod in ("Apple", "Cucumber"):
        for mod, tag in (("RGB", "RGB"), ("Thermal", "Thermal")):
            for grp in ("Organic", "Non-organic"):
                for k in range(3):
                    img(root / "organic" / prod / mod / f"{grp}- {prod}- {tag}" / f"{k}.jpg")
    for fruit in ("Banana", "Apple"):
        for st in ("Fresh", "Rotten", "Formalin-mixed"):
            for k in range(3):
                img(root / "fruitvision" / "Fruits Original" / fruit / st / f"{k}.jpg")
    for cls in ("Banana Red 1", "Tomato 4", "Apple Rotten 1", "Kiwi 1"):
        for k in range(3):
            img(root / "fruits360" / "fruits-360" / "Test" / cls / f"r_{k}_100.jpg")


def test_external_index_tiers_and_dataset(tmp_path):
    from trimodal.data import collate
    from trimodal.reliability import external as X
    root, cache = tmp_path / "external_data", tmp_path / "cache"
    _fake_external(root)
    index = X.build_index(root)
    by = lambda **kw: [r for r in index if all(r[k] == v for k, v in kw.items())]
    assert len(by(dataset="guava", condition="diseased")) == 4
    assert len(by(dataset="guava", condition="chilling_injury", modality="thermal")) == 6
    assert {r["maturity"] for r in by(dataset="guava")} >= {"half_mature", "immature", "mature"}
    assert len(by(dataset="organic", condition="non_organic", modality="rgb")) == 6
    assert len(by(dataset="fruitvision")) == 18 and len(by(dataset="fruits360", condition="rotten")) == 3

    guava = X.make_tier(index, "guava_both", n=100)
    assert guava and all(s["ir"] and s["rgb"] for s in guava)
    meta = {r["path"]: r for r in index}
    for s in guava:   # pairs come from the same group
        a, b = meta[s["rgb"]], meta[s["ir"]]
        assert (a["condition"], a["day"], a["maturity"]) == (b["condition"], b["day"], b["maturity"])
        assert a["modality"] == "rgb" and b["modality"] == "thermal"
    assert X.make_tier(index, "guava_both", n=100) == guava          # deterministic
    same = X.make_tier(index, "fruitvision_same", n=4)
    assert len(same) == 4 and {s["produce"] for s in same} == {"banana"} and all(s["ir"] is None for s in same)
    assert {s["produce"] for s in X.make_tier(index, "fruits360_tr6", n=50)} == {"banana", "tomato"}
    g_rgb = X.make_tier(index, "guava_rgb", n=100)
    assert "diseased" in {s["condition"] for s in g_rgb} and all(meta[s["rgb"]]["modality"] == "rgb" for s in g_rgb)
    assert {s["produce"] for s in X.make_tier(index, "fruits360_new", n=50)} == {"apple", "kiwi"}

    samples = guava[:3] + same[:2]
    assert X.cache_resized({p for s in samples for p in (s["rgb"], s["ir"]) if p}, root, cache) > 0
    some_tr6 = str(X.cache_path(cache, samples[0]["rgb"]))
    controls = X.make_controls(2, [{"rgb": some_tr6, "ir": some_tr6, "fruit": "Banana"}])
    assert sum(c["condition"] == "blocked" for c in controls) == 2
    ds = X.OODDayDataset(samples + controls, cache)
    batch = collate([ds[i] for i in range(len(ds))])
    assert batch["rgb_seq"].shape == (len(ds), 1, 3, 224, 224)
    assert batch["ir_avail"][:3].all() and not batch["ir_avail"][3:5].any() and batch["gas_mask"].sum() == 0
    blocked = [i for i, s in enumerate(ds.samples) if s["condition"] == "blocked"]
    assert blocked and not torch.equal(batch["rgb_seq"][blocked[0], 0], ds[blocked[0]]["rgb_seq"][0] * 0)
    model = TrimodalModel("full", pretrained=False).eval()
    with torch.no_grad():
        out = model(batch, return_features=True)
    assert out["H_T"].shape == (len(ds), 64)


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


def test_ood_module(synthetic, tmp_path):
    from trimodal.reliability import ood as O
    paths, loaders = synthetic
    test_ds = loaders["datasets"]["test"]
    days = O.single_day_dataset(test_ds)
    assert len(days) == test_ds.n_days() and all(len(t["days"]) == 1 for t in days.trajectories)
    masked = O.single_day_dataset(test_ds, drop=("ir", "gas"))
    item = masked[0]
    assert not item["ir_avail"].any() and item["gas_mask"].sum() == 0 and item["rgb_avail"].all()

    ck = {}
    for s in (0, 1):
        torch.manual_seed(s)
        p = tmp_path / f"seed_{s}" / "model_state.pt"; p.parent.mkdir()
        torch.save(TrimodalModel("full", pretrained=False).state_dict(), p); ck[s] = p
    out = O.run_ensemble(ck, "full", days, "cpu", log=lambda *_: None)
    assert out["logits"].shape == (2, len(days), 2) and out["H"].shape == (2, len(days), 64)

    rng = np.random.default_rng(0)
    H_id = rng.normal(0, 1, (2, 200, 8)); y = rng.integers(0, 2, 200)
    H_far = rng.normal(6, 1, (2, 50, 8))
    m = O.Mahalanobis().fit(H_id, y)
    assert m.score(H_far).min() > np.percentile(m.score(H_id), 99)
    head = O.ProduceHead().fit(H_id, rng.integers(0, 3, 200))
    assert head.score(H_id).shape == (200,)

    lg = np.array([[[5.0, 0.0], [0.1, 0.0]], [[5.0, 0.0], [0.0, 0.1]]])
    assert O.msp_score(lg)[0] < O.msp_score(lg)[1]
    assert O.energy_score(lg)[0] < O.energy_score(lg)[1]
    assert O.ensemble_score(lg)[0] < 0.01

    v = np.arange(1, 22, dtype=float)
    assert O.acceptance_threshold(v, 0.95) == 20.0 and O.acceptance_threshold(v, 0.99) == 21.0
    ids, oods = rng.normal(0, 1, 60), rng.normal(2, 1, 40)
    d = O.detection_metrics(ids, oods)
    assert 0.85 < d["AUROC"] < 1 and 0 <= d["FPR@95TPR"] <= 1
    b = O.bootstrap_auroc(ids, oods, id_clusters=np.repeat(np.arange(12), 5), n_boot=300)
    assert b["ci_low"] < d["AUROC"] < b["ci_high"]
    pb = O.paired_bootstrap_auroc(ids, oods, -ids, -oods, n_boot=300)
    assert pb["delta_AUROC"] > 0.5 and pb["p_value"] < 0.05

    labels = np.array([0, 1, 1, 0, 1]); preds = np.array([0, 1, 0, 0, 1]); sc = np.array([0.1, 0.2, 0.9, 0.3, 0.4])
    rc = O.risk_coverage(sc, labels, preds)
    assert rc["risk"][-1] == 0.2 and rc["risk"][3] == 0.0
    assert O.f1_at_coverage(sc, labels, preds, 0.8) == 1.0


def test_fast_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    from trimodal.reliability.ood import fast_auroc
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 5, 40).astype(float), rng.integers(1, 6, 30).astype(float)
    ref = roc_auc_score(np.r_[np.zeros(40), np.ones(30)], np.r_[a, b])
    assert abs(fast_auroc(a, b) - ref) < 1e-12


def test_calibration_module():
    from trimodal.reliability import calibration as C
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    seen = np.where(rng.uniform(size=400) < 0.2, 1 - y, y)
    z = np.where(seen[:, None] == np.array([0, 1]), 3.0, -3.0) + rng.normal(0, 0.5, (400, 2))
    T = C.fit_temperature(z, y)
    assert T > 1.5 and C.nll(z, y, T) < C.nll(z, y, 1.0)
    p = C.prob_spoiled(z, T)
    assert sum(b["n"] for b in C.reliability_bins(y, p)) == 400

    assert C.conformal_quantile(np.arange(12) / 12, 0.1) == 11 / 12
    assert C.conformal_quantile(np.arange(5) / 5, 0.1) == float("inf")
    assert C.prediction_sets([0.9, 0.5, 0.1], 0.3) == [(1,), (), (0,)]
    assert C.prediction_sets([0.6], 0.6) == [(0, 1)]
    lo, hi = C.coverage_bounds(12, 0.1)
    assert lo == 0.9 and abs(hi - (0.9 + 1 / 13)) < 1e-12
    pr = rng.uniform(0, 1, 200); yy = (rng.uniform(0, 1, 200) < pr).astype(int)
    s = C.set_summary(C.loo_conformal_sets(pr, yy, 0.1), yy)
    assert s["coverage"] >= 0.85 and s["coverage 95% CI"][0] < s["coverage"] < s["coverage 95% CI"][1]

    labels = np.array([1, 1, 0, 0, 1]); probs = np.array([0.9, 0.4, 0.2, 0.6, 0.55])
    d = C.decide(probs, 0.5, ood=np.array([0, 0, 0, 0, 5]), ood_cut=1)
    assert d.tolist() == [1, 0, 0, 1, -1]
    assert C.expected_cost(labels, d, c_fn=5, c_manual=0.5) == (5 + 1 + 0.5) / 5
    pol = C.optimal_policy(labels, probs, c_fn=10, ood=np.array([0, 3, 0, 0, 1]), c_manual=0.5)
    assert pol["cost"] <= C.expected_cost(labels, C.decide(probs, 0.5), 10)
    assert (C.budget_routing(probs, 0.5, np.arange(5.0), budget=0.2) == -1).sum() == 1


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


def test_faults_module(synthetic):
    from trimodal.reliability import faults as Fm
    paths, loaders = synthetic
    batch = next(iter(loaders["test"]))
    torch.manual_seed(0)
    m = TrimodalModel("full", pretrained=False).eval()
    with torch.no_grad():
        ref = m(batch, return_features=True)
        e_rgb, e_ir = m.encode_image(batch["rgb_seq"], "rgb"), m.encode_image(batch["ir_seq"], "ir")
        e_gas = m.encode_gas(batch["gas_seq"], batch["gas_mask"], batch["gas_delta"], batch["pad_mask"])
        dec = m.decode(e_rgb, e_ir, e_gas, batch["rgb_avail"], batch["ir_avail"], batch["gas_mask"], batch["pad_mask"])
    assert torch.allclose(dec["cls_logits"], ref["cls_logits"], atol=1e-5)
    assert torch.allclose(dec["gas_recon_days"], ref["gas_recon_days"], atol=1e-5)

    ds = loaders["datasets"]["test"]
    for i, t in enumerate(ds.trajectories[: batch["pad_mask"].shape[0]]):
        T = len(t["days"])
        day = np.array([[d["day_idx"] for d in t["days"]]]); gm = batch["gas_mask"][i:i+1, :T].numpy()
        assert np.allclose(Fm.gas_delta(day, gm, np.zeros((1, T), bool))[0], batch["gas_delta"][i, :T].numpy())

    rng = np.random.default_rng(0)
    g = np.zeros((2, 4, 6), np.float32); g[..., Fm.SESSION] = 0.5
    gm = np.ones((2, 4)); pad = np.zeros((2, 4), bool); pad[1, 3] = True; sig = np.ones(6)
    d, tch = Fm.gas_fault(g, gm, pad, "drift", 4, sig, rng)
    assert np.allclose(d[0, :, Fm.LEFT], [1, 2, 3, 4]) and np.allclose(d[1, 2, Fm.LEFT], 4) and tch[0].all()
    assert np.allclose(d[..., Fm.SESSION], 0.5) and np.allclose(d[..., Fm.STD], 0)
    s, tch = Fm.gas_fault(np.random.default_rng(1).normal(size=(2, 4, 6)).astype(np.float32), gm, pad, "stuck", 0, sig, rng)
    assert np.allclose(s[0, 1:, :5], s[0, 0, :5]) and not tch[:, 0].any()
    dis, _ = Fm.gas_fault(g, gm, pad, "disagreement", 2, sig, rng)
    assert np.allclose(dis[0, :, Fm.ABSDIFF], 2)

    img = (torch.rand(3, 224, 224) - 0.45) / 0.25
    for mod, kinds in Fm.IMAGE_FAULTS.items():
        for kind in kinds:
            out = Fm.image_fault(img, mod, kind, 2, np.random.default_rng(0))
            assert out.shape == img.shape and torch.isfinite(out).all() and not torch.allclose(out, img)

    E_tr = [rng.normal(0, 1, (300, 8))]; y = rng.integers(0, 2, 300)
    det = Fm.ModalityDetector().fit(E_tr, y)
    assert det.score([rng.normal(5, 1, (20, 8))]).min() > np.percentile(det.score(E_tr), 99)
    comb = Fm.RankCombiner().fit(np.arange(10.0), np.arange(10.0))
    assert comb.score([100.0], [100.0])[0] == 1.0 and comb.score([-1.0], [-1.0])[0] == 0.0
    assert abs(Fm.recovery(0.5, 0.7, 0.9) - 0.5) < 1e-12 and np.isnan(Fm.recovery(0.8, 0.8, 0.8))
    assert np.isnan(Fm.recovery(0.79, 0.49, 0.78))


def test_fault_experiment(synthetic):
    from trimodal.reliability import faults as Fm
    from trimodal.reliability import embeddings as E
    paths, loaders = synthetic
    models = []
    for s in (0, 1):
        torch.manual_seed(s); models.append(TrimodalModel("full", pretrained=False).eval())
    ds = loaders["datasets"]["test"]
    parts = [E.extract_split(m, loaders["test"]) for m in models]
    T = parts[0]["pad_mask"].shape[1]
    base = {"emb_rgb": np.stack([p["emb_rgb"] for p in parts]), "emb_ir": np.stack([p["emb_ir"] for p in parts]),
            "gas_seq": parts[0]["gas_seq"], "rgb_avail": parts[0]["rgb_avail"], "ir_avail": parts[0]["ir_avail"],
            "gas_mask": parts[0]["gas_mask"], "pad_mask": parts[0]["pad_mask"],
            "day_idx": np.array([[d["day_idx"] for d in t["days"]] + [0] * (T - len(t["days"])) for t in ds.trajectories])}
    valid = ~base["pad_mask"]; y = np.repeat(parts[0]["label"][:, None], T, 1)
    dets = {}
    for k, key, av in (("rgb", "emb_rgb", base["rgb_avail"]), ("ir", "emb_ir", base["ir_avail"]), ("gas", "emb_gas", base["gas_mask"])):
        msk = valid & (np.asarray(av) > 0)
        dets[k] = Fm.ModalityDetector().fit([p[key][msk] for p in parts], y[msk])
    comb = Fm.RankCombiner().fit(np.arange(10.0), np.arange(10.0))
    exp = Fm.FaultExperiment(models, base, dets, comb, {"rgb": 1e9, "ir": 1e9, "gas": 2.0}, "cpu")
    clean = exp.run()
    ref = np.mean([torch.softmax(torch.tensor(p["cls_logits"]), -1)[:, 1].numpy() for p in parts], axis=0)
    assert np.allclose(clean["probs"]["none"], ref, atol=1e-5) and np.allclose(clean["probs"]["oracle"], ref, atol=1e-5)
    g, touched = Fm.gas_fault(base["gas_seq"], base["gas_mask"], base["pad_mask"], "drift", 8, np.ones(6), np.random.default_rng(0))
    res = exp.run(gas_seq=g, faulty="gas", touched=touched)
    assert not np.allclose(res["probs"]["none"], res["probs"]["oracle"])
    assert np.isnan(res["scores"]["gas"][~valid]).all()
    emb = Fm.faulty_image_embeddings(models, ds, "rgb", "occlusion", 2, np.random.default_rng(0), T, "cpu")
    assert emb.shape == base["emb_rgb"].shape and not np.allclose(emb[:, valid], base["emb_rgb"][:, valid])
    res2 = exp.run(emb_rgb=emb, faulty="rgb", touched=valid)
    assert set(res2["probs"]) == {"none", "auto", "oracle"} and res2["abstain_days"].shape == valid.shape


def test_gaslogs(tmp_path):
    from trimodal.reliability import gaslogs as G
    import pandas as pd
    line = lambda adc, rs, ppm: f"ADC: {adc} | Rs: {rs:.2f} kΩ | Rs/R0: {rs / 69.5:.2f} | Methane: {ppm:.2f} ppm"
    days = [(60, 160.5, 15.2, 50, 194.6, 14.1), (40, 245.75, 12.9, 30, 331.0, 11.5)]
    text = []
    for i, (a1, r1, p1, a2, r2, p2) in enumerate(days, 1):
        text += [f"Day {i}", "case 1", "R", line(a1, r1, p1), line(a1, r1, p1), "", "L", line(a2, r2, p2), ""]
    text += ["Day 3", "case 1", "-null-", ""]
    (tmp_path / "Banana.txt").write_text("\n".join(text), encoding="utf-8")
    r = G.load_logs(tmp_path, ["Banana"])
    assert len(r) == 6 and set(r.side) == {"L", "R"} and r.log_day.max() == 2
    s = G.session_table(r)
    man = pd.DataFrame({"fruit": ["Banana"] * 2, "actual_date": [1, 2], "label": ["not_spoiled", "spoiled"],
                        "days_until_spoilage": [1, 0], "methane_morning_left": [14.1, 11.5],
                        "methane_morning_right": [15.2, 12.9], "methane_afternoon_left": [np.nan] * 2,
                        "methane_afternoon_right": [np.nan] * 2, "methane_evening_left": [np.nan] * 2,
                        "methane_evening_right": [np.nan] * 2})
    a = G.align(s, man)
    assert a.log_day.tolist() == [1, 2]
    d = G.day_features(s, a)
    assert d.spoiled.tolist() == [0, 1] and d.log_rs.iloc[1] > d.log_rs.iloc[0]
    assert G.auc_by_fruit(d, {"log Rs": "log_rs"}).loc["Banana", "log Rs"] == 1.0
