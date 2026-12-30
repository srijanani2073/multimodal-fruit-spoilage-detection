"""Open-set (semester 4) checks on small synthetic features.

    pytest -q tests/test_openset.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trimodal.openset import loco as L  # noqa: E402


def _toy(sep=3.0, seed=0):
    rng = np.random.default_rng(seed)
    rows, X = [], []
    centres = {}
    for f in ("A", "B", "C"):
        for lab, days in (("not_spoiled", range(1, 7)), ("spoiled", range(7, 11))):
            c = f"{f}/{lab}"
            centres[c] = rng.normal(size=32) * sep
            for d in days:
                for i in range(5):
                    rows.append({"fruit": f, "label": lab, "cls": c, "date": f"2025{d:04d}", "day": d})
                    X.append(centres[c] + rng.normal(size=32))
    return np.array(X, dtype=np.float32), pd.DataFrame(rows)


def test_day_folds_group_days():
    X, t = _toy()
    rows = np.flatnonzero(t["cls"] != "A/spoiled")
    fold = L.day_folds(t, rows, 5, seed=0)
    tt = t.iloc[rows].assign(fold=fold)
    assert (tt.groupby(["cls", "date"])["fold"].nunique() == 1).all()
    assert set(fold) == set(range(5))


def test_metrics_match_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=300), rng.normal(0.7, size=120)
    y = np.r_[np.zeros(300), np.ones(120)]
    assert L.auroc(a, b) == pytest.approx(roc_auc_score(y, np.r_[a, b]))
    assert L.aupr(a, b) == pytest.approx(average_precision_score(y, np.r_[a, b]))
    assert L.fpr95(a, b) == pytest.approx((a >= np.quantile(b, 0.05)).mean())


def test_round_separates_a_distinct_class():
    X, t = _toy(sep=3.0)
    df = L.run_round(X, t, "B/spoiled", k=3, seed=0)
    assert len(df) == len(t) and set(df["row"]) == set(range(len(t)))
    assert (df.loc[df["role"] == "id", "fold"] >= 0).all()
    assert df[list(L.FITTED)].notna().all().all()
    res = L.evaluate(df, t, "B/spoiled", L.FITTED).set_index("method")
    assert (res.loc[["knn", "mahalanobis", "class_gauss"], "auroc"] > 0.95).all()
    same = L.evaluate(df, t, "B/spoiled", L.FITTED, view="same", level="day")
    assert (same["n_id"] == 6).all() and (same["n_ood"] == 4).all()


def test_round_is_chance_without_signal():
    rng = np.random.default_rng(0)
    _, t = _toy()
    X = rng.normal(size=(len(t), 32)).astype(np.float32)
    df = L.run_round(X, t, "C/spoiled", k=3, seed=0)
    res = L.evaluate(df, t, "C/spoiled", L.FITTED)
    assert res["auroc"].between(0.3, 0.7).all()


def test_cluster_bootstrap_brackets_estimate():
    X, t = _toy(sep=0.4)
    df = L.run_round(X, t, "A/spoiled", k=3, seed=0)
    tt = t.iloc[df["row"].to_numpy()].reset_index(drop=True)
    o = (df["role"] == "ood").to_numpy()
    v = df["knn"].to_numpy()
    day = (tt["cls"] + "|" + tt["date"]).to_numpy()
    ci = L.cluster_bootstrap(v[~o], v[o], day[~o], day[o], n_boot=300)
    est = L.auroc(v[~o], v[o])
    assert ci["auroc_lo"] <= est <= ci["auroc_hi"]


def test_late_day_control():
    X, t = _toy()
    late = L.late_days(t, "A/not_spoiled", 2)
    assert sorted(t.loc[late, "day"].unique()) == [5, 6] and set(t.loc[late, "cls"]) == {"A/not_spoiled"}
    drop = (t["cls"] == "A/spoiled").to_numpy()
    df = L.run_masked(X, t, late, drop=drop, k=3, seed=0)
    assert set(df["row"]).isdisjoint(np.flatnonzero(drop))
    assert (df["role"] == "ood").sum() == late.sum()
    same = L.evaluate(df, t, "A/late_fresh", L.FITTED, view="same", level="day")
    assert (same["n_id"] == 4).all() and (same["n_ood"] == 2).all()


def test_run_round_equals_masked():
    X, t = _toy()
    a = L.run_round(X, t, "C/spoiled", k=3, seed=2)
    b = L.run_masked(X, t, (t["cls"] == "C/spoiled").to_numpy(), k=3, seed=2)
    pd.testing.assert_frame_equal(a, b)


def test_drift_curve():
    X, t = _toy(sep=3.0)
    c = L.drift_curve(X, t, "B")
    assert len(c) == 10 and list(c["day"]) == list(range(1, 11))
    assert c.loc[c["label"] == "spoiled", "dist"].mean() > c.loc[c["label"] == "not_spoiled", "dist"].mean()


def _toy_shift(seed=0, spoil=2.0, age=0.3, d=48):
    rng = np.random.default_rng(seed)
    S = rng.normal(size=d)
    S /= np.linalg.norm(S)
    A = rng.normal(size=d)
    A -= A @ S * S
    A /= np.linalg.norm(A)
    rows, X = [], []
    for f in "ABCDE":
        base = rng.normal(size=d) * 3
        for day in range(1, 13):
            lab = "spoiled" if day > 8 else "not_spoiled"
            for _ in range(6):
                rows.append({"fruit": f, "label": lab, "cls": f"{f}/{lab}", "date": f"d{day:02d}", "day": day})
                X.append(base + age * day * A + (spoil if lab == "spoiled" else 0) * S + rng.normal(size=d))
    text = {"feats": np.stack([s * S for _ in "ABCDE" for s in (-1, 1)]),
            "fruit": np.array([f for f in "ABCDE" for _ in (0, 1)]),
            "state": np.array([st for _ in "ABCDE" for st in ("fresh", "spoiled")])}
    return np.array(X, dtype=np.float32), pd.DataFrame(rows), text


def test_transfer_detects_unseen_shift_and_discounts_ageing():
    from functools import partial
    from trimodal.openset import transfer as T
    X, t, text = _toy_shift()
    scorer = partial(T.transfer_scorer, text=text)
    df = L.run_masked(X, t, (t["cls"] == "C/spoiled").to_numpy(), k=3, seed=0, scorer=scorer)
    methods = list(T.METHODS_IMG) + list(T.METHODS_TEXT)
    assert set(methods) <= set(df.columns)
    same = L.evaluate(df, t, "C/spoiled", methods, view="same").set_index("method")["auroc"]
    assert (same > 0.8).all()
    late = L.late_days(t, "C/not_spoiled", 3)
    ctrl = L.run_masked(X, t, late, drop=(t["cls"] == "C/spoiled").to_numpy(), k=3, seed=0, scorer=scorer)
    tm = L.evaluate(ctrl, t, "C/late", methods, view="same").set_index("method")["auroc"]
    assert tm["shift_img_perp"] < tm["shift_img"]
    fruit_c = (t["fruit"].to_numpy()[df["row"].to_numpy()] == "C")
    assert df.loc[fruit_c, methods].notna().all().all()


def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    days_i, days_o = np.repeat(np.arange(10), 5), np.repeat(np.arange(4), 5)
    a_i, a_o = rng.normal(size=50), rng.normal(2, size=20)
    b_i, b_o = rng.normal(size=50), rng.normal(0.2, size=20)
    r = L.paired_bootstrap(a_i, a_o, b_i, b_o, days_i, days_o, n_boot=300)
    assert r["delta"] > 0 and r["delta_lo"] <= r["delta"] <= r["delta_hi"] and r["p_le_0"] < 0.05


def test_trajectory_scorer_flags_departure_from_trend():
    from trimodal.openset import trajectory as J
    X, t, _ = _toy_shift(spoil=3.0, age=0.4)
    df = L.run_masked(X, t, (t["cls"] == "B/spoiled").to_numpy(), k=3, seed=0, scorer=J.trajectory_scorer)
    same = L.evaluate(df, t, "B/spoiled", ["traj_resid"], view="same")
    assert same["auroc"].iloc[0] > 0.8


def test_fuse_standardises_per_produce():
    from trimodal.openset import trajectory as J
    X, t = _toy(sep=2.0)
    df = L.run_round(X, t, "A/spoiled", k=3, seed=0)
    one = J.fuse({"a": df}, t, [("a", "knn")])
    fr = t["fruit"].to_numpy()[df["row"].to_numpy()]
    idm = (df["role"] == "id").to_numpy()
    for f in "BC":
        v = one[(fr == f) & idm]
        assert abs(v.mean()) < 1e-9 and abs(v.std() - 1) < 1e-6
    two = J.fuse({"a": df, "b": df}, t, [("a", "knn"), ("b", "knn")])
    assert np.allclose(one, two)


def test_shift_similarity_is_cosine_matrix():
    from trimodal.openset import trajectory as J
    X, t, _ = _toy_shift(spoil=4.0)
    M = J.shift_similarity(X, t)
    assert list(M.index) == list("ABCDE") and np.allclose(np.diag(M), 1)
    assert np.allclose(M, M.T) and (M.to_numpy() > 0.3).all()


def test_supervised_phase1_task():
    from trimodal.openset import supervised as S
    X, t = _toy(sep=3.0)
    split = {d: s for d, s in zip(range(1, 11), ["train"] * 2 + ["val"] + ["test"] + ["train"] * 3 + ["val", "test", "train"])}
    t = t.assign(split=t["day"].map(split), days_until=np.clip(6 - t["day"], 0, None).astype(float))
    r = S.classify(X, t)
    m = S.class_metrics(r["days"], r["threshold"])
    assert m["n_days"] == 6 and m["n_traj"] == 6 and m["day_auc"] > 0.9
    g = S.regress(X, t)
    rm = S.reg_metrics(g["days"])
    assert rm["n_days"] == 6 and np.isfinite(rm["day_mae"])
    lo, hi = S.bootstrap_day_auc(r["days"], n_boot=200)
    assert lo <= m["day_auc"] <= hi + 1e-9


def test_external_tables(tmp_path):
    from PIL import Image
    from trimodal.openset import external as E

    def img(p):
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (20, 20)).save(p)
    for f in ("Apple", "Banana"):
        for st in ("Fresh", "Rotten", "Formalin-mixed"):
            for k in range(4):
                img(tmp_path / "fruitvision" / "Fruits Original" / f / st / f"{k}.jpg")
    for d in (1, 2):
        for mat, cond in (("MATURED", "HEALTHY"), ("MATURED", "30CM DROP"), ("IMMATURE", "CHILLING INJURED")):
            for k in range(3):
                img(tmp_path / "guava" / "DIGITAL PHOTOS" / f"DAY {d}" / mat / cond / f"{k}.jpg")
    for k in range(2):
        img(tmp_path / "guava" / "DIGITAL PHOTOS" / "DISEASED" / f"{k}.jpg")
    fv = E.fruitvision_table(tmp_path, max_per_class=3)
    assert set(fv["cls"]) == {"Apple/not_spoiled", "Apple/spoiled", "Banana/not_spoiled", "Banana/spoiled"}
    assert (fv.groupby("cls").size() == 3).all() and fv["date"].is_unique
    gv = E.guava_table(tmp_path, max_per_class=None)
    assert set(gv["cls"]) == {"Guava/healthy", "Guava/drop_30cm", "Guava/chilling_injury", "Guava/diseased"}
    assert set(gv.loc[gv["condition"] == "healthy", "label"]) == {"not_spoiled"}
    assert (tmp_path / gv["path"].iloc[0]).is_file()
    assert E.fruitvision_table(tmp_path / "missing").empty


def test_prompts_for_new_produce():
    from trimodal.openset import features as F
    p = F.prompts(["Apple", "Indian_Gooseberry"])
    assert set(p["fruit"]) == {"Apple", "Indian_Gooseberry"}
    assert p["prompt"].str.contains("apple").any() and p["prompt"].str.contains("Indian gooseberry").any()
    assert len(F.prompts()) == 6 * 2 * 3 * len(F.TEMPLATES)


def test_ood_tables_and_rates(tmp_path):
    from PIL import Image
    from trimodal.openset import ood as O

    def img(p):
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (20, 20)).save(p)
    for pr in ("Apple", "Mushroom"):
        for k in range(3):
            img(tmp_path / "organic" / pr / "RGB" / f"Organic- {pr}- RGB" / f"{k}.jpg")
            img(tmp_path / "organic" / pr / "Thermal" / f"Organic- {pr}- Thermal" / f"{k}.jpg")
    for c in ("Banana", "Tomato 1", "Kiwi"):
        for k in range(4):
            img(tmp_path / "fruits360" / "fruits-360" / "Test" / c / f"{k}.jpg")
    org = O.organic_table(tmp_path, max_per_class=None)
    assert len(org) == 6 and not org["path"].str.contains("Thermal").any()
    f360 = O.fruits360_table(tmp_path, max_per_group=None)
    assert (f360.groupby("cls").size() == pd.Series({"fruits360_other": 4, "fruits360_tr6": 8})).all()
    X, t = _toy()
    s = O.day_sample(t, 2)
    assert (s.groupby(["cls", "date"]).size() == 2).all() and s.index.isin(t.index).all()
    r = O.acceptance_rates(np.arange(100.0), np.arange(100.0), {"far": np.full(10, 500.0)})
    assert r["detect_far"] == 1.0 and r["false_alarm"] == pytest.approx(0.04, abs=0.02)


def test_phase1_scores_on_images(tmp_path):
    import torch
    from PIL import Image
    from trimodal.model import TrimodalModel
    from trimodal.openset import ood as O
    ck = tmp_path / "seed_0" / "model_state.pt"
    ck.parent.mkdir()
    torch.save(TrimodalModel("full", pretrained=False).state_dict(), ck)
    paths = []
    for k in range(3):
        p = tmp_path / f"{k}.jpg"
        Image.new("RGB", (40, 40), (k * 60, 100, 50)).save(p)
        paths.append(str(p))
    sc = O.phase1_scores({0: ck}, paths, "cpu", mc_passes=2)
    assert set(sc) == {"msp", "energy", "mc_entropy"}
    assert all(len(v) == 3 and np.isfinite(v).all() for v in sc.values())
