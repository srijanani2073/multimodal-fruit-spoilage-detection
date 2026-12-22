"""Raw methane-sensor logs: parsing, alignment with the manifest, and day-level signal checks."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SESSION_OF_CASE = {1: "morning", 2: "afternoon", 3: "evening"}
_DAY = re.compile(r"(?i)^day\s*\d+")
_CASE = re.compile(r"(?i)^case\s*(\d+)")
_READING = re.compile(r"ADC:\s*(\d+)\s*\|\s*Rs:\s*([\d.]+).*?Rs/R0:\s*([\d.]+).*?Methane:\s*([\d.]+)")


def parse_log(path, fruit):
    rows, day, case, side = [], 0, None, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if _DAY.match(s):
            day, case, side = day + 1, None, None
            continue
        m = _CASE.match(s)
        if m:
            case, side = int(m.group(1)), None
            continue
        if s in ("L", "R"):
            side = s
            continue
        m = _READING.search(s)
        if m and case is not None and side is not None:
            rows.append({"fruit": fruit, "log_day": day, "case": case, "session": SESSION_OF_CASE.get(case), "side": side,
                         "adc": int(m.group(1)), "rs_kohm": float(m.group(2)), "rs_r0": float(m.group(3)),
                         "ppm": float(m.group(4))})
    return pd.DataFrame(rows)


def load_logs(log_dir, fruits):
    return pd.concat([parse_log(Path(log_dir) / f"{f}.txt", f) for f in fruits], ignore_index=True)


def session_table(readings):
    r = readings.assign(log_rs=np.log(readings.rs_kohm))
    g = r.groupby(["fruit", "log_day", "case", "session", "side"])
    return g.agg(n=("adc", "size"), ppm=("ppm", "mean"), log_rs=("log_rs", "median"), adc_sd=("adc", "std"),
                 adc_first=("adc", "first"), adc_last=("adc", "last")).reset_index()


def align(sessions, manifest, tol=0.05):
    """Match every manifest day to the log day whose per-session left/right ppm agree within tol."""
    side_col = {"L": "left", "R": "right"}
    rows = []
    for fruit, man in manifest.groupby("fruit"):
        s = sessions[sessions.fruit == fruit]
        logs = {d: {(r.session, side_col[r.side]): r.ppm for r in g.itertuples()} for d, g in s.groupby("log_day")}
        for _, row in man.sort_values("actual_date").iterrows():
            best = None
            for d, vals in logs.items():
                diffs = [abs(row[f"methane_{ses}_{lr}"] - v) for (ses, lr), v in vals.items()
                         if pd.notna(row.get(f"methane_{ses}_{lr}"))]
                if diffs and (best is None or max(diffs) < best[0]):
                    best = (max(diffs), d, len(diffs))
            rows.append({"fruit": fruit, "actual_date": row["actual_date"], "label": row["label"],
                         "days_until_spoilage": row["days_until_spoilage"],
                         "log_day": best[1] if best and best[0] < tol else np.nan,
                         "max_abs_diff_ppm": best[0] if best else np.nan, "sessions_compared": best[2] if best else 0})
    return pd.DataFrame(rows)


def spread(sessions):
    """Spread of log Rs across sessions of the same day versus across days, averaged over the two sensors."""
    rows = []
    for (fruit, side), g in sessions.groupby(["fruit", "side"]):
        rows.append({"fruit": fruit, "side": side,
                     "within_day_sd": float(np.sqrt(g.groupby("log_day").log_rs.var().mean())),
                     "between_day_sd": float(g.groupby("log_day").log_rs.mean().std())})
    return pd.DataFrame(rows).groupby("fruit")[["within_day_sd", "between_day_sd"]].mean()


def day_features(sessions, alignment):
    s = sessions.copy()
    s["log_rs_session_z"] = s.groupby(["fruit", "case", "side"]).log_rs.transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else x * 0)
    d = s.pivot_table(index=["fruit", "log_day"], columns="side", values="log_rs").rename(columns={"L": "log_rs_L", "R": "log_rs_R"})
    d["log_rs"] = d[["log_rs_L", "log_rs_R"]].mean(axis=1)
    d["abs_log_rs_L_minus_R"] = (d.log_rs_L - d.log_rs_R).abs()
    d["ppm"] = s.groupby(["fruit", "log_day"]).ppm.mean()
    d["log_rs_session_z"] = s.groupby(["fruit", "log_day"]).log_rs_session_z.mean()
    d = d.reset_index().merge(alignment.dropna(subset=["log_day"]), on=["fruit", "log_day"])
    d["spoiled"] = (d.label == "spoiled").astype(int)
    return d.sort_values(["fruit", "actual_date"]).reset_index(drop=True)


def auc_by_fruit(days, features):
    rows = []
    for fruit, g in days.groupby("fruit"):
        row = {"fruit": fruit, "days": len(g), "spoiled days": int(g.spoiled.sum())}
        for name, col in features.items():
            row[name] = roc_auc_score(g.spoiled, g[col]) if 0 < g.spoiled.sum() < len(g) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("fruit")


def pooled_auc(days, col, n_boot=5000, seed=0):
    """AUC pooled over produce after z-scoring the feature within each produce, with a day-level bootstrap interval."""
    z = days.groupby("fruit")[col].transform(lambda x: (x - x.mean()) / x.std() if x.std() > 0 else x * 0).to_numpy()
    y = days.spoiled.to_numpy()
    rng, boots = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boots.append(roc_auc_score(y[i], z[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"AUC": float(roc_auc_score(y, z)), "ci_low": float(lo), "ci_high": float(hi)}
