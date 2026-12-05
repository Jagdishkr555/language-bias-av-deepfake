"""Mitigation analysis: can simple, training-free fixes remove the Hindi bias?

Every method is calibrated on half of the YouTube sources (stratified by language)
and evaluated on the other half; this is repeated over N_SPLITS random splits.
Higher score = more likely fake for all detectors.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(sys.argv[1])            # Research Paper/results
OUT = ROOT / "mitigation"
OUT.mkdir(exist_ok=True)
N_SPLITS = 500
TARGET = 0.95                       # threshold = 95th percentile of calibration reals
rng = np.random.default_rng(1247)
LANGS = ["english", "hindi"]


def split_sources(df):
    """Random half of the sources per language -> boolean mask of calibration rows."""
    cal = set()
    for lang in LANGS:
        src = df.loc[df.language == lang, "source"].unique()
        cal.update(rng.choice(src, size=len(src) // 2, replace=False))
    return df.source.isin(cal).to_numpy()


def thresholds(cal_real, col, method):
    """Return {language: threshold} for one calibration set."""
    if method == "english":
        t = cal_real.loc[cal_real.language == "english", col].quantile(TARGET)
        return {l: t for l in LANGS}
    if method == "pooled":
        t = cal_real[col].quantile(TARGET)
        return {l: t for l in LANGS}
    if method == "per_language":
        return {l: cal_real.loc[cal_real.language == l, col].quantile(TARGET) for l in LANGS}
    raise ValueError(method)


def summarise(rows, keys):
    d = pd.DataFrame(rows)
    vals = [c for c in d.columns if c not in keys]
    g = d.groupby(keys, sort=False)[vals]
    mean = g.mean().round(3)
    lo = g.quantile(0.025).round(3)
    hi = g.quantile(0.975).round(3)
    out = mean.copy().astype(object)
    for c in vals:
        out[c] = [f"{m:.3f} [{a:.3f}, {b:.3f}]" for m, a, b in zip(mean[c], lo[c], hi[c])]
    return out.reset_index(), mean.reset_index()


# ---------------------------------------------------------------- 1. MAVOS real videos
mav = pd.read_csv(ROOT / "avh_mavos" / "avh_mavos_scored.csv")
crop = pd.read_csv(ROOT / "mavos" / "mavos_crop_log.csv")
crop["name"] = crop.video_path.str.replace("/", "__").str[:-4]
mav = mav.merge(crop[["name", "src_width", "src_height", "brightness"]], on="name", how="left")
mav["log_px"] = np.log(mav.src_width * mav.src_height)
mav["portrait"] = (mav.src_height > mav.src_width).astype(float)
mav["log_mouth"] = np.log(mav.mouth_width_src_px.clip(lower=1))
COV = ["log_px", "portrait", "brightness", "log_mouth"]
print("MAVOS rows with covariates:", mav[COV].notna().all(axis=1).sum(), "of", len(mav))
mav = mav.dropna(subset=COV).reset_index(drop=True)

SCORES = {"nf_sparsity": "NormFake sparsity", "nf_magnitude": "NormFake magnitude", "avh": "AVH-Align"}


def covariate_adjust(cal, ev, col):
    """Language-blind fix: regress the score on video-quality covariates using
    calibration reals of BOTH languages, keep the residual."""
    X = np.column_stack([np.ones(len(cal)), cal[COV].to_numpy()])
    beta, *_ = np.linalg.lstsq(X, cal[col].to_numpy(), rcond=None)
    fit = lambda d: d[col].to_numpy() - np.column_stack([np.ones(len(d)), d[COV].to_numpy()]) @ beta
    return fit(cal), fit(ev)


rows = []
for _ in range(N_SPLITS):
    m = split_sources(mav)
    cal, ev = mav[m].copy(), mav[~m].copy()
    for col, name in SCORES.items():
        for method in ["english", "pooled", "per_language", "covariates_pooled"]:
            if method == "covariates_pooled":
                cal["_s"], ev["_s"] = covariate_adjust(cal, ev, col)
                t = thresholds(cal, "_s", "pooled")
                s = ev["_s"]
            else:
                t = thresholds(cal, col, method)
                s = ev[col]
            fpr = {l: (s[ev.language == l] > t[l]).mean() for l in LANGS}
            rows.append({"score": name, "method": method,
                         "FPR_english": fpr["english"], "FPR_hindi": fpr["hindi"],
                         "FPR_hindi_minus_english": fpr["hindi"] - fpr["english"]})
mav_tab, mav_mean = summarise(rows, ["score", "method"])
mav_tab.to_csv(OUT / "mitigation_mavos_fpr.csv", index=False)
print("\n=== MAVOS real videos: false-alarm rate (target 5%) ===")
print(mav_tab.to_string(index=False))

# How much of the Hindi effect do covariates explain? (all data, OLS on z-scored score)
print("\n=== Hindi effect on z-scored score, with and without video-quality covariates ===")
for col, name in SCORES.items():
    z = (mav[col] - mav[col].mean()) / mav[col].std()
    hindi = (mav.language == "hindi").astype(float).to_numpy()
    for label, X in [("raw", np.column_stack([np.ones(len(mav)), hindi])),
                     ("+covariates", np.column_stack([np.ones(len(mav)), hindi, mav[COV].to_numpy()]))]:
        b, *_ = np.linalg.lstsq(X, z.to_numpy(), rcond=None)
        print(f"  {name:20s} {label:12s} Hindi effect = {b[1]:+.2f} SD")

# ---------------------------------------------------------------- 2. Generated fakes
fk = pd.read_csv(ROOT / "avh_fakes" / "avh_fakes_scored.csv")


def long_form(g):
    parts = []
    for kind in ["real", "fake"]:
        d = g[["pair", "language", "source"]].copy()
        d["kind"] = kind
        for col in SCORES:
            d[col] = g[f"{col}_{kind}"].to_numpy()
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def add_combo(cal_real, d):
    """Language-blind combination: sum of sparsity and magnitude z-scores
    (z from pooled calibration reals)."""
    z = 0
    for col in ["nf_sparsity", "nf_magnitude"]:
        z = z + (d[col] - cal_real[col].mean()) / cal_real[col].std()
    return z


rows, auc_rows = [], []
for gen, g in fk.groupby("generator"):
    lf = long_form(g)
    for _ in range(N_SPLITS):
        m = split_sources(lf)
        cal, ev = lf[m].copy(), lf[~m].copy()
        cal_real = cal[cal.kind == "real"].copy()
        cal["combo"] = add_combo(cal_real, cal)
        ev["combo"] = add_combo(cal_real, ev)
        cal_real["combo"] = cal.loc[cal.kind == "real", "combo"]
        y = (ev.kind == "fake").to_numpy()
        for col, name in {**SCORES, "combo": "NormFake sparsity+magnitude"}.items():
            # pooled AUC: one ranking over EN+HI mixed, raw vs per-language standardised
            zl = ev[col].copy()
            for l in LANGS:
                r = cal_real.loc[cal_real.language == l, col]
                zl[ev.language == l] = (ev.loc[ev.language == l, col] - r.mean()) / r.std()
            auc_rows.append({"generator": gen, "score": name,
                             "AUC_pooled_raw": roc_auc_score(y, ev[col]),
                             "AUC_pooled_per_language_norm": roc_auc_score(y, zl),
                             **{f"AUC_{l}": roc_auc_score(y[ev.language == l], ev.loc[ev.language == l, col])
                                for l in LANGS}})
            for method in ["english", "pooled", "per_language"]:
                t = thresholds(cal_real, col, method)
                r = {"generator": gen, "score": name, "method": method}
                for l in LANGS:
                    e = ev[ev.language == l]
                    r[f"FPR_{l}"] = (e.loc[e.kind == "real", col] > t[l]).mean()
                    r[f"TPR_{l}"] = (e.loc[e.kind == "fake", col] > t[l]).mean()
                r["FPR_gap_hi_minus_en"] = r["FPR_hindi"] - r["FPR_english"]
                r["TPR_gap_en_minus_hi"] = r["TPR_english"] - r["TPR_hindi"]
                rows.append(r)

fk_tab, fk_mean = summarise(rows, ["generator", "score", "method"])
fk_tab.to_csv(OUT / "mitigation_fakes_thresholds.csv", index=False)
auc_tab, auc_mean = summarise(auc_rows, ["generator", "score"])
auc_tab.to_csv(OUT / "mitigation_fakes_auc.csv", index=False)
print("\n=== Generated fakes: rates at 5% false-alarm target ===")
print(fk_mean.to_string(index=False))
print("\n=== Generated fakes: AUC (pooled = EN+HI ranked together) ===")
print(auc_tab.to_string(index=False))
