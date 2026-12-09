"""Paper 1, REHAB24-6 analysis (plan docs/analysis_plan.md v0.3).

Sources per camera-repetition: MP-2D (pixels), MP-3D (world), mocap-2D (projected), mocap-3D.
Outputs (results/paper1/):
  reps_rehab24.csv            one row per repetition x camera (all angle scalars, errors, RQ3 features)
  rq1_rq2_agreement.csv       bias/MAE/RMSE/LoA/ICC by exercise x angle x view x space (+ bootstrap CIs)
  rq2b_decomposition.csv      total / projection / detection error by exercise x view
  rq1_baseline.csv            LOPO mean-peak baseline vs MediaPipe
  rq3_flag.csv                visibility flag (LOPO logistic) vs baselines
  lighting_crosstab.csv
Usage: python src/paper1/analyze_rehab24.py [--model full] [--lag primary|optimal] [--unfiltered] [--exclude-extra]
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from angles import MP, MOCAP, joint_angles, fill_gaps, lowpass  # noqa: E402

D = ROOT / "data" / "rehab24-6"
CAMFILE = {"c17": "Camera17-30fps", "c18": "Camera18-30fps-transposed"}
VIEW = {("c17", "front"): "frontal", ("c18", "front"): "side",
        ("c17", "half-profile"): "half-profile", ("c18", "half-profile"): "half-profile"}
EX_ANGLES = {4: ["hip_abd", "hip_flex"], 5: ["knee_flex", "hip_flex"], 6: ["knee_flex", "hip_flex"]}
PRIMARY = {4: "hip_abd", 5: "knee_flex", 6: "knee_flex"}
ANG_LM = {"knee_flex": ["hip", "knee", "ankle"], "hip_flex": ["shoulder", "hip", "knee"], "hip_abd": ["hip", "knee"]}
RNG = np.random.default_rng(20261110)
NBOOT = 10_000


def side_of(ex, subtype):
    s = str(subtype)
    if ex == 6:
        return "both"
    return "L" if "left" in s else "R"


def series(P, idx, side, ang, filt=True):
    """Per-frame angle for side 'L'/'R'/'both' (both = mean of L and R)."""
    sides = ["L", "R"] if side == "both" else [side]
    vals = np.mean([joint_angles(P, idx, s)[ang] for s in sides], axis=0)
    vals = fill_gaps(vals)
    return lowpass(vals) if filt else vals


def xcorr_lag(a, b, maxlag=10):
    best, br = 0, -np.inf
    for lag in range(-maxlag, maxlag + 1):
        x, y = (a[lag:], b[:len(b) - lag]) if lag >= 0 else (a[:lag], b[-lag:])
        n = min(len(x), len(y)); x, y = x[:n], y[:n]
        m = ~np.isnan(x) & ~np.isnan(y)
        if m.sum() < 30:
            continue
        r = np.corrcoef(x[m], y[m])[0, 1]
        if r > br:
            best, br = lag, r
    return best, br


def shift(x, lag):
    """Return x aligned so that x_shifted[t] = x[t + lag] (NaN padded)."""
    y = np.full_like(x, np.nan)
    if lag >= 0:
        y[:len(x) - lag] = x[lag:]
    else:
        y[-lag:] = x[:lag]
    return y


def build(model, lag_mode, filt):
    seg = pd.read_csv(D / "raw" / "Segmentation.csv", sep=";")
    seg = seg[seg.exercise_id.isin([4, 5, 6])]
    rows, lags = [], []
    for (ex, vid), g in seg.groupby(["exercise_id", "video_id"]):
        m3_all = np.load(D / "3d_joints" / f"Ex{ex}" / f"{vid}-30fps.npy")[..., :3]
        for cam, fn in CAMFILE.items():
            base = ROOT / "results" / "paper1" / ("rtmpose" if model == "rtmpose" else f"mediapipe/{model}")   # rtmpose: second-estimator check (2D only)
            f = base / f"Ex{ex}" / f"{vid}-{fn}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            img, world = z["img"], z["world"]
            T = len(img)
            m2 = np.load(D / "2d_joints" / f"Ex{ex}" / f"{vid}-{cam}-30fps.npy")[:T]
            m3 = m3_all[:T]
            vis = img[..., 3]
            # recording-level lag (MP-2D vs mocap-2D knee flexion, both legs), sensitivity only
            lag, r = xcorr_lag(series(img[..., :2], MP, "both", "knee_flex"), series(m2, MOCAP, "both", "knee_flex"))
            lags.append(dict(ex=ex, video=vid, cam=cam, lag=lag, r=r))
            use_lag = lag if lag_mode == "optimal" else 0
            for side in sorted({side_of(ex, s) for s in g.exercise_subtype}):
                S = {}
                for ang in EX_ANGLES[ex]:
                    S[(ang, "mp2d")] = shift(series(img[..., :2], MP, side, ang, filt), use_lag)
                    S[(ang, "mp3d")] = shift(series(world, MP, side, ang, filt), use_lag)
                    S[(ang, "mocap2d")] = series(m2, MOCAP, side, ang, filt)
                    S[(ang, "mocap3d")] = series(m3, MOCAP, side, ang, filt)
                for _, rp in g[g.exercise_subtype.map(lambda s: side_of(ex, s)) == side].iterrows():
                    a, b = int(rp.first_frame), min(int(rp.last_frame) + 1, T)
                    if b - a < 5:
                        continue
                    row = dict(ex=ex, video=vid, person=int(rp.person_id), rep=int(rp.repetition_number), cam=cam,
                               view=VIEW[(cam, rp.cam17_orientation)], side=side, lights=int(rp.lights_on),
                               mocap_err=int(rp.mocap_erroneous),
                               extra_person=int(rp[f"extra_person_in_cam{cam[1:]}"]), correct=int(rp.correctness),
                               lag=lag)
                    det = ~np.isnan(img[a:b, 0, 0])
                    row["det_frac"] = det.mean()
                    for ang in EX_ANGLES[ex]:
                        ref = S[(ang, "mocap3d")][a:b]
                        for src in ("mp2d", "mp3d", "mocap2d", "mocap3d"):
                            s = S[(ang, src)][a:b]
                            row[f"{ang}_{src}_peak"] = np.nanmax(s) if np.isfinite(s).any() else np.nan
                            row[f"{ang}_{src}_valid"] = np.mean(np.isfinite(s))
                        for src in ("mp2d", "mp3d"):
                            dd = S[(ang, src)][a:b] - ref
                            row[f"{ang}_{src}_wrmse"] = np.sqrt(np.nanmean(dd ** 2))
                    # RQ3 features (primary angle landmarks, single view)
                    pa = PRIMARY[ex]
                    sides = ["L", "R"] if side == "both" else [side]
                    lm = [MP[s][k] for s in sides for k in ANG_LM[pa]]
                    v = vis[a:b][:, lm]
                    row["vis_mean"], row["vis_min"] = np.nanmean(v), np.nanmin(np.nanmean(v, axis=1))
                    sig = S[(pa, "mp2d")][a:b]
                    row["jitter"] = np.nanmedian(np.abs(np.diff(sig, 2))) if len(sig) > 3 else np.nan
                    rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(lags)


# ------------------------------------------------------------------ statistics
def ba_repeated(d, subj):
    """Bland & Altman (2007) LoA for multiple observations per subject (true value varies)."""
    df = pd.DataFrame({"d": d, "s": subj}).dropna()
    k, n = df.s.nunique(), len(df)
    if k < 2:
        return df.d.mean(), np.nan
    m = df.groupby("s").d.agg(["mean", "count", "var"])
    msw = ((m["count"] - 1) * m["var"].fillna(0)).sum() / (n - k)
    msb = (m["count"] * (m["mean"] - df.d.mean()) ** 2).sum() / (k - 1)
    m0 = (n ** 2 - (m["count"] ** 2).sum()) / ((k - 1) * n)
    s2 = max(msb - msw, 0) / m0 + msw
    return df.d.mean(), 1.96 * np.sqrt(s2)


def icc_a1(x, y):
    Y = np.column_stack([x, y]); Y = Y[~np.isnan(Y).any(1)]
    n, k = Y.shape
    if n < 3:
        return np.nan
    g = Y.mean(); ssr = k * ((Y.mean(1) - g) ** 2).sum(); ssc = n * ((Y.mean(0) - g) ** 2).sum()
    sse = ((Y - g) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def subj_level(err, subj):
    """Average within participant first, then across participants."""
    return pd.Series(err).groupby(np.asarray(subj)).mean().mean()


def boot(df, fn, nboot=NBOOT):
    ps = df.person.unique()
    out = []
    for _ in range(nboot):
        pick = RNG.choice(ps, len(ps), replace=True)
        out.append(fn(pd.concat([df[df.person == p] for p in pick])))
    return np.nanpercentile(out, [2.5, 97.5])


def boot_means(vals, persons, nboot=NBOOT):
    """Participant cluster bootstrap of a mean of per-participant means (identical estimator to subj_level).

    Per-participant means are computed once and resampled with replacement - mathematically the same as
    resampling participants and recomputing subj_level, but O(nboot) instead of rebuilding tables.
    """
    m = pd.Series(np.asarray(vals, float)).groupby(np.asarray(persons)).mean().dropna().values
    if len(m) < 2:
        return np.array([np.nan, np.nan])
    idx = RNG.integers(0, len(m), size=(nboot, len(m)))
    return np.nanpercentile(m[idx].mean(axis=1), [2.5, 97.5])


def agreement(df):
    rows = []
    for ex, angs in EX_ANGLES.items():
        for ang in angs:
            for view in sorted(df[df.ex == ex].view.unique()):
                d = df[(df.ex == ex) & (df.view == view)]
                for src in ("mp2d", "mp3d"):
                    e = d[f"{ang}_{src}_peak"] - d[f"{ang}_mocap3d_peak"]
                    dd = d.assign(e=e).dropna(subset=["e"])
                    if dd.person.nunique() < 2:
                        continue
                    bias, loa = ba_repeated(dd.e.values, dd.person.values)
                    r = dict(ex=ex, angle=ang, primary=ang == PRIMARY[ex], view=view, space=src,
                             n_reps=len(dd), n_persons=dd.person.nunique(), bias=bias, loa_half=loa,
                             mae=subj_level(dd.e.abs(), dd.person), rmse=np.sqrt(subj_level(dd.e ** 2, dd.person)),
                             icc=icc_a1(dd[f"{ang}_{src}_peak"].values, dd[f"{ang}_mocap3d_peak"].values),
                             wrmse=subj_level(dd[f"{ang}_{src}_wrmse"], dd.person))
                    r["mae_lo"], r["mae_hi"] = boot_means(dd.e.abs(), dd.person)
                    r["bias_lo"], r["bias_hi"] = boot_means(dd.e, dd.person)
                    rows.append(r)
    return pd.DataFrame(rows)


def decomposition(df):
    rows = []
    for ex in EX_ANGLES:
        ang = PRIMARY[ex]
        for view in sorted(df[df.ex == ex].view.unique()):
            d = df[(df.ex == ex) & (df.view == view)]
            parts = {"total_2d": d[f"{ang}_mp2d_peak"] - d[f"{ang}_mocap3d_peak"],
                     "projection": d[f"{ang}_mocap2d_peak"] - d[f"{ang}_mocap3d_peak"],
                     "detection": d[f"{ang}_mp2d_peak"] - d[f"{ang}_mocap2d_peak"],
                     "mp3d": d[f"{ang}_mp3d_peak"] - d[f"{ang}_mocap3d_peak"]}
            r = dict(ex=ex, angle=ang, view=view, n_reps=len(d), n_persons=d.person.nunique())
            for k, e in parts.items():
                dd = d.assign(e=e).dropna(subset=["e"])
                r[f"{k}_bias"] = subj_level(dd.e, dd.person)
                r[f"{k}_mae"] = subj_level(dd.e.abs(), dd.person)
                lo, hi = boot_means(dd.e, dd.person, 2000)
                r[f"{k}_bias_lo"], r[f"{k}_bias_hi"] = lo, hi
            rows.append(r)
    return pd.DataFrame(rows)


def baseline(df):
    """LOPO no-information predictor: mean reference peak of the other participants (per exercise x view)."""
    rows = []
    for ex in EX_ANGLES:
        ang = PRIMARY[ex]
        for view in sorted(df[df.ex == ex].view.unique()):
            d = df[(df.ex == ex) & (df.view == view)].dropna(subset=[f"{ang}_mocap3d_peak"])
            pred = np.empty(len(d))
            for p in d.person.unique():
                m = (d.person == p).values
                pred[m] = d.loc[~m, f"{ang}_mocap3d_peak"].mean()
            e_base = pred - d[f"{ang}_mocap3d_peak"].values
            r = dict(ex=ex, angle=ang, view=view, mae_baseline=subj_level(np.abs(e_base), d.person))
            for src in ("mp2d", "mp3d"):
                e = d[f"{ang}_{src}_peak"] - d[f"{ang}_mocap3d_peak"]
                r[f"mae_{src}"] = subj_level(e.abs(), d.person)
            rows.append(r)
    return pd.DataFrame(rows)


def rq3(df):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    feats = ["vis_mean", "vis_min", "det_frac", "jitter"]
    d = df.copy()
    d["wrmse"] = [r[f"{PRIMARY[r.ex]}_mp2d_wrmse"] for _, r in d.iterrows()]
    d = d.dropna(subset=feats + ["wrmse"]).reset_index(drop=True)
    y = (d.wrmse > 10).astype(int).values
    X = d[feats].values
    prob, maj = np.full(len(d), np.nan), np.full(len(d), -1)
    for p in d.person.unique():
        tr, te = (d.person != p).values, (d.person == p).values
        sc = StandardScaler().fit(X[tr])
        if len(np.unique(y[tr])) < 2:
            prob[te] = y[tr].mean(); maj[te] = int(y[tr].mean() >= .5); continue
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        prob[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        maj[te] = int(y[tr].mean() >= .5)

    def ba(yy, hh):
        return 0.5 * ((hh[yy == 1] == 1).mean() + (hh[yy == 0] == 0).mean()) if len(np.unique(yy)) > 1 else np.nan

    rule = (d.vis_mean.values < 0.5).astype(int)
    r = dict(n=len(d), n_persons=d.person.nunique(), prevalence=y.mean(),
             auc=roc_auc_score(y, prob) if len(np.unique(y)) > 1 else np.nan,
             ba=ba(y, (prob >= .5).astype(int)), ba_majority=ba(y, maj), ba_vis_rule=ba(y, rule),
             spearman_vis_wrmse=spearmanr(d.vis_mean, d.wrmse).statistic)
    return pd.DataFrame([r])


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="full")
    ap.add_argument("--lag", default="primary", choices=["primary", "optimal"])
    ap.add_argument("--unfiltered", action="store_true")
    ap.add_argument("--exclude-extra", action="store_true")
    a = ap.parse_args()
    tag = f"{a.model}_{a.lag}" + ("_unfilt" if a.unfiltered else "") + ("_noextra" if a.exclude_extra else "")
    out = ROOT / "results" / "paper1" / tag
    out.mkdir(parents=True, exist_ok=True)
    df, lags = build(a.model, a.lag, not a.unfiltered)
    n0 = len(df)
    excl = df[df.mocap_err == 1].groupby(["person", "ex"]).size().rename("n_excluded_mocap_err")
    df = df[df.mocap_err == 0]
    if a.exclude_extra:
        df = df[df.extra_person < 2]
    df = df[df.det_frac >= 0.8]
    df.to_csv(out / "reps_rehab24.csv", index=False)
    lags.to_csv(out / "lags.csv", index=False)
    excl.to_csv(out / "exclusions_mocap_err.csv")
    pd.crosstab([df.person], [df.ex, df.lights]).to_csv(out / "lighting_crosstab.csv")
    agreement(df).to_csv(out / "rq1_rq2_agreement.csv", index=False)
    decomposition(df).to_csv(out / "rq2b_decomposition.csv", index=False)
    baseline(df).to_csv(out / "rq1_baseline.csv", index=False)
    rq3(df).to_csv(out / "rq3_flag.csv", index=False)
    print(f"{tag}: {n0} rep x cam rows, {len(df)} after exclusions; lags {lags.lag.value_counts().to_dict()}")
