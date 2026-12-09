"""Paper 7: movement smoothness (SPARC) of daily upper-limb tasks, MediaPipe video vs IMU-IK (VIDIMU A05-A13).
Implements docs/analysis_plan_paper6.md v0.2-v0.3 (pipelines B0-B3, proposed P, ablations A1-A2).
Outputs: results/paper6/{trials.csv, metrics.csv, comparisons.csv, cutoff_grid.csv, task_rank.csv}
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, savgol_filter
from scipy.stats import kendalltau, spearmanr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "paper1"))
import analyze_rehab24 as A  # noqa: E402  (icc_a1, ba_repeated)

V = ROOT / "data" / "vidimu"
import os
MODEL = os.environ.get("P7_MP", "full")      # "heavy" = improvement round 2 (plan v0.5)
MPD = ROOT / "results" / "paper6" / ("rtm3d_cal" if MODEL == "rtm3d" else f"mediapipe/{MODEL}")   # rtm3d: second-estimator check
OUT = ROOT / "results" / "paper6" / ("" if MODEL == "full" else MODEL)
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261117)
NBOOT = 10_000
SIDE = {5: "r", 7: "r", 11: "r", 6: "l", 8: "l", 12: "l", 9: "both", 10: "both", 13: "both"}
TASK = {5: "move R", 6: "move L", 7: "drink R", 8: "drink L", 9: "reach up", 10: "assemble", 11: "throw R",
        12: "throw L", 13: "tear"}
ARM = {"l": (11, 13, 15), "r": (12, 14, 16)}  # MediaPipe shoulder, elbow, wrist


def lowpass(x, fs, fc):
    b, a = butter(2, fc / (fs / 2))          # 2nd order forwards + backwards = zero-lag 4th order
    return filtfilt(b, a, x)


def interp(x, max_gap):
    s = pd.Series(x)
    return s.interpolate(limit=max_gap, limit_area="inside").values


def angle(P, s, e, w):
    u, v = P[:, s] - P[:, e], P[:, w] - P[:, e]
    c = np.sum(u * v, 1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    return 180.0 - np.degrees(np.arccos(np.clip(c, -1, 1)))


def sparc(speed, fs, pad=4, fc=10.0, th=0.05):
    v = speed[np.isfinite(speed)]
    if len(v) < 10 or np.max(v) <= 0:
        return np.nan
    nfft = int(2 ** (np.ceil(np.log2(len(v))) + pad))
    f = np.arange(0, fs, fs / nfft)
    M = np.abs(np.fft.fft(v, nfft)); M = M / M.max()
    sel = f <= fc; f, M = f[sel], M[sel]
    idx = np.nonzero(M >= th)[0]
    f, M = f[idx[0]:idx[-1] + 1], M[idx[0]:idx[-1] + 1]
    if len(f) < 2:
        return np.nan
    return -np.sum(np.sqrt((np.diff(f) / (f[-1] - f[0])) ** 2 + np.diff(M) ** 2))


def n_peaks(speed):
    v = np.nan_to_num(speed)
    return len(find_peaks(v, prominence=0.1 * np.max(v))[0]) if np.max(v) > 0 else np.nan


def residual_cutoff(x, fs):
    grid = np.arange(2.0, 10.01, 0.5)
    res = np.array([np.sqrt(np.mean((x - lowpass(x, fs, fc)) ** 2)) for fc in grid])
    hi = grid >= 7.0
    slope, icpt = np.polyfit(grid[hi], res[hi], 1)
    ok = np.nonzero(res <= icpt)[0]
    return float(grid[ok[0]]) if len(ok) else 6.0


def speed_of(theta, fs):
    return np.abs(np.gradient(theta) * fs)


def video_metrics(z, act, pipeline, fc_grid=None):
    img, world = z["img"], z["world"]; fs = float(z["fps_meta"])
    sides = ["l", "r"]
    out = {}
    per_side = {}
    for sd in sides:
        s, e, w = ARM[sd]
        th = angle(world, s, e, w)
        vis = np.nanmin(img[:, [s, e, w], 3], axis=1)
        gap = int(round(0.2 * fs))
        if pipeline in ("P", "A2"):
            th = np.where(vis < 0.5, np.nan, th)
        th = interp(th, gap)
        ok = np.isfinite(th)
        # keep the longest finite run for filtering
        if ok.mean() < 0.8:
            per_side[sd] = None; continue
        th = pd.Series(th).ffill().bfill().values
        if pipeline == "B1":
            y = th; fc_used = np.nan
        elif pipeline == "B2":
            y = lowpass(th, fs, 6.0); fc_used = 6.0
        elif pipeline == "B3":
            win = int(round(0.25 * fs)) | 1
            y = savgol_filter(th, win, 2); fc_used = np.nan
        elif pipeline in ("P", "A1"):
            fc_used = residual_cutoff(th, fs); y = lowpass(th, fs, fc_used)
        elif pipeline == "A2":
            y = lowpass(th, fs, 6.0); fc_used = 6.0
        elif pipeline.startswith("grid"):
            fc_used = float(pipeline[4:]); y = lowpass(th, fs, fc_used)
        sp = speed_of(y, fs)
        per_side[sd] = dict(sd_angle=np.nanstd(th), sparc=sparc(sp, fs), peaks=n_peaks(sp), fc=fc_used)
    if SIDE[act] == "both":
        vals = [per_side[s] for s in sides if per_side[s]]
    else:
        cand = [per_side[s] for s in sides if per_side[s]]
        vals = [max(cand, key=lambda d: d["sd_angle"])] if cand else []
    if not vals:
        return dict(sparc=np.nan, peaks=np.nan, fc=np.nan)
    return dict(sparc=np.mean([v["sparc"] for v in vals]), peaks=np.mean([v["peaks"] for v in vals]),
                fc=np.mean([v["fc"] for v in vals]))


def imu_metrics(mot, act):
    with open(mot) as f:
        for line in f:
            if line.strip() == "endheader":
                break
        df = pd.read_csv(f, sep="\t")
    df = df.iloc[1:].reset_index(drop=True)
    fs = 1.0 / np.median(np.diff(df.time.values))
    sides = ["r", "l"] if SIDE[act] == "both" else [SIDE[act]]
    sp_list, pk_list = [], []
    for sd in sides:
        th = lowpass(df[f"elbow_flex_{sd}"].values.astype(float), fs, 6.0)
        sp = speed_of(th, fs)
        sp_list.append(sparc(sp, fs)); pk_list.append(n_peaks(sp))
    return dict(imu_sparc=np.mean(sp_list), imu_peaks=np.mean(pk_list), imu_dur=len(df) / fs)


def build():
    rows = []
    for v in sorted(V.glob("videosmallsize/videosoriginal/S*/S*_A*_T*.mp4")):
        act = int(v.stem.split("_A")[1][:2])
        mot = V / "dataset" / "videoandimus" / v.parent.name / f"ik_{v.stem}.mot"
        npz = MPD / f"{v.stem}.npz"
        if not (5 <= act <= 13) or v.stem.endswith("_Npose") or not mot.exists():
            continue
        r = dict(stem=v.stem, subject=v.parent.name, act=act, task=TASK[act])
        r.update(imu_metrics(mot, act))
        if not npz.exists():
            r["status"] = "no_mediapipe"; rows.append(r); continue
        z = np.load(npz)
        n = len(z["img"]); r["true_fps"] = n / r["imu_dur"]; r["det"] = float(np.mean(~np.isnan(z["img"][:, 0, 0])))
        r["status"] = "ok" if (29 <= r["true_fps"] <= 31.5 and r["det"] >= 0.8) else "excluded"
        if r["status"] == "ok":
            for p in ["B1", "B2", "B3", "P", "A1", "A2"] + [f"grid{g}" for g in (3, 4, 6, 8)]:
                m = video_metrics(z, act, p)
                r[f"{p}_sparc"], r[f"{p}_peaks"], r[f"{p}_fc"] = m["sparc"], m["peaks"], m["fc"]
        rows.append(r)
    return pd.DataFrame(rows)


def task_mean_baseline(d):
    pred = np.full(len(d), np.nan)
    for s in d.subject.unique():
        tr, te = d.subject != s, d.subject == s
        means = d[tr].groupby("act").imu_sparc.mean()
        pred[te.values] = d.loc[te, "act"].map(means).values
    return pred


def stats(d, col):
    x, y = d[col].values, d.imu_sparc.values
    e = x - y
    mae = pd.Series(np.abs(e)).groupby(d.subject.values).mean().mean()
    bias, loa = A.ba_repeated(e, d.subject.values)
    return dict(icc=A.icc_a1(x, y), mae=mae, bias=bias, loa_half=loa, rho=spearmanr(x, y).statistic,
                peaks_mae=(pd.Series(np.abs(d[col.replace("sparc", "peaks")] - d.imu_peaks)).groupby(d.subject.values).mean().mean()
                           if col.replace("sparc", "peaks") in d else np.nan))


def boot(d, cols):
    subs = d.subject.unique(); groups = {s: d[d.subject == s] for s in subs}
    out = {c: {"icc": [], "mae": []} for c in cols}
    for _ in range(NBOOT):
        dd = pd.concat([groups[s].assign(subject=f"{s}_{k}") for k, s in enumerate(RNG.choice(subs, len(subs)))])
        for c in cols:
            x, y = dd[c].values, dd.imu_sparc.values
            out[c]["icc"].append(A.icc_a1(x, y))
            out[c]["mae"].append(pd.Series(np.abs(x - y)).groupby(dd.subject.values).mean().mean())
    return {c: {k: np.array(v) for k, v in m.items()} for c, m in out.items()}


if __name__ == "__main__":
    t = build(); t.to_csv(OUT / "trials.csv", index=False)
    d = t[t.status == "ok"].dropna(subset=["imu_sparc", "P_sparc", "B2_sparc"]).reset_index(drop=True)
    d["B0_sparc"] = task_mean_baseline(d)
    print(f"trials: {t.status.value_counts().to_dict()}; analysed {len(d)} trials, {d.subject.nunique()} subjects")
    cols = ["B0_sparc", "B1_sparc", "B2_sparc", "B3_sparc", "P_sparc", "A1_sparc", "A2_sparc"]
    B = boot(d, cols)
    rows = []
    for c in cols:
        s = stats(d, c)
        s.update(pipeline=c.split("_")[0], icc_lo=np.percentile(B[c]["icc"], 2.5), icc_hi=np.percentile(B[c]["icc"], 97.5),
                 mae_lo=np.percentile(B[c]["mae"], 2.5), mae_hi=np.percentile(B[c]["mae"], 97.5))
        rows.append(s)
    M = pd.DataFrame(rows); M.to_csv(OUT / "metrics.csv", index=False)
    comp = []
    for a, b, fam in [("P", "B2", "primary"), ("P", "B1", "secondary"), ("P", "B3", "secondary"), ("P", "A1", "secondary"),
                      ("P", "A2", "secondary"), ("P", "B0", "secondary"), ("B2", "B0", "secondary")]:
        for met in ("icc", "mae"):
            diff = B[f"{a}_sparc"][met] - B[f"{b}_sparc"][met]
            obs = stats(d, f"{a}_sparc")[met] - stats(d, f"{b}_sparc")[met]
            p = min(1.0, 2 * min(np.mean(diff <= 0), np.mean(diff >= 0)))
            comp.append(dict(comparison=f"{a}-{b}", metric=met, family=fam, diff=obs, lo=np.percentile(diff, 2.5),
                             hi=np.percentile(diff, 97.5), p_boot=p))
    C = pd.DataFrame(comp)
    sec = C.family == "secondary"
    order = C[sec].p_boot.sort_values().index; m = sec.sum()
    adj = np.minimum(1, np.maximum.accumulate([C.loc[i, "p_boot"] * (m - k) for k, i in enumerate(order)]))
    C.loc[order, "p_holm"] = adj
    C.to_csv(OUT / "comparisons.csv", index=False)
    G = pd.DataFrame([dict(cutoff=g, **stats(d, f"grid{g}_sparc")) for g in (3, 4, 6, 8)] +
                     [dict(cutoff="none", **stats(d, "B1_sparc"))]); G.to_csv(OUT / "cutoff_grid.csv", index=False)
    tr = d.groupby("task")[["imu_sparc", "P_sparc", "B2_sparc"]].mean()
    tau_p, tau_b = kendalltau(tr.imu_sparc, tr.P_sparc).statistic, kendalltau(tr.imu_sparc, tr.B2_sparc).statistic
    taus = []
    subs = d.subject.unique()
    for _ in range(2000):
        dd = pd.concat([d[d.subject == s] for s in RNG.choice(subs, len(subs))])
        tt = dd.groupby("task")[["imu_sparc", "P_sparc"]].mean()
        taus.append(kendalltau(tt.imu_sparc, tt.P_sparc).statistic)
    pd.DataFrame([dict(tau_P=tau_p, tau_P_lo=np.percentile(taus, 2.5), tau_P_hi=np.percentile(taus, 97.5), tau_B2=tau_b)]).to_csv(OUT / "task_rank.csv", index=False)
    tr.to_csv(OUT / "task_means.csv")
    print(M.round(3).to_string()); print(C.round(3).to_string()); print(G.round(3).to_string())
    print(f"task-rank tau P {tau_p:.2f} [{np.percentile(taus, 2.5):.2f}, {np.percentile(taus, 97.5):.2f}]; B2 {tau_b:.2f}")
    print("P cut-off used: median", round(d.P_fc.median(), 1), "IQR", d.P_fc.quantile([.25, .75]).round(1).tolist())
