"""Paper 7 improvement round 1 (plan v0.4, post hoc, logged before running): wrist-speed SPARC with the proposed
processing, against the same IMU elbow SPARC reference and the task-mean baseline B0.
Output: results/paper6/improve_r1.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyze_p7 as P7  # noqa: E402

ROOT = P7.ROOT
WR = {"l": (11, 12, 15), "r": (11, 12, 16)}   # (left shoulder, right shoulder, wrist)


def wrist_sparc(z, act):
    img = z["img"]; fs = float(z["fps_meta"]); gap = int(round(0.2 * fs))
    sw = np.nanmedian(np.linalg.norm(img[:, 11, :2] - img[:, 12, :2], axis=1))
    res = {}
    for sd, (_, _, w) in WR.items():
        xy = img[:, w, :2].copy() / sw
        xy[img[:, w, 3] < 0.5] = np.nan
        x, y = P7.interp(xy[:, 0], gap), P7.interp(xy[:, 1], gap)
        if np.mean(np.isfinite(x)) < 0.8:
            continue
        x, y = pd.Series(x).ffill().bfill().values, pd.Series(y).ffill().bfill().values
        fc = P7.residual_cutoff(x, fs)
        xf, yf = P7.lowpass(x, fs, fc), P7.lowpass(y, fs, fc)
        sp = np.hypot(np.gradient(xf), np.gradient(yf)) * fs
        res[sd] = dict(path=np.sum(sp) / fs, sparc=P7.sparc(sp, fs))
    if not res:
        return np.nan
    if P7.SIDE[act] == "both":
        return np.mean([v["sparc"] for v in res.values()])
    return max(res.values(), key=lambda v: v["path"])["sparc"]


t = pd.read_csv(ROOT / "results" / "paper6" / "trials.csv")
d = t[t.status == "ok"].dropna(subset=["imu_sparc", "P_sparc"]).reset_index(drop=True)
d["W_sparc"] = [wrist_sparc(np.load(P7.MPD / f"{s}.npz"), a) for s, a in zip(d.stem, d.act)]
d["W_peaks"] = np.nan
d["B0_sparc"] = P7.task_mean_baseline(d)
d = d.dropna(subset=["W_sparc"]).reset_index(drop=True)
B = P7.boot(d, ["W_sparc", "P_sparc", "B0_sparc"])
rows = []
for c in ["W_sparc", "P_sparc", "B0_sparc"]:
    s = P7.stats(d, c)
    rows.append(dict(pipeline=c, n=len(d), icc=s["icc"], icc_lo=np.percentile(B[c]["icc"], 2.5), icc_hi=np.percentile(B[c]["icc"], 97.5),
                     mae=s["mae"], mae_lo=np.percentile(B[c]["mae"], 2.5), mae_hi=np.percentile(B[c]["mae"], 97.5), rho=s["rho"]))
for a, b in [("W", "P"), ("W", "B0")]:
    for met in ("icc", "mae"):
        diff = B[f"{a}_sparc"][met] - B[f"{b}_sparc"][met]
        rows.append(dict(pipeline=f"{a}-{b} {met}", diff=np.mean(diff), lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5)))
R = pd.DataFrame(rows); R.to_csv(ROOT / "results" / "paper6" / "improve_r1.csv", index=False)
print(R.round(3).to_string())
