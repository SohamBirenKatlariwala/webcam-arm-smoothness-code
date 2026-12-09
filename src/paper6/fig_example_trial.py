"""Paper 6: illustrative speed profiles for one trial, chosen objectively as the unilateral trial whose absolute error under the
proposed pipeline is the median of the 95 unilateral analysed trials. Also prints the adaptive cut-off by task.
Output: figures/paper6/fig5_example.pdf/png ; results/paper6/cutoff_by_task.csv"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "paper6"))
import analyze_p7 as P7  # noqa: E402

RES = ROOT / "results" / "paper6"; FIG = ROOT / "figures" / "paper6"
t = pd.read_csv(RES / "trials.csv"); d = t[t.status == "ok"].dropna(subset=["imu_sparc", "P_sparc"]).reset_index(drop=True)

ct = d.groupby("task").P_fc.agg(["median", "min", "max"]); ct.to_csv(RES / "cutoff_by_task.csv"); print(ct)

d = d[d.act.map(P7.SIDE) != "both"].reset_index(drop=True)  # unilateral: one arm shown = the arm scored
e = (d.P_sparc - d.imu_sparc).abs()
r = d.iloc[(e - e.median()).abs().idxmin()]
print("example:", r.stem, r.task, "IMU", round(r.imu_sparc, 2), "B1", round(r.B1_sparc, 2), "B2", round(r.B2_sparc, 2),
      "P", round(r.P_sparc, 2), "fc", r.P_fc)

z = np.load(P7.MPD / f"{r.stem}.npz"); fs = float(z["fps_meta"])
sides = ["l", "r"]; sdang = {s: np.nanstd(P7.angle(z["world"], *P7.ARM[s])) for s in sides}
sd = max(sdang, key=sdang.get) if P7.SIDE[r.act] != "both" else "r"
s_, e_, w_ = P7.ARM[sd]
th = P7.angle(z["world"], s_, e_, w_)
vis = np.nanmin(z["img"][:, [s_, e_, w_], 3], axis=1)
thg = pd.Series(P7.interp(np.where(vis < 0.5, np.nan, th), int(round(0.2 * fs)))).ffill().bfill().values
th = pd.Series(th).ffill().bfill().values
fc = P7.residual_cutoff(thg, fs)
tv = np.arange(len(th)) / fs
mot = P7.V / "dataset" / "videoandimus" / r.subject / f"ik_{r.stem}.mot"
with open(mot) as f:
    for line in f:
        if line.strip() == "endheader":
            break
    df = pd.read_csv(f, sep="\t").iloc[1:].reset_index(drop=True)
fsi = 1.0 / np.median(np.diff(df.time.values))
imu_side = "r" if P7.SIDE[r.act] == "both" else P7.SIDE[r.act]
si = P7.speed_of(P7.lowpass(df[f"elbow_flex_{imu_side}"].values.astype(float), fsi, 6.0), fsi)
ti = np.arange(len(si)) / fsi

fig, ax = plt.subplots(figsize=(3.5, 2.0))
ax.plot(tv, P7.speed_of(th, fs), color="#bbbbbb", lw=0.5, label=f"Video unfiltered (SPARC {r.B1_sparc:.1f})")
ax.plot(tv, P7.speed_of(P7.lowpass(th, fs, 6.0), fs), color="#e07b39", lw=0.7, label=f"Video 6 Hz ({r.B2_sparc:.1f})")
ax.plot(tv, P7.speed_of(P7.lowpass(thg, fs, fc), fs), color="#2b6cb0", lw=0.9, label=f"Video proposed, {fc:g} Hz ({r.P_sparc:.1f})")
ax.plot(ti, si, color="black", lw=0.9, ls="--", label=f"Inertial ({r.imu_sparc:.1f})")
ax.set_xlim(0, min(tv[-1], ti[-1])); ax.set_ylim(0, np.nanpercentile(P7.speed_of(th, fs), 99.5))
ax.set_xlabel("Time (s)", fontsize=6.5); ax.set_ylabel("Elbow speed (deg/s)", fontsize=6.5)
ax.tick_params(labelsize=6); ax.legend(fontsize=5.2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "fig5_example.pdf"); fig.savefig(FIG / "fig5_example.png", dpi=300)
print("figure written")
