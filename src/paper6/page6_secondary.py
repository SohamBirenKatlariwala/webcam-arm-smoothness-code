"""Paper 6 (old P7): pre-specified secondary outcomes and sensitivity analysis not yet reported
(docs/analysis_plan_paper6.md v0.2 'Evaluation metrics' and v0.1 'Sensitivity'), plus a Bland-Altman figure.
No parameter is changed; pipelines are recomputed with the unchanged code of analyze_p7.py.
Outputs: results/paper6/secondary.csv, results/paper6/sensitivity_vis90.csv, figures/paper6/fig4_bland_altman.pdf/png
"""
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
rng = np.random.default_rng(20261128)
NB = 10_000

t = pd.read_csv(RES / "trials.csv")
d = t[t.status == "ok"].dropna(subset=["imu_sparc", "P_sparc", "B2_sparc"]).reset_index(drop=True)
d["B0_sparc"] = P7.task_mean_baseline(d)
cols = ["B0", "B1", "B2", "B3", "P", "A1", "A2"]

# --- 1. % of trials whose |error| is within the IMU between-trial SD (pooled), and within the task's SD -------------
sd_pool = d.imu_sparc.std(ddof=1)
sd_task = d.groupby("act").imu_sparc.transform(lambda x: x.std(ddof=1))


def within(dd, c, sdt):
    e = np.abs(dd[f"{c}_sparc"] - dd.imu_sparc)
    return 100 * np.mean(e <= sd_pool), 100 * np.mean(e <= sdt)


subs = d.subject.unique(); idx = {s: np.nonzero(d.subject.values == s)[0] for s in subs}
rows = []
for c in cols:
    a, b = within(d, c, sd_task)
    bs_a, bs_b = [], []
    for _ in range(NB):
        ii = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))])
        x, y = within(d.iloc[ii], c, sd_task.iloc[ii])
        bs_a.append(x); bs_b.append(y)
    rows.append(dict(pipeline=c, pct_within_pooled_sd=a, lo=np.percentile(bs_a, 2.5), hi=np.percentile(bs_a, 97.5),
                     pct_within_task_sd=b, lo_t=np.percentile(bs_b, 2.5), hi_t=np.percentile(bs_b, 97.5)))
S = pd.DataFrame(rows); S.to_csv(RES / "secondary.csv", index=False)
print(f"pooled IMU SD {sd_pool:.2f}"); print(S.round(1).to_string())

# --- 2. Sensitivity: trials with >= 90% frames valid (visibility >= 0.5 for shoulder, elbow, wrist of the analysed arm(s))
valid = []
for _, r in d.iterrows():
    z = np.load(P7.MPD / f"{r.stem}.npz"); img = z["img"]
    frac, sdang = {}, {}
    for sd, (s, e, w) in P7.ARM.items():
        vis = np.nanmin(img[:, [s, e, w], 3], axis=1)
        frac[sd] = np.mean(vis >= 0.5)
        sdang[sd] = np.nanstd(P7.angle(z["world"], s, e, w))
    if P7.SIDE[r.act] == "both":
        valid.append(min(frac.values()))
    else:
        valid.append(frac[max(sdang, key=sdang.get)])
d["valid_frac"] = valid
print("valid-frame fraction: min", round(d.valid_frac.min(), 3), "median", round(d.valid_frac.median(), 3),
      "trials < 0.9:", int((d.valid_frac < 0.9).sum()))
ds = d[d.valid_frac >= 0.9].reset_index(drop=True)
ds["B0_sparc"] = P7.task_mean_baseline(ds)
sens = []
for c in ["B0", "B2", "P"]:
    s = P7.stats(ds, f"{c}_sparc"); s.update(pipeline=c, n_trials=len(ds), n_subjects=ds.subject.nunique()); sens.append(s)
Sn = pd.DataFrame(sens); Sn.to_csv(RES / "sensitivity_vis90.csv", index=False)
print(Sn.round(3).to_string())

# --- 3. Bland-Altman figure: B2 (standard) and P (proposed) -----------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
for ax, c, lab in zip(axs, ["B2", "P"], ["B2 standard (6 Hz)", "P proposed"]):
    m = (d[f"{c}_sparc"] + d.imu_sparc) / 2; e = d[f"{c}_sparc"] - d.imu_sparc
    bias, loa = P7.A.ba_repeated(e.values, d.subject.values)
    ax.scatter(m, e, s=5, c="#2b6cb0", alpha=0.6, linewidths=0)
    for y, ls in [(bias, "-"), (bias + loa, "--"), (bias - loa, "--")]:
        ax.axhline(y, color="#444", lw=0.8, ls=ls)
    ax.axhline(0, color="#aaa", lw=0.5)
    ax.set_title(f"{lab}\nbias {bias:+.2f}, LoA $\\pm${loa:.2f}", fontsize=6.5)
    ax.set_xlabel("Mean SPARC (video, IMU)", fontsize=6.5); ax.tick_params(labelsize=6)
axs[0].set_ylabel("Video $-$ IMU SPARC", fontsize=6.5)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "fig4_bland_altman.pdf"); fig.savefig(FIG / "fig4_bland_altman.png", dpi=300)
print("figure written")
