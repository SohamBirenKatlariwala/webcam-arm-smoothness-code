"""Paper 6, EXPLORATORY (post hoc, labelled as such in the paper): does averaging task-centred SPARC across a
participant's trials order participants better than single trials do? Output: results/paper6/person_level.csv"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[2]; RES = ROOT / "results" / "paper6"
t = pd.read_csv(RES / "trials.csv"); d = t[t.status == "ok"].dropna(subset=["imu_sparc", "P_sparc", "B2_sparc"]).copy()
rng = np.random.default_rng(20261128); rows = []
for c in ["P", "B2"]:
    for s in ["imu_sparc", f"{c}_sparc"]:
        d[s + "_c"] = d[s] - d.groupby("act")[s].transform("mean")      # remove task effect within each source
    pm = d.groupby("subject")[["imu_sparc_c", f"{c}_sparc_c"]].mean()
    rho = spearmanr(pm.imu_sparc_c, pm[f"{c}_sparc_c"]).statistic
    bs = [spearmanr(*pm.iloc[rng.integers(0, len(pm), len(pm))].T.values).statistic for _ in range(10000)]
    rows.append(dict(pipeline=c, n=len(pm), rho=rho, lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5),
                     trials_per_person=d.groupby("subject").size().median()))
R = pd.DataFrame(rows); R.to_csv(RES / "person_level.csv", index=False); print(R.round(2))
