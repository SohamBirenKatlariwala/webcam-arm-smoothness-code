"""Paper 7 figures. Fig 1: agreement (ICC, MAE) of every pipeline with IMU SPARC. Fig 2: effect of the low-pass
cut-off on bias and MAE. Fig 3: task-mean SPARC, video (proposed) vs IMU. Outputs: figures/paper6/*.pdf/png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from figstyle import BLUE, INK, INK2, MUTED, ORANGE, W1, W2, save  # noqa: E402

R = ROOT / "results" / "paper6"; OUT = ROOT / "figures" / "paper6"
NAME = {"B0": "Task mean (no video)", "B1": "Unfiltered", "B2": "Butterworth 6 Hz", "B3": "Savitzky–Golay",
        "A2": "Gating + 6 Hz", "A1": "Adaptive, no gating", "P": "Proposed (gating + adaptive)"}
ORDER = ["B0", "B1", "B2", "B3", "A2", "A1", "P"]


def fig1():
    M = pd.read_csv(R / "metrics.csv").set_index("pipeline").loc[ORDER]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3), sharey=True, gridspec_kw=dict(wspace=0.08))
    y = np.arange(len(ORDER))[::-1]
    col = [MUTED if p == "B0" else ORANGE if p == "P" else BLUE for p in ORDER]
    for ax, m, lo, hi, lab in ((axs[0], "icc", "icc_lo", "icc_hi", "ICC(A,1) with IMU SPARC (95% CI)"),
                               (axs[1], "mae", "mae_lo", "mae_hi", "MAE of SPARC vs IMU (95% CI)")):
        ax.errorbar(M[m], y, xerr=[M[m] - M[lo], M[hi] - M[m]], fmt="none", ecolor=MUTED, elinewidth=1, capsize=2)
        ax.scatter(M[m], y, c=col, s=28, zorder=3)
        ax.axvline(M.loc["B0", m], color=MUTED, lw=0.8, ls=(0, (2, 2)))
        ax.set_xlabel(lab)
    axs[0].set_yticks(y, [NAME[p] for p in ORDER])
    axs[0].set_title("Agreement with IMU"); axs[1].set_title("Error (lower is better)")
    save(fig, OUT, "fig1_pipelines")


def fig2():
    G = pd.read_csv(R / "cutoff_grid.csv")
    t = pd.read_csv(R / "trials.csv"); t = t[t.status == "ok"]
    g = G[G.cutoff != "none"].assign(fc=lambda d: d.cutoff.astype(float))
    none = G[G.cutoff == "none"].iloc[0]
    P = pd.read_csv(R / "metrics.csv").set_index("pipeline").loc["P"]
    fig, axs = plt.subplots(1, 2, figsize=(W1 * 2, 2.1), gridspec_kw=dict(wspace=0.35))
    for ax, m, lab in ((axs[0], "bias", "Bias of video SPARC vs IMU"), (axs[1], "mae", "MAE of SPARC vs IMU")):
        ax.plot(g.fc, g[m], "o-", color=BLUE, label="fixed cut-off")
        ax.scatter([10.5], [none[m]], color=INK, marker="s", s=22, label="unfiltered")
        ax.scatter([t.P_fc.median()], [P[m]], color=ORANGE, marker="D", s=26, zorder=3, label="proposed (adaptive)")
        ax.set_xticks([3, 4, 6, 8, 10.5], ["3", "4", "6", "8", "none"]); ax.set_xlabel("Low-pass cut-off (Hz)")
        ax.set_title(lab)
    axs[0].axhline(0, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    axs[0].legend(loc="lower left", fontsize=6.5)
    save(fig, OUT, "fig2_cutoff")


def fig3():
    T = pd.read_csv(R / "task_means.csv")
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    lim = [min(T.imu_sparc.min(), T.P_sparc.min()) - 0.6, max(T.imu_sparc.max(), T.P_sparc.max()) + 0.6]
    ax.plot(lim, lim, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.scatter(T.imu_sparc, T.P_sparc, color=ORANGE, s=22, zorder=3)
    for _, r in T.iterrows():
        ax.annotate(r.task, (r.imu_sparc, r.P_sparc), xytext=(3, 2), textcoords="offset points", fontsize=6.5, color=INK2)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("IMU SPARC (task mean)"); ax.set_ylabel("Video SPARC, proposed (task mean)")
    ax.set_title("Task ranking")
    save(fig, OUT, "fig3_task_means")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); print("paper 7 figures ->", OUT)
