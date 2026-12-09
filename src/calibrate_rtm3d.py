"""Reference-free depth-scale calibration for RTMW3D output (docs/second_estimator_plan.md, fixed 2026-11-17).
RTMW3D gives x, y in model-input pixels and a normalised depth z (not metric). For each video one factor s rescales z
(z' = s*z), chosen on a log grid (10 to 2000, 200 values) to minimise the summed coefficient of variation across frames
of four limb-length ratios: thigh, shank, upper arm and forearm (left and right averaged), each divided by the frame's
summed length of all eight limbs. Uses the video only, never a reference.
Usage: python src/calibrate_rtm3d.py <in_dir> <out_dir>   (writes the same npz with 'world' = calibrated x, y, s*z)"""
import sys
from pathlib import Path

import numpy as np

LIMBS = {"thigh": [(23, 25), (24, 26)], "shank": [(25, 27), (26, 28)], "upper_arm": [(11, 13), (12, 14)],
         "forearm": [(13, 15), (14, 16)]}
ALL8 = [p for v in LIMBS.values() for p in v]
GRID = np.logspace(np.log10(10), np.log10(2000), 200)


def lengths(W, pairs):
    return np.stack([np.linalg.norm(W[:, a] - W[:, b], axis=1) for a, b in pairs], 1)


def cost(W):
    total = np.nansum(lengths(W, ALL8), 1)
    c = 0.0
    for pairs in LIMBS.values():
        r = np.nanmean(lengths(W, pairs), 1) / total
        r = r[np.isfinite(r)]
        c += np.std(r) / np.mean(r) if len(r) > 10 and np.mean(r) > 0 else np.inf
    return c


def calibrate(W):
    costs = []
    for s in GRID:
        V = W.copy(); V[..., 2] = W[..., 2] * s
        costs.append(cost(V))
    s = float(GRID[int(np.nanargmin(costs))])
    V = W.copy(); V[..., 2] = W[..., 2] * s
    return V, s, float(np.nanmin(costs))


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.npz")):
        out = dst / f.name
        if out.exists():
            continue
        z = dict(np.load(f))
        W = z["world"].astype(float)
        V, s, c = calibrate(W)
        z["world"] = V; z["depth_scale"] = s; z["calib_cost"] = c
        np.savez_compressed(out, **z)
        edge = " (grid edge)" if s in (GRID[0], GRID[-1]) else ""
        print(f"{f.name}: depth scale {s:.1f}{edge}, cost {c:.3f}")
