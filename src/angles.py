"""Joint-angle definitions, gap filling and filtering, shared by MediaPipe and mocap data.

Angles (degrees), computed identically in 2D (pixels) and 3D:
  knee flexion   = 180 - angle(hip, knee, ankle)
  hip flexion    = 180 - angle(shoulder, hip, knee)
  hip abduction  = angle(contralateral hip, hip, knee) - 90
"""
import numpy as np
from scipy.signal import butter, filtfilt

# MediaPipe Pose landmark indices
MP = {"L": {"shoulder": 11, "hip": 23, "knee": 25, "ankle": 27},
      "R": {"shoulder": 12, "hip": 24, "knee": 26, "ankle": 28}}

# REHAB24-6 / OptiTrack skeleton joint indices (joints_names.txt)
MOCAP = {"L": {"shoulder": 7, "hip": 16, "knee": 17, "ankle": 18},   # LeftArm, LeftUpLeg, LeftLeg, LeftFoot
         "R": {"shoulder": 12, "hip": 21, "knee": 22, "ankle": 23}}  # RightArm, RightUpLeg, RightLeg, RightFoot

OTHER = {"L": "R", "R": "L"}


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at b (deg) between b->a and b->c. Inputs (T, D); NaN propagates."""
    u, v = a - b, c - b
    cos = np.sum(u * v, axis=-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def joint_angles(P: np.ndarray, idx: dict, side: str) -> dict:
    """P: (T, J, D) positions. idx: MP or MOCAP. Returns dict of (T,) angle arrays."""
    s, o = idx[side], idx[OTHER[side]]
    g = lambda k, d=s: P[:, d[k], :]
    return {
        "knee_flex": 180.0 - angle_at(g("hip"), g("knee"), g("ankle")),
        "hip_flex": 180.0 - angle_at(g("shoulder"), g("hip"), g("knee")),
        "hip_abd": angle_at(g("hip", o), g("hip"), g("knee")) - 90.0,
    }


def fill_gaps(x: np.ndarray, max_gap: int = 5) -> np.ndarray:
    """Linearly interpolate NaN runs of length <= max_gap that have valid data on both sides."""
    x = x.astype(float).copy()
    n = len(x)
    isn = np.isnan(x)
    i = 0
    while i < n:
        if isn[i]:
            j = i
            while j < n and isn[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                x[i:j] = np.interp(np.arange(i, j), [i - 1, j], [x[i - 1], x[j]])
            i = j
        else:
            i += 1
    return x


def lowpass(x: np.ndarray, fs: float = 30.0, fc: float = 6.0) -> np.ndarray:
    """Zero-lag 4th-order Butterworth (2nd order forward+backward) applied per contiguous valid segment.

    Segments too short for filtfilt's padding are left unfiltered and should be counted.
    """
    b, a = butter(2, fc / (fs / 2.0), btype="low")
    y = np.full_like(x, np.nan, dtype=float)
    valid = ~np.isnan(x)
    padlen = 3 * max(len(a), len(b))
    i, n = 0, len(x)
    while i < n:
        if valid[i]:
            j = i
            while j < n and valid[j]:
                j += 1
            seg = x[i:j]
            y[i:j] = filtfilt(b, a, seg) if len(seg) > padlen else seg
            i = j
        else:
            i += 1
    return y
