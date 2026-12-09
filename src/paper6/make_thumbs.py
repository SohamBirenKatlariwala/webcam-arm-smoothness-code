"""Paper 6 pipeline thumbnails (VIDIMU, CC BY 4.0; light face blur; MediaPipe skeleton drawn):
first participant's first trial of drinking (A07, right), reaching up (A09) and tearing (A13), frame of largest
MediaPipe elbow flexion on the moving side. Output: figures/paper6/thumb_{drink,reach,tear}.jpg"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "paper6"))
import analyze_p7 as P7  # noqa: E402

FIG = ROOT / "figures" / "paper6"
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]
for act, name in ((7, "drink"), (9, "reach"), (13, "tear")):
    v = sorted((P7.V / "videosmallsize" / "videosoriginal").glob(f"S*/S*_A{act:02d}_T*.mp4"))[0]
    z = np.load(P7.MPD / f"{v.stem}.npz"); img = z["img"]
    th = P7.angle(z["world"], *P7.ARM["r"]) if P7.SIDE[act] != "l" else P7.angle(z["world"], *P7.ARM["l"])
    fi = int(np.nanargmax(th))
    c = cv2.VideoCapture(str(v)); c.set(cv2.CAP_PROP_POS_FRAMES, fi); _, fr = c.read(); c.release()
    P = img[fi, :, :2]
    face = P[:11][np.isfinite(P[:11]).all(1)]
    if len(face):
        s = max(np.ptp(face[:, 0]), np.ptp(face[:, 1]), 10)
        x0, x1 = int(face[:, 0].min() - 0.9 * s), int(face[:, 0].max() + 0.9 * s)
        y0, y1 = int(face[:, 1].min() - 1.3 * s), int(face[:, 1].max() + 0.8 * s)
        fr[max(y0, 0):y1, max(x0, 0):x1] = cv2.GaussianBlur(fr[max(y0, 0):y1, max(x0, 0):x1], (0, 0), 3)
    for a, b in EDGES:
        if np.isfinite(P[[a, b]]).all():
            cv2.line(fr, tuple(np.int32(P[a])), tuple(np.int32(P[b])), (255, 255, 255), 2, cv2.LINE_AA)
    for j in (11, 12, 13, 14, 15, 16):
        if np.isfinite(P[j]).all():
            cv2.circle(fr, tuple(np.int32(P[j])), 4, (40, 90, 220), -1, cv2.LINE_AA)
    pts = P[11:29][np.isfinite(P[11:29]).all(1)]; H, W = fr.shape[:2]
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean(); half = 0.75 * np.ptp(pts[:, 1])
    crop = fr[int(max(cy - half, 0)):int(min(cy + half, H)), int(max(cx - half * 0.8, 0)):int(min(cx + half * 0.8, W))]
    cv2.imwrite(str(FIG / f"thumb_{name}.jpg"), cv2.resize(crop, (240, int(240 * crop.shape[0] / crop.shape[1]))), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(name, v.stem, "frame", fi)
