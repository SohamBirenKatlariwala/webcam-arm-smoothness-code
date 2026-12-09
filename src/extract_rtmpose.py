"""Second-estimator extraction (pre-registered 2026-11-17, docs/second_estimator_plan.md).

Runs RTMPose (2D: rtmlib Body 'balanced' = YOLOX-m + RTMPose-m body7) or RTMW3D (3D: rtmlib Wholebody3d, RTMW3D-x)
on a video and writes an .npz in the SAME layout as src/extract_mediapipe.py, so every analysis runs unchanged:
  img   (T, 33, 5): x, y (full-frame pixels), z = NaN, visibility = keypoint score, presence = NaN,
        COCO keypoints placed at the MediaPipe indices (unmapped MediaPipe landmarks stay NaN)
  world (T, 33, 3): 2D mode -> NaN; 3D mode -> RAW RTMW3D (x, y model-space pixels, z normalised depth).
        The raw 3D is NOT metric; the analysis applies the pre-registered reference-free depth-scale calibration.
Person selection when several are detected: the highest mean keypoint score (single-person datasets).
Detector runs every --det-every frames (default 10) and boxes are propagated from the last keypoints in between.
Frames are processed at native resolution (optional --crop as in extract_mediapipe); --keep / --fps as there.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

N_LM = 33
COCO2MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
FEET2MP = {19: 29, 22: 30, 17: 31, 20: 32}          # RTMW3D wholebody: L heel, R heel, L big toe, R big toe


def parse_keep(spec):
    if not spec:
        return None
    n, ks = spec.split(":")
    return int(n), {int(k) for k in ks.split(",")}


def bbox_from_kps(k, s, w, h, margin=0.25):
    ok = s > 0.3
    if ok.sum() < 3:
        return None
    x0, y0 = k[ok].min(0); x1, y1 = k[ok].max(0)
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    return np.array([[max(x0 - mx, 0), max(y0 - my, 0), min(x1 + mx, w - 1), min(y1 + my, h - 1)]], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--mode", choices=["2d", "3d"], default="2d")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--keep", default=None)
    ap.add_argument("--crop", default=None)
    ap.add_argument("--det-every", type=int, default=10)
    a = ap.parse_args()
    from rtmlib import YOLOX, RTMPose, RTMPose3d, Body, Wholebody3d
    if a.mode == "2d":
        cfg = Body.MODE["balanced"]
        det = YOLOX(cfg["det"], model_input_size=cfg["det_input_size"], backend="onnxruntime", device="cpu")
        pose = RTMPose(cfg["pose"], model_input_size=cfg["pose_input_size"], backend="onnxruntime", device="cpu")
        model_name = Path(cfg["pose"]).stem
    else:
        cfg = Wholebody3d.MODE["balanced"]
        det = YOLOX(cfg["det"], model_input_size=cfg["det_input_size"], backend="onnxruntime", device="cpu")
        pose = RTMPose3d(cfg["pose"], model_input_size=cfg["pose_input_size"], backend="onnxruntime", device="cpu")
        model_name = Path(cfg["pose"]).stem
    keep = parse_keep(a.keep)
    roi = tuple(int(v) for v in a.crop.split(",")) if a.crop else None
    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_c, n_meta = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    imgs, worlds, npose, t_true = [], [], [], []
    boxes, i, k = None, 0, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if keep and (i % keep[0]) not in keep[1]:
            i += 1; continue
        ox, oy = (roi[0], roi[1]) if roi else (0, 0)
        if roi:
            f = f[roi[1]:roi[3], roi[0]:roi[2]]
        h, w = f.shape[:2]
        if boxes is None or k % a.det_every == 0:
            boxes = det(f)
        img = np.full((N_LM, 5), np.nan); world = np.full((N_LM, 3), np.nan); n = 0
        if boxes is not None and len(boxes):
            if a.mode == "2d":
                kp, sc = pose(f, bboxes=boxes); kp2, kp3 = kp, None
            else:
                kp3, sc, _, kp2 = pose(f, bboxes=boxes)
            n = len(kp2)
            j = int(np.argmax(sc[:, :17].mean(1)))
            img[COCO2MP, 0] = kp2[j, :17, 0] + ox; img[COCO2MP, 1] = kp2[j, :17, 1] + oy
            img[COCO2MP, 3] = sc[j, :17]
            if a.mode == "3d":
                world[COCO2MP] = kp3[j, :17]
                for src, dst in FEET2MP.items():
                    img[dst, :2] = kp2[j, src] + (ox, oy); img[dst, 3] = sc[j, src]; world[dst] = kp3[j, src]
            boxes = bbox_from_kps(kp2[j, :17], sc[j, :17], w, h)
        else:
            boxes = None
        imgs.append(img); worlds.append(world); npose.append(n); t_true.append(i / a.fps)
        i += 1; k += 1
    cap.release()
    eff = a.fps * len(keep[1]) / keep[0] if keep else a.fps
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, img=np.stack(imgs), world=np.stack(worlds), n_poses=np.asarray(npose),
                        t_true=np.asarray(t_true), width=W, height=H, fps_meta=eff, fps_container=fps_c, stride=1,
                        keep=(a.keep or ""), crop=(a.crop or ""), n_frames_meta=n_meta, n_frames=len(imgs),
                        model_name=model_name, estimator=f"rtmlib-{a.mode}", det_every=a.det_every)
    tmp.replace(a.out)
    det_rate = np.mean(~np.isnan(np.stack(imgs)[:, 11, 0]))
    print(f"{a.video.name}: {len(imgs)} frames ({n_meta} in metadata), {W}x{H}, mode {a.mode}, detection rate {det_rate:.3f} -> {a.out}")


if __name__ == "__main__":
    main()
