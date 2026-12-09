"""Run MediaPipe PoseLandmarker (Tasks API) on a video and save per-frame landmarks.

Output .npz contains:
  img   (T, 33, 5)  x_px, y_px, z (MediaPipe relative depth), visibility, presence; NaN where no pose
  world (T, 33, 3)  pose_world_landmarks in metres (hip-centred); NaN where no pose
  n_poses (T,)      number of poses detected per processed frame (1 unless --num-poses > 1)
  width, height, fps_meta (EFFECTIVE fps of the saved series = container fps / stride), fps_container,
  stride, n_frames, model_name, model_sha256, mediapipe_version, opencv_version

Options (defaults reproduce the original behaviour exactly):
  --fps F         true frame rate of the video, used for MediaPipe timestamps (default 30)
  --stride K      process every K-th frame only (Paper 3 RQ3: K=2 turns 60 fps into 30 fps); timestamps use fps/K
  --num-poses N   detect up to N people (Paper 3 sensitivity S2: bystander detection); the first pose is saved
Usage:
  python src/extract_mediapipe.py VIDEO MODEL.task OUT.npz [--max-frames N] [--fps F] [--stride K] [--num-poses N]
"""
import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

N_LM = 33
DATASET_FPS = 30.0  # REHAB24-6: all sensors synchronised at 30 fps


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_keep(spec: str | None):
    """'5:0,2,4' -> (5, {0,2,4}): keep frame i if i % 5 in {0,2,4} (KOA-PD-NM 50->30 fps pattern)."""
    if not spec:
        return None
    n, ks = spec.split(":")
    return int(n), {int(k) for k in ks.split(",")}


def run(video: Path, model: Path, out: Path, max_frames: int | None = None, fps: float = DATASET_FPS,
        stride: int = 1, num_poses: int = 1, keep: str | None = None, crop: str | None = None,
        hflip: bool = False) -> None:
    """hflip (added 2026-11-17 for Paper 8 test-time flip ensemble): each frame is mirrored before detection and
    image x / world x are mirrored back. Landmark LABELS are NOT swapped here (the analysis swaps L/R)."""
    """crop: optional 'x0,y0,x1,y1' pixel ROI (added 2026-11-17 for Paper 5). Frames are cropped before
    detection and image landmarks are mapped back to FULL-frame pixels, so outputs stay comparable.
    Default None = native full frame (Papers 1-4 behaviour unchanged)."""
    keep_rule = parse_keep(keep)
    roi = tuple(int(v) for v in crop.split(",")) if crop else None
    if keep_rule:
        stride = 1
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_container = cap.get(cv2.CAP_PROP_FPS)
    n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    eff_fps = fps / stride if not keep_rule else fps * len(keep_rule[1]) / keep_rule[0]

    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=num_poses,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    img_rows, world_rows, npose, t_true = [], [], [], []
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        i = k = 0  # i = video frame index, k = processed frame index
        while True:
            ok, frame_bgr = cap.read()
            if not ok or (max_frames is not None and k >= max_frames):
                break
            if (keep_rule and (i % keep_rule[0]) not in keep_rule[1]) or (not keep_rule and i % stride):
                i += 1
                continue
            # No resizing: native resolution, BGR -> RGB only (optional fixed ROI crop, see docstring).
            if roi:
                frame_bgr = frame_bgr[roi[1]:roi[3], roi[0]:roi[2]]
            if hflip:
                frame_bgr = cv2.flip(frame_bgr, 1)
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            cw, ch = (rgb.shape[1], rgb.shape[0])
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            # timestamps: true capture time for keep-patterns (monotonic, uneven); else evenly spaced at eff_fps
            ts_ms = int(round(i * 1000.0 / fps)) if keep_rule else int(round(k * 1000.0 / eff_fps))
            t_true.append(i / fps)
            res = landmarker.detect_for_video(mp_img, ts_ms)

            img = np.full((N_LM, 5), np.nan)
            world = np.full((N_LM, 3), np.nan)
            if res.pose_landmarks:
                for j, lm in enumerate(res.pose_landmarks[0]):
                    # normalised -> pixels BEFORE any angle computation
                    ox, oy = (roi[0], roi[1]) if roi else (0, 0)
                    xn = (1.0 - lm.x) if hflip else lm.x
                    img[j] = (xn * cw + ox, lm.y * ch + oy, lm.z,
                              lm.visibility if lm.visibility is not None else np.nan,
                              lm.presence if lm.presence is not None else np.nan)
                for j, lm in enumerate(res.pose_world_landmarks[0]):
                    world[j] = (-lm.x if hflip else lm.x, lm.y, lm.z)
            img_rows.append(img)
            world_rows.append(world)
            npose.append(len(res.pose_landmarks) if res.pose_landmarks else 0)
            i += 1
            k += 1
    cap.release()

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")   # write-then-rename: an interrupted run never leaves a partial .npz
    np.savez_compressed(
        tmp,
        img=np.stack(img_rows), world=np.stack(world_rows), n_poses=np.asarray(npose), t_true=np.asarray(t_true),
        width=width, height=height, fps_meta=(fps_container / stride if not keep_rule else eff_fps),
        fps_container=fps_container, stride=stride, keep=(keep or ""), crop=(crop or ""), hflip=hflip,
        n_frames_meta=n_meta, n_frames=len(img_rows), model_name=model.stem, model_sha256=sha256(model),
        mediapipe_version=mp.__version__, opencv_version=cv2.__version__,
    )
    tmp.replace(out)
    det = np.mean(~np.isnan(np.stack(img_rows)[:, 0, 0]))
    print(f"{video.name}: {len(img_rows)} frames ({n_meta} in metadata), {width}x{height}, "
          f"meta fps {fps_container:.2f}, stride {stride}, detection rate {det:.3f} -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--fps", type=float, default=DATASET_FPS,
                    help="true video frame rate used for MediaPipe timestamps (default 30 = REHAB24-6)")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--num-poses", type=int, default=1)
    ap.add_argument("--keep", default=None, help="frame keep pattern 'N:a,b,c' (e.g. 5:0,2,4 = 50->30 fps)")
    ap.add_argument("--crop", default=None, help="fixed pixel ROI 'x0,y0,x1,y1' (Paper 5); landmarks mapped to full frame")
    ap.add_argument("--hflip", action="store_true", help="mirror frames before detection (Paper 8 flip ensemble)")
    a = ap.parse_args()
    run(a.video, a.model, a.out, a.max_frames, a.fps, a.stride, a.num_poses, a.keep, a.crop, a.hflip)
