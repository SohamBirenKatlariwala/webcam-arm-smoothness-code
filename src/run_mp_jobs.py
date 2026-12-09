"""Generic MediaPipe job runner for Papers 5-7 (2026-11-17).

Builds a job list for one stage and runs src/extract_mediapipe.py in parallel; finished outputs are skipped
(restartable after reboots); write-then-rename inside the extractor prevents partial files.
Stages:
  p7        VIDIMU upper-limb trials A05-A13 (true fps = frames / IMU duration), full model
  p6        REHAB24-6 Ex1-3, Camera17 + Camera18, 30 fps, full model
  p5_bbox   Insole STAND + SITDOWN clips, full model every 10th frame (to define a fixed person ROI)
  p5_crop   same clips, HEAVY model on a fixed ROI crop (proposed pipeline, plan v0.2)
  p5_full   same clips, full model, no crop (baseline pipeline)
Usage: python src/run_mp_jobs.py STAGE [workers]
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXTRACT = ROOT / "src" / "extract_mediapipe.py"
FULL = ROOT / "models" / "pose_landmarker_full.task"
HEAVY = ROOT / "models" / "pose_landmarker_heavy.task"


def imu_duration(mot):
    with open(mot) as f:
        for line in f:
            if line.strip() == "endheader":
                break
        df = pd.read_csv(f, sep="\t")
    df = df.iloc[1:]
    return float(df["time"].iloc[-1] - df["time"].iloc[0] + (df["time"].iloc[1] - df["time"].iloc[0]))


def meta(v):
    cap = cv2.VideoCapture(str(v)); n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    return n, fps, w, h


def insole_clips():
    D = ROOT / "data" / "insole-gaitrite"
    return sorted(list(D.glob("P*/STAND/*/Stand_*_anonymized.mp4")) + list(D.glob("P*/SITDOWN/*/Sitdown_*_anonymized.mp4")))


def clip_id(v):
    return f"{v.parts[-4]}_{v.parts[-3]}_{v.parts[-2]}"


def bbox_crop(v, w, h):
    """Fixed ROI from the stride-10 full-model pass: median landmark bounding box + 25% margin (plan v0.2)."""
    z = np.load(ROOT / "results" / "paper3_sway" / "mediapipe" / "bbox" / f"{clip_id(v)}.npz")
    img = z["img"][..., :2]; ok = ~np.isnan(img[:, 0, 0])
    if ok.sum() < 3:
        return None
    x0, y0 = np.nanmedian(np.nanmin(img[ok], axis=1), axis=0)
    x1, y1 = np.nanmedian(np.nanmax(img[ok], axis=1), axis=0)
    mx, my = 0.25 * (x1 - x0), 0.25 * (y1 - y0)
    return f"{max(int(x0 - mx), 0)},{max(int(y0 - my), 0)},{min(int(x1 + mx), w)},{min(int(y1 + my), h)}"


def jobs(stage):
    J = []
    if stage in ("p7", "p7_heavy"):
        V = ROOT / "data" / "vidimu"
        for v in sorted(V.glob("videosmallsize/videosoriginal/S*/S*_A*_T*.mp4")):
            act = int(v.stem.split("_A")[1][:2])
            mot = V / "dataset" / "videoandimus" / v.parent.name / f"ik_{v.stem}.mot"
            if not (5 <= act <= 13) or v.stem.endswith("_Npose") or not mot.exists():
                continue
            n, _, _, _ = meta(v)
            heavy = stage == "p7_heavy"
            J.append(dict(video=v, out=ROOT / "results" / "paper6" / "mediapipe" / ("heavy" if heavy else "full") / f"{v.stem}.npz",
                          model=HEAVY if heavy else FULL, fps=n / imu_duration(mot), extra=[]))
    elif stage == "p6":
        for ex in (1, 2, 3):
            for v in sorted((ROOT / "data" / "rehab24-6" / f"Ex{ex}").glob("PM_*-Camera1[78]-30fps*.mp4")):
                J.append(dict(video=v, out=ROOT / "results" / "paper5" / "mediapipe" / "full" / f"Ex{ex}" / f"{v.stem}.npz",
                              model=FULL, fps=30.0, extra=[]))
    elif stage == "p8":      # Paper 8: native + 10 quality conditions, each normal and horizontally flipped
        conds = {"native": ROOT / "data" / "movi" / "raw"}
        conds.update({c.name: c for c in sorted((ROOT / "results" / "paper7" / "videos").glob("*")) if c.is_dir()})
        for cname, folder in conds.items():
            for s in range(1, 34):           # plan v0.2: subjects <= 33 present on disk
                v = folder / f"F_CP1_Subject_{s}.mp4"
                if not v.exists():
                    continue
                n, fps, _, _ = meta(v)
                for flip in (False, True):
                    J.append(dict(video=v, out=ROOT / "results" / "paper7" / "mediapipe" / cname / f"S{s}{'_flip' if flip else ''}.npz",
                                  model=FULL, fps=fps, extra=(["--hflip"] if flip else [])))
    elif stage == "p9fog":   # Paper 9 Cohort B: FoG turning videos with a label file (plan amendment 2026-11-28), full model
        D = ROOT / "data" / "fog-turning"
        for v in sorted((D / "Videos").glob("PDFE*_*.mp4")):
            pid, rec = v.stem.split("_")
            if not (D / "IMU" / f"SUB{pid[4:]}_{rec}.txt").exists():
                continue                      # PDFE10_3, PDFE30_3: no labels, excluded
            n, fps, _, _ = meta(v)
            J.append(dict(video=v, out=ROOT / "results" / "paper9" / "mediapipe" / "full" / f"{v.stem}.npz",
                          model=FULL, fps=fps, extra=[]))
    elif stage.startswith("p5"):
        for v in insole_clips():
            n, fps, w, h = meta(v)
            if stage == "p5_bbox":
                J.append(dict(video=v, out=ROOT / "results" / "paper3_sway" / "mediapipe" / "bbox" / f"{clip_id(v)}.npz",
                              model=FULL, fps=fps, extra=["--stride", "10"]))
            elif stage == "p5_heavy":          # ablation A1: heavy model, full frame, STAND clips only
                if "STAND" not in v.parts:
                    continue
                J.append(dict(video=v, out=ROOT / "results" / "paper3_sway" / "mediapipe" / "heavy" / f"{clip_id(v)}.npz",
                              model=HEAVY, fps=fps, extra=[]))
            elif stage == "p5_full":
                J.append(dict(video=v, out=ROOT / "results" / "paper3_sway" / "mediapipe" / "full" / f"{clip_id(v)}.npz",
                              model=FULL, fps=fps, extra=[]))
            elif stage == "p5_crop":
                c = bbox_crop(v, w, h)
                J.append(dict(video=v, out=ROOT / "results" / "paper3_sway" / "mediapipe" / "heavy_crop" / f"{clip_id(v)}.npz",
                              model=HEAVY, fps=fps, extra=(["--crop", c] if c else [])))
    return J


def run(j, log):
    if j["out"].exists():
        return f"skip {j['out'].name}"
    for attempt in range(4):        # retry fast (<3 s) failures = memory/startup exhaustion (2026-11-25)
        t = time.time()
        p = subprocess.run([sys.executable, str(EXTRACT), str(j["video"]), str(j["model"]), str(j["out"]),
                        "--fps", f"{j['fps']:.6f}", *j["extra"]], capture_output=True, text=True)
        ok = [l for l in p.stdout.splitlines() if "detection rate" in l]
        if ok or time.time() - t > 3:
            break
        time.sleep(60)
    msg = f"{j['out'].name} " + (ok[0].split(": ", 1)[1] if ok else f"FAILED {p.stderr[-300:]}") + f" [{time.time() - t:.0f}s]"
    with open(log, "a") as f:
        f.write(msg + "\n")
    return msg


if __name__ == "__main__":
    stage = sys.argv[1]; workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    J = jobs(stage)
    log = ROOT / "logs" / f"mp_{stage}.log"; log.parent.mkdir(exist_ok=True)
    print(f"{stage}: {len(J)} jobs", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for i, m in enumerate(ex.map(lambda j: run(j, log), J), 1):
            print(f"[{i}/{len(J)}] {m}", flush=True)
