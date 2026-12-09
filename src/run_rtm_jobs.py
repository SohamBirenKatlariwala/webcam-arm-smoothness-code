"""Job runner for the second estimator (docs/second_estimator_plan.md). Mirrors each paper's MediaPipe job list
(same videos, frame rates, keep patterns and crops) and writes to results/paperN/rtmpose[_3d]/... .
Usage: python src/run_rtm_jobs.py STAGE [workers]   STAGE in p1 p3 p4 p5 p6 p8 p2_3d p7_3d
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import run_mp_jobs as MPJ  # noqa: E402

EX = ROOT / "src" / "extract_rtmpose.py"


def fps_of(v):
    c = cv2.VideoCapture(str(v)); f = c.get(cv2.CAP_PROP_FPS); c.release(); return f


def jobs(stage):
    J = []
    if stage == "p1":
        D = ROOT / "data" / "rehab24-6"
        for ex in (4, 5, 6):
            for v in sorted((D / f"Ex{ex}").glob("PM_*-Camera1[78]-30fps*.mp4")):
                J.append(dict(video=v, out=ROOT / "results/paper1/rtmpose" / f"Ex{ex}" / f"{v.stem}.npz", fps=30.0, extra=[]))
        V = ROOT / "data" / "vidimu"
        for v in sorted(V.glob("videosmallsize/videosoriginal/S*/S*_A0[1-4]_T*.mp4")):
            mot = V / "dataset" / "videoandimus" / v.parent.name / f"ik_{v.stem}.mot"
            if v.stem.endswith("_Npose") or not mot.exists():
                continue
            n, _, _, _ = MPJ.meta(v)
            J.append(dict(video=v, out=ROOT / "results/paper1/rtmpose_vidimu" / f"{v.stem}.npz",
                          fps=n / MPJ.imu_duration(mot), extra=[]))
    elif stage == "p3":
        D = ROOT / "data" / "insole-gaitrite"
        for v in sorted(p for p in D.glob("P*/*/*/*.mp4") if p.parts[-3] in ("FP", "NP", "SP")):
            J.append(dict(video=v, out=ROOT / "results/paper3/rtmpose" / v.parts[-4] / v.parts[-3] / f"{v.parts[-2]}.npz",
                          fps=fps_of(v), extra=[]))
    elif stage == "p4":
        D = ROOT / "data" / "koa-pd-nm"
        for v in sorted(D.rglob("*.MOV")):
            if v.stat().st_size == 0:
                continue
            f = fps_of(v); extra = ["--keep", "5:0,2,4"] if f > 45 else []
            J.append(dict(video=v, out=ROOT / "results/paper4/rtmpose" / v.parent.relative_to(D) / f"{v.stem}.npz",
                          fps=f, extra=extra))
    elif stage == "p5":
        for j in MPJ.jobs("p5_crop"):
            if "STAND" not in j["video"].parts and "SITDOWN" not in j["video"].parts:
                continue
            J.append(dict(video=j["video"], out=ROOT / "results/paper3_sway/rtmpose" / j["out"].name, fps=j["fps"], extra=j["extra"]))
    elif stage == "p6":
        for j in MPJ.jobs("p6"):
            J.append(dict(video=j["video"], out=Path(str(j["out"]).replace("mediapipe" + "\\" + "full", "rtmpose").replace("mediapipe/full", "rtmpose")),
                          fps=j["fps"], extra=[]))
    elif stage == "p8":
        for cname in ("native", "br0.25", "res360", "res240"):
            folder = ROOT / "data/movi/raw" if cname == "native" else ROOT / "results/paper7/videos" / cname
            for s in (1, 2, 3, 4, 5, 6, 8, 9):
                v = folder / f"F_CP1_Subject_{s}.mp4"
                if v.exists():
                    J.append(dict(video=v, out=ROOT / "results/paper7/rtmpose" / cname / f"S{s}.npz", fps=fps_of(v), extra=[]))
    elif stage == "p2_3d":
        for s in (1, 2, 3, 4, 5, 8, 9):
            for c in (1, 2):
                v = ROOT / "data/movi/raw" / f"F_PG{c}_Subject_{s}_L.avi"
                J.append(dict(video=v, out=ROOT / "results/paper2/rtm3d_raw" / f"F_PG{c}_Subject_{s}_L.npz", fps=30.0,
                              extra=["--mode", "3d"]))
    elif stage == "p7_3d":
        for j in MPJ.jobs("p7"):
            J.append(dict(video=j["video"], out=ROOT / "results/paper6/rtm3d_raw" / j["out"].name, fps=j["fps"],
                          extra=["--mode", "3d"]))
    return J


def run(j, log):
    if j["out"].exists():
        return f"skip {j['out'].name}"
    for attempt in range(4):        # retry fast (<3 s) failures = memory/startup exhaustion (2026-11-25)
        t = time.time()
        p = subprocess.run([sys.executable, str(EX), str(j["video"]), str(j["out"]), "--fps", f"{j['fps']:.6f}", *j["extra"]],
                       capture_output=True, text=True)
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
    J = jobs(stage); log = ROOT / "logs" / f"rtm_{stage}.log"
    print(f"{stage}: {len(J)} jobs", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for i, m in enumerate(ex.map(lambda j: run(j, log), J), 1):
            print(f"[{i}/{len(J)}] {m}", flush=True)
