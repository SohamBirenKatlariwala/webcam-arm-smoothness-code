# Second-estimator robustness plan, all 8 papers (pre-registered 2026-11-17, before any RTMPose/RTMW3D result)

**Goal:** answer the ranked-venue objection "are the findings specific to MediaPipe?" in every paper, without creating a repeated cross-paper claim.

## Estimators (rtmlib 0.0.16, ONNX Runtime CPU; extractor `src/extract_rtmpose.py`)
- **2D:** RTMPose-m (body7, 256×192) with the YOLOX-m person detector, detector every 10 frames, boxes propagated from the last keypoints in between.
- **3D:** RTMW3D-x (cocktail14, 384×288) with YOLOX-m. Raw output is x and y in model-input pixels plus normalised depth z, so it is **not metric**.
- **Output format:** identical to the MediaPipe files (COCO keypoints at MediaPipe indices; score as visibility), so each paper's **unchanged analysis code** runs on it.
- **Person choice:** the highest mean keypoint score.
- **Video handling:** same frames, same `--keep` (KOA-PD-NM), same crop (Paper 5), same true frame rate.

## Reference-free depth-scale calibration (3D only; fixed now)
For each video, one factor s rescales z (z' = s·z). It is chosen on a log grid (10 to 2000, 200 values) to minimise the summed coefficient of variation, across frames, of four limb-length ratios: thigh, shank, upper arm and forearm, each divided by the frame's summed length of all eight limbs.
- Uses the video only, never the reference.
- Only frame-internal geometry matters for joint angles, so per-frame xy scale changes cancel.
- Script: `src/calibrate_rtm3d.py`, which writes `world` with the calibrated z into a separate folder.

## Use per paper (one robustness row or paragraph each; the primary analysis stays MediaPipe as pre-registered)
| Paper | Estimator | Data | Question answered for this paper only |
|---|---|---|---|
| P1 | 2D | REHAB24-6 Ex4–6 + VIDIMU A01–A04 | Does the projection component stay identical while the detection component changes? Does the 30° tolerance hold? |
| P2 | 3D (calibrated) | MoVi PG, original 7 subjects (REHAB26 has no videos) | Does cross-camera disagreement still flag arm errors but not knee errors? |
| P3 | 2D | Insole walking passes | Does stride-time agreement with GAITRite hold? |
| P4 | 2D | KOA-PD-NM (same keep pattern) | Do gait features from a second estimator still fail to beat recording conditions? |
| P5 | 2D | STAND/SITDOWN, same crop | Is the sway noise floor estimator-specific? |
| P6 | 2D | REHAB24-6 Ex1–3 | Decision fidelity (κ vs mocap) with RTMPose 2D features |
| P7 | 3D (calibrated) | VIDIMU A05–A13 | Does the adaptive filter still beat the standard filter? Does any pipeline beat the task baseline? |
| P8 | 2D | MoVi CP1, original 8 subjects, native + br0.25 + res360 + res240 | Is compression or resolution sensitivity estimator-specific? |

## Anti-salami rules for this addition
- **No paper** claims that one estimator is better in general.
- Each paper reports only whether **its own** finding replicates with the second estimator.
- No second-estimator figure is shared across papers; each paper gets at most one table row or one short paragraph.
- Results are reported whatever their direction (replicates / partly / not).

## Order and compute (CPU only)
1. 2D runs: about 880k frames, about 20–30 h.
2. 3D runs: P2 (48k frames) and P7 (103k frames), about 2–3 days at about 0.6–1 fps.

All runs start after the current MediaPipe queue. They are restartable, log to `logs/rtm_*.log`, and use the keep-awake helper.

## Amendment 2026-11-28: execution moved to a GPU (no change to method)
- **Why:** on this laptop CPU (i7-1255U) RTMPose ran at about 1 frame/s per worker, so the full plan would take about 10 days, and the PC was restarted repeatedly.
- **Where:** the remaining jobs run on a Kaggle T4 GPU (collaborator account, private dataset of the same video files).
- **What is identical:**
  - code: `kaggle_gpu/rtm_gpu_runner.py`, the same algorithm as `src/extract_rtmpose.py`;
  - models: rtmlib 0.0.16, Body "balanced", Wholebody3d "balanced";
  - detector every 10 frames, person-selection rule, `--keep`/`--crop`/fps per job, output layout.
- **What differs:** only the ONNX Runtime execution device (CUDA instead of CPU). Each output npz stores `device="cuda-kaggle"`.
- **Job list:** exported by `kaggle_gpu/make_manifest.py` from `src/run_rtm_jobs.py`.
- **Already computed on CPU (kept):** the 50 Paper 1 outputs.
- **Equivalence check (before use):** one video is run on both devices. Keypoint differences are reported (expected to be sub-pixel, from floating-point differences).
- **Local RTMPose queue stopped** (`queue_master.sh` removed from auto-resume); the MoVi download is complete and was also removed.

## 2026-11-29: CPU-vs-GPU equivalence check (required before using GPU outputs)
VIDIMU S40_A04_T02 (537 frames) processed with identical code on this laptop's CPU and on the Kaggle GPU (`device=cuda-kaggle`): detection 100% on both; landmark difference median 0.000 px, 95th percentile 0.0001 px, maximum 0.80 px. GPU outputs are treated as equivalent. Full run launched as Kaggle kernel `rtm-gpu-full` (all staged jobs; Paper 4 clips not staged, see fetch log).

## 2026-11-29: results (reported in each paper whatever their direction)
- Outputs merged with `kaggle_gpu/merge_full_out.py` (old Kaggle folder names remapped). 3D depth calibration implemented in `src/calibrate_rtm3d.py` exactly as specified above (Paper 6: 8 of 144 videos at the lower grid edge; sensitivity without them reported).
- **P1** (`analyze_rehab24.py --model rtmpose`, 1,150 pairs): side-view knee MAE 6.7–7.3°, frontal 60.6–66.8°, detection bias −4.8 to +1.1° → replicates.
- **P2** (`analyze_movi.py --rtm3d`, 7 subjects): disagreement still large → no view invariance replicates; but disagreement-error pattern changed (knee AUC 0.86 vs MediaPipe 0.58; shoulder abduction 0.62 vs 0.75) → partly replicates.
- **P3 gait** (`P3_EST=rtmpose analyze_gait.py --first10`, 648 passes): stride MAE 27.4 ms, ICC 0.97 (MediaPipe same subset 40.1 ms) → replicates. **P3 sway** (`P5_RTM=1 analyze_p5.py`): ρ 0.66 (MediaPipe B1 0.65), stand/sit ratio 1.5 (1.8) → replicates.
- **P5** (`rtmpose_check.py`, 964 units): BA 0.56, κ vs reference 0.26 (0.12–0.41), 37% flips (MediaPipe 2D 0.57, 0.35, 33%) → replicates.
- **P6** (`P7_MP=rtm3d analyze_p7.py`): P − B2 MAE −0.97 (−1.52 to −0.43), no pipeline beats B0, bias +0.70 at 3 Hz to −3.69 unfiltered, τ 0.61 → replicates.
- **P4**: clips not staged on Kaggle (archive could not be fetched); not run. **P7**: pending its own analysis.
