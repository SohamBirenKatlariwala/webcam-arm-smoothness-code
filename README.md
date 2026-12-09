# Can a Webcam Measure Arm-Movement Smoothness? Filtering Effects and Validity

Code and result tables for the paper of the same title. Smoothness (SPARC) of daily upper-limb tasks computed from single-camera MediaPipe is compared with IMU-based OpenSim kinematics (VIDIMU, tasks A05-A13): the effect of low-pass filtering, a reference-free adaptive cut-off, and validity at the level of tasks and of people.

## Contents

| Path | What it is |
|---|---|
| `src/angles.py` | Joint-angle definitions, gap filling and filtering, shared by MediaPipe and mocap data. |
| `src/figstyle.py` | Shared figure style for all four papers (IEEE: 3.5 in single column, 7.16 in double column). |
| `src/extract_mediapipe.py` | Run MediaPipe PoseLandmarker (Tasks API) on a video and save per-frame landmarks. |
| `src/run_mp_jobs.py` | Generic MediaPipe job runner for Papers 5-7 (2026-11-17). |
| `src/extract_rtmpose.py` | Second-estimator extraction (pre-registered 2026-11-17, docs/second_estimator_plan.md). |
| `src/run_rtm_jobs.py` | Job runner for the second estimator (docs/second_estimator_plan.md). Mirrors each paper's MediaPipe job list (same videos, frame rates, keep patterns and crops) and writes to results/paperN/rtmpose[_3d]/... . Usage: python src/run_rtm_jobs.py STAGE [workers]   STAGE in p1 p3 p4 p5 p6 p8 p2_3d p7_3d |
| `src/calibrate_rtm3d.py` | Reference-free depth-scale calibration for RTMW3D output (docs/second_estimator_plan.md, fixed 2026-11-17). RTMW3D gives x, y in model-input pixels and a normalised depth z (not metric). For each video one factor s rescales z (z' = s*z), chosen on a log grid (10 to 2000, 200 values) to minimise the summed coefficient of variation across frames of four limb-length ratios: thigh, shank, upper arm and forearm (left and right averaged), each divided by the frame's summed length of all eight limbs. Uses the video only, never a reference. Usage: python src/calibrate_rtm3d.py <in_dir> <out_dir>   (writes the same npz with 'world' = calibrated x, y, s*z) |
| `src/paper6/analyze_p7.py` | Paper 7: movement smoothness (SPARC) of daily upper-limb tasks, MediaPipe video vs IMU-IK (VIDIMU A05-A13). Implements docs/analysis_plan_paper6.md v0.2-v0.3 (pipelines B0-B3, proposed P, ablations A1-A2). Outputs: results/paper6/{trials.csv, metrics.csv, comparisons.csv, cutoff_grid.csv, task_rank.csv} |
| `src/paper6/explore_person_level.py` | Paper 6, EXPLORATORY (post hoc, labelled as such in the paper): does averaging task-centred SPARC across a participant's trials order participants better than single trials do? Output: results/paper6/person_level.csv |
| `src/paper6/fig_example_trial.py` | Paper 6: illustrative speed profiles for one trial, chosen objectively as the unilateral trial whose absolute error under the proposed pipeline is the median of the 95 unilateral analysed trials. Also prints the adaptive cut-off by task. Output: figures/paper6/fig5_example.pdf/png ; results/paper6/cutoff_by_task.csv |
| `src/paper6/improve_r1_wrist.py` | Paper 7 improvement round 1 (plan v0.4, post hoc, logged before running): wrist-speed SPARC with the proposed processing, against the same IMU elbow SPARC reference and the task-mean baseline B0. Output: results/paper6/improve_r1.csv |
| `src/paper6/make_figures.py` | Paper 7 figures. Fig 1: agreement (ICC, MAE) of every pipeline with IMU SPARC. Fig 2: effect of the low-pass cut-off on bias and MAE. Fig 3: task-mean SPARC, video (proposed) vs IMU. Outputs: figures/paper6/*.pdf/png |
| `src/paper6/make_thumbs.py` | Paper 6 pipeline thumbnails (VIDIMU, CC BY 4.0; light face blur; MediaPipe skeleton drawn): first participant's first trial of drinking (A07, right), reaching up (A09) and tearing (A13), frame of largest MediaPipe elbow flexion on the moving side. Output: figures/paper6/thumb_{drink,reach,tear}.jpg |
| `src/paper6/page6_secondary.py` | Paper 6 (old P7): pre-specified secondary outcomes and sensitivity analysis not yet reported (docs/analysis_plan_paper6.md v0.2 'Evaluation metrics' and v0.1 'Sensitivity'), plus a Bland-Altman figure. No parameter is changed; pipelines are recomputed with the unchanged code of analyze_p7.py. Outputs: results/paper6/secondary.csv, results/paper6/sensitivity_vis90.csv, figures/paper6/fig4_bland_altman.pdf/png |
| `src/paper1/analyze_rehab24.py` | Paper 1, REHAB24-6 analysis (plan docs/analysis_plan.md v0.3). (shared with a companion study; imported by this paper's scripts) |
| `docs/` | Pre-registered analysis plan(s) with dated amendments, written before outcomes were computed. |
| `results/` | Result tables (25 files: CSV, JSON, text summaries). Landmark files and videos are not included. |
| `data/<dataset>/` | Checksum manifests only (MD5/SHA-256 of the files we downloaded). The data are not included. |
| `models/SHA256SUMS` | SHA-256 of the MediaPipe Pose Landmarker model files used. |

Internal numbering: plans and script names still carry the working numbers used during the study (for example a script or plan titled 'Paper 6' or a runner stage `p6`). The README and the `Reproduce` steps below give the mapping used for this paper.

## Data (not included)

- **VIDIMU**: Zenodo record 15075076 (Martinez-Zarzuela et al., Sci. Data 2023, doi:10.1038/s41597-023-02554-9); licence: CC BY 4.0. Extract `dataset.zip`, `analysis.zip` and `videosmallsize.zip` into `data/vidimu/` (giving `dataset/`, `analysis/`, `videosmallsize/`).

Check the downloaded files against the manifests in `data/<dataset>/`. The datasets' licences do not allow redistribution of videos or derived per-frame data, so neither is included here.

MediaPipe models: download `pose_landmarker_lite.task`, `pose_landmarker_full.task` and `pose_landmarker_heavy.task` from the MediaPipe Pose Landmarker model page into `models/`, and check them against `models/SHA256SUMS` (the results were produced with these exact files).

## Reproduce

Python 3.12 (versions used are in `results/ENVIRONMENT.txt`).

```
pip install -r requirements.txt
python src/run_mp_jobs.py p7                  # MediaPipe on VIDIMU A05-A13 (also: p7_heavy)
python src/paper6/analyze_p7.py              # primary analysis
python src/paper6/improve_r1_wrist.py && python src/paper6/page6_secondary.py
python src/paper6/explore_person_level.py    # exploratory
python src/run_rtm_jobs.py p7_3d             # second estimator
python src/paper6/make_figures.py && python src/paper6/fig_example_trial.py
```

Run the commands from the repository root. Each script's docstring lists its options and outputs. MediaPipe runs skip outputs that already exist, so they can be restarted.

## Notes

- All bootstrap intervals use fixed seeds, so the analysis scripts regenerate the tables exactly from the same landmark files.
- Path columns in the result tables are relative to the repository root.
- No video frames are included. Figures that show people use frames with faces blurred and are produced only from the licensed data on your own machine.
