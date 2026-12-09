# Pre-defined analysis plan: Paper 7 (movement smoothness of daily upper-limb tasks from video vs IMU)

Version 0.1, 2026-11-17. Drafted before any outcome was computed.

**Exposure disclosed by the scout:** descriptive SDs of the IMU elbow angle per task (moving arm median 13.6–22.7°, idle arm < 2°) were printed to identify the moving arm. No smoothness or agreement statistic was computed.

**Status:** draft. It depends on the user approving the revised scope rule (`docs/paper_scope_boundaries.md` §7).

## Working title
Video-Derived Smoothness of Daily Arm Movements Depends More on Filtering Than on Movement

The final wording will follow the result; the title must not prejudge the outcome.

## Data
- VIDIMU (CC BY 4.0), **upper-limb activities A05–A13 only**: 144 trials, 16 subjects, 640×480 video.
- IMU-based OpenSim inverse kinematics at 50 Hz (`elbow_flex`, `arm_flex`).
- Moving arm by task:
  - right: A05, A07, A11
  - left: A06, A08, A12
  - bilateral: A09, A10, A13 (both arms analysed, averaged)
- Paper 1 uses only A01–A04 (lower limb). This paper reports no joint-angle accuracy.

## Synchronisation
- The validated true-frame-rate time base from Paper 1 (frame count / IMU duration).
- **Pre-specified exclusion:** implied fps outside [29, 31.5], which affects S41_A11_T02, S41_A13_T02, S42_A13_T02, S48_A10_T02 and S55_A13_T02.

## Research questions
- **RQ1 (primary):** Does trial-level spectral arc length (SPARC) of the moving elbow agree between MediaPipe and IMU-IK?
- **RQ2:** How does agreement depend on the low-pass cut-off? Pre-specified grid: 3, 4, 6, 8 Hz and unfiltered.
- **RQ3:** Does video preserve the ranking of tasks by smoothness?

## Signals and metrics
- **MediaPipe** (v0.10.35, full model, native resolution, true-fps timestamps):
  - elbow flexion angular velocity from 3D world landmarks (primary)
  - wrist speed from 2D landmarks normalised by shoulder width (secondary)
- **IMU:** derivative of `elbow_flex`.
- **Metrics:**
  - SPARC (primary), with standard parameters: amplitude threshold 0.05, cut-off 10 Hz, zero-padding 4
  - number of velocity peaks
  - movement duration (velocity above 10% of peak)

## Statistics
- **RQ1:** ICC(A,1) and Bland–Altman for repeated measures on SPARC at the primary cut-off (6 Hz, matching the other papers' processing), with a participant bootstrap (10,000).
- **Baseline:** each trial is assigned the training-subjects' mean IMU SPARC for its task (leave-one-subject-out). Video must beat it to show subject-level information.
- **RQ2:** the same statistics at each cut-off, reported descriptively; no cut-off chosen post hoc as "best".
- **RQ3:** Kendall's τ between task rankings by mean SPARC, with a participant bootstrap.
- **Sensitivity:** exclude trials with < 90% valid frames; wrist-speed SPARC as the alternative signal.

## Risks
- IMU-IK is not a gold standard.
- Frontal and oblique views with small persons (about 150–250 px), and the elbow moves in depth.
- Shared dataset with Paper 1, disclosed in cover letters.

## Compute
About 103k frames at 480p, under 1.5 h.

---
## v0.2 (2026-11-17, before any outcome): pipelines compared, metrics and statistics
Scope rule approved by the user (§7 of the scope document).

### Pipelines (SPARC of the moving elbow, compared with IMU-IK SPARC)
| ID | Pipeline | Role |
|---|---|---|
| B0 | Task-mean predictor: training subjects' mean IMU SPARC for the task (LOPO) | No-information baseline |
| B1 | MediaPipe 3D world elbow angle, unfiltered | Naive pipeline |
| B2 | Same, zero-lag 4th-order Butterworth at 6 Hz | **Standard baseline** |
| B3 | Same, Savitzky–Golay (2nd order, 0.25 s window) | Common alternative |
| **P** | **Visibility-gated, adaptively filtered**: frames with elbow, shoulder or wrist visibility < 0.5 set to missing and interpolated (≤ 0.2 s); per-trial Butterworth cut-off chosen by Winter's residual analysis on the **video signal itself** (search 2–10 Hz) | **Proposed** |
| A1, A2 | P without visibility gating; P with a fixed 6 Hz cut-off (gating only) | Ablations |

No parameter is chosen using the IMU reference. RQ2's cut-off grid (3/4/6/8 Hz) remains a descriptive sensitivity analysis.

### Evaluation metrics
- **Primary:** ICC(A,1) of trial SPARC between video and IMU.
- **Secondary:**
  - MAE and Bland–Altman bias and 95% LoA (repeated measures) of SPARC
  - Spearman ρ
  - MAE of the number of velocity peaks
  - Kendall τ of task ranking (RQ3)
  - percentage of trials within the IMU between-trial SD

### Statistics
- Participant bootstrap (10,000); trials are nested in subjects.
- **Primary comparison:** P vs B2, as the paired bootstrap difference in ICC and in MAE.
- Secondary comparisons (P vs B1/B3/ablations; all vs B0): Holm-adjusted.
- Wrist-speed SPARC is the sensitivity analysis.

## v0.3 (2026-11-17, implementation details fixed while writing `src/paper6/analyze_p7.py`, before its first run)
- **Reference:**
  - IMU-IK `elbow_flex_{r,l}` at 50 Hz, low-passed at 6 Hz (zero-lag 4th order), then differentiated.
  - Speed = |angular velocity| (deg/s).
  - Row 0 of each .mot (placeholder pose) dropped.
- **Moving arm, IMU side:** the task definition (A05/A07/A11 right; A06/A08/A12 left; A09/A10/A13 both, SPARC averaged).
- **Moving arm, video side:** for unilateral tasks, the MediaPipe arm with the larger elbow-angle SD in that trial. This is video-only and robust to left/right labelling or mirroring. For bilateral tasks, both arms are averaged.
- **SPARC:** Balasubramanian et al. definition on the speed profile (pad level 4, fc 10 Hz, amplitude threshold 0.05).
- **Velocity peaks:** find_peaks with prominence ≥ 10% of the trial maximum.
- **Residual analysis (P):**
  - residual RMS(raw − filtered) over cut-offs 2–10 Hz in 0.5 Hz steps
  - a line is fitted to the residuals at 7–10 Hz; the cut-off is the lowest one whose residual is ≤ that line's intercept
- **Gaps:** linear interpolation of gaps up to 0.2 s.
- **Exclusions:** implied fps outside [29, 31.5]; trials with < 80% detected frames.
- **MAE:** averaged within participant, then across participants.
- **Bootstrap:** participants resampled (10,000; seed 20261117). The ICC and MAE of each resample are computed on all trials of the resampled participants.
- **Holm adjustment:** two-sided bootstrap p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)) over the secondary family.

## v0.4 (2026-11-17): improvement round 1 of 2 (decision_rules_p567.md), logged BEFORE running
- **Primary result** (to be reported regardless): P beat B2 in MAE (−0.67 [−0.94, −0.40]) but not in ICC. No video pipeline beat the task-mean baseline B0.
- **Round 1** (menu item i): the same proposed processing (visibility gating, residual-analysis cut-off) applied to **wrist speed**:
  - 2D wrist position normalised by median shoulder width
  - x and y filtered with the cut-off from residual analysis on x
  - moving arm selected as before (larger wrist path for unilateral tasks)
  - compared with the same IMU elbow SPARC reference and B0
  - labelled post hoc; reported alongside the primary result
- **Round 1 result** (reported in the paper): wrist-speed SPARC ICC 0.26 [0.10, 0.51], MAE 2.72; worse than the elbow-angle P (MAE +0.51 [0.25, 0.76]). Not adopted.

## v0.5 (2026-11-17): improvement round 2 of 2, logged BEFORE running
Menu item (ii): re-extract the 144 trials with the **heavy** model (otherwise identical) and recompute every pipeline (B0–B3, P, A1, A2) with unchanged code and parameters. This is the last permitted round; after it the paper is decided under decision_rules_p567.md.
- **Round 2 result** (2026-11-26), reported in the paper:
  - Heavy-model P: ICC 0.32 [0.12, 0.62]; MAE 1.98 [1.45, 2.64].
  - P−B2 MAE −1.19 [−1.61, −0.79]; τ 0.72 [0.28, 0.83].
  - P−B0 MAE +0.15 [−0.20, 0.55].
  - Decision under decision_rules_p567: GO is already met by P beating B2. The primary analysis stays on the full model. The heavy-model result is reported as the final improvement round. No further rounds.

## v0.6 (2026-11-28): remaining pre-specified outcomes, sensitivity analysis and one exploratory analysis (reported in the paper)
- **Pre-specified secondary outcomes now computed** (`src/paper6/page6_secondary.py`, seed 20261128): pooled Spearman ρ (already in metrics.csv) and % of trials with |error| ≤ IMU between-trial SD. The plan did not say pooled or per-task SD, so both are reported: P 85.6% / 61.9%, B2 72.7% / 48.2%, B0 88.5% / 74.1%.
- **Pre-specified sensitivity (v0.1, < 90% valid frames):** "valid" was operationalised when the analysis was run, after the primary results, as visibility ≥ 0.5 for shoulder, elbow and wrist of the analysed arm (the gating rule). 20 of 139 trials were excluded. MAE P 2.15, B2 2.91, B0 1.96; conclusions unchanged.
- **Bland–Altman figure** (fig4) and an **illustrative trial** (fig5; the unilateral trial with median P error, chosen objectively).
- **Exploratory, NOT pre-specified** (`src/paper6/explore_person_level.py`): participant means of task-centred SPARC, Spearman ρ across 16 participants. P 0.37 [−0.20, 0.80], B2 0.51 [−0.08, 0.89]. Inconclusive; labelled post hoc in the paper. It does not change any decision.
