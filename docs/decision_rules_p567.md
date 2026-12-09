# Go / improve / drop rules for Papers 5–7 (fixed 2026-11-17, before any outcome was seen)

The user's instruction was "make sure we get good results, or improve, or drop the idea". This document fixes in advance:
- what counts as a good result
- which improvements are allowed if it isn't
- when an idea is dropped

This rules out tuning-until-significant (p-hacking).

## Integrity rules for any improvement
1. The pre-specified primary analysis is **always reported**, whatever its result.
2. At most **two** improvement rounds per paper. Each is chosen only from the pre-listed menu below, and each is logged in the plan (with date) **before** it is run.
3. Every improvement is labelled post hoc in the manuscript, and **every** variant tried is reported, not only the best.
4. No parameter is chosen on the reference (insole, mocap, IMU). Where a choice must be learned, it is learned inside training folds only.
5. A clear negative result is published as a negative result only if it is **informative** (narrow CI). Wide, uninformative CIs lead to a drop, not a re-framing.

## Paper 7: smoothness (SPARC) video vs IMU
- **GO:** proposed P has ICC lower 95% bound ≥ 0.30, **or** P beats the standard B2 with a paired CI excluding 0.
- **Improvement menu** (in order):
  - (i) wrist-speed signal instead of elbow angle
  - (ii) heavy model re-extraction for the 144 trials (about 1 h)
  - (iii) 2D image-plane elbow angle
- **Publish as negative:** all pipelines have ICC upper bound < 0.40 with narrow CIs (width ≤ 0.35), and none beats B0. The message is then "video SPARC is not valid for these tasks", which is still informative.
- **DROP:** CIs too wide to conclude (width > 0.5), or fewer than 100 analysable trials.

## Paper 6: decision fidelity, MediaPipe vs mocap classifiers
- **GO:** κ (best pre-specified MediaPipe model vs B2) estimated with CI width ≤ 0.5, **and** the reference classifier B2 beats majority (balanced-accuracy CI lower bound > 0.5). Without a meaningful reference, decision fidelity is meaningless.
- **Improvement menu:**
  - (i) per-exercise feature subsets defined from exercise biomechanics, decided before rerun
  - (ii) both-camera fusion (mean of the two cameras' probabilities)
- **DROP:**
  - B2 itself is at chance
  - or the κ CI spans more than 0.5
  - or the SISAP 2024 full text shows the same comparison

  (Pre-registered in `docs/paper_scope_boundaries.md` §8.)

## Paper 5: quiet-standing sway, video vs insole
- **GO:** Spearman ρ (P) lower 95% bound ≥ 0.30, **or** P beats B1 with a paired CI excluding 0.
- **Improvement menu:**
  - (i) frame-wise multi-landmark COM with head included
  - (ii) 1 Hz cut-off (sway power is mostly < 1 Hz), decided now as the single permitted filter change
  - (iii) longer trim (5 s)
- **Publish as negative:** P's ρ upper bound < 0.40 **and** SNR (STAND/SITDOWN) is precisely estimated (CI within ±0.5). The message is then "single-camera video cannot resolve quiet sway: it lies within X of the noise floor", which is informative.
- **DROP:** valid STAND trials < 45 of 65 even with heavy model + crop, or the insole COP is unusable (e.g. sumP near zero).

## After all three
Rate each paper as before (novelty, soundness, evidence, significance, clarity). Recommend submitting only those rated ≥ 7/10. The rest are kept as internal reports.
