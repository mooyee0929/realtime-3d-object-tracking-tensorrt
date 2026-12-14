# DispCov-MOT pilot: does per-object stereo-disparity covariance beat a range heuristic?

Status: **finished — verdict KILL** (2026-12-13). The protocol and decision rule below were
committed (225a0da) before any pilot experiment was run; everything under "Results" was added
afterwards and the rule was not changed.

## Hypothesis

The camera-only KITTI tracker in this repository lifts each 2-D box to a BEV position from SGBM
stereo depth (or from the class height prior when stereo is missing or inconsistent) and feeds
the Kalman filter a measurement covariance R that is either constant (stereo branch, ray-aligned
along/across std fitted on train, then inflated x3) or analytic in the height prior.

H1 (DispCov-MOT): propagating each object's **own** disparity statistics (robust disparity
spread of the clustered pixels and the SGBM invalid-pixel fraction in the box) through the
stereo Jacobian dZ/dd = Z^2 / (f b) into a ray-aligned R, then conformally calibrating R per
range bin on the training sequences, gives (a) better-calibrated position uncertainty and (b)
better tracking than a **range-only heuristic** R (sigma_along^2 = a0^2 + a1^2 Z^4) calibrated
the same way. The claim being tested is that the per-object terms carry information beyond range.

The kill condition of the roadmap report (section "第 3 名：DispCov-MOT") is: *if the range
heuristic is already within about 0.5 HOTA (0.005) of the analytic + calibrated version, the
contribution reduces to tuning and the paper does not stand.* That condition is made precise below.

## Pre-registered protocol

Fixed before running:

- **Data.** KITTI tracking training set, AB3DMOT split already used by the repo: 10 train
  sequences (0000 0002 0003 0004 0005 0007 0009 0011 0017 0020) for every fit and calibration,
  11 validation sequences (0001 0006 0008 0010 0012 0013 0014 0015 0016 0018 0019) for scoring only.
- **Depth.** SGBM (primary, decision-relevant) and GMStereo Scene Flow weights (secondary,
  replication only). The GMStereo KITTI-2015 checkpoint is leaked (178 KITTI-2015 images are
  tracking frames, 82 in validation sequences) and is **not used anywhere**. Neither SGBM nor
  the Scene Flow model saw KITTI, so no sequence has to be excluded.
- **Point estimates are identical across all R variants**: the repo's SGBM late fusion
  (`results/improve/lift/sgbm/params.txt`: mode cluster, extent offset model, consistency check
  0.15 x range against the height prior). Only the covariance changes in the primary comparison.
- **Fit data.** Train sequences with labelled 2-D boxes (Car, Pedestrian, Cyclist, height
  >= 25 px), box edges jittered with Gaussian 2 px noise (seed 0), because the detector was
  fine-tuned on these sequences and its boxes there are near-perfect (no cached train detections).
- **Covariance models**, all ray-aligned in BEV (along = radial direction of the measurement,
  across = perpendicular), fitted separately per source (stereo / height prior) and class group
  (car / pedestrian+cyclist) by Gaussian maximum likelihood on train:
  - `M0 repo`: the shipped covariances (stereo constant x3, height prior analytic).
  - `M1 fixed`: constant diag(a^2, c^2).
  - `M2 range`: sigma_along^2 = a0^2 + a1^2 Z^4, sigma_across^2 = c0^2 + c1^2 Z^2.
  - `M3 dispcov` (stereo source; height-prior source uses M2):
    sigma_along^2 = a0^2 + (Z^2/(f b))^2 (s_m^2 + beta * MADd^2) (1 + gamma * rho),
    where MADd = 1.4826 x MAD of the disparities f b / z of the clustered pixels, rho = fraction
    of invalid depth pixels in the shrunk box; sigma_across^2 as in M2.
  - `+cal`: split-conformal scale per (source, class group, range bin <20 / 20-40 / >=40 m):
    R <- s R with s = q_hat / chi2_2(0.90), q_hat the ceil((n+1) 0.9)-th smallest squared
    Mahalanobis error on train. Applied to M2 and M3 (`M2cal`, `M3cal`); M2 and M3 without it
    are ablations.
- **Calibration metrics (val)**, per class group and range bin, on (i) labelled boxes, (ii)
  labelled boxes + 2 px jitter, (iii) TensorRT FP16 detections matched to labels at IoU >= 0.5:
  coverage of the 90% Mahalanobis ellipse (target 0.90), mean Gaussian NLL of the BEV error
  (nats/detection), ANEES (mean d^2 / 2), and Spearman correlation between predicted
  sigma_along and |along-ray error| within each range bin (stereo-source boxes).
- **Tracking.** Cached TensorRT FP16 detections on the 11 val sequences; the repo's retuned
  filter (`--lift height --low-score-thr 0.3 --accel-std 4.0 --score-thr 0.5`) for every
  variant, no tuning on val. Metrics:
  - TrackEval Kitti2DBox HOTA / AssA / IDSW for car and pedestrian (the repo benchmark; it scores
    2-D boxes, so positions reach it only through association);
  - **BEV-HOTA / BEV-MOTA / BEV-IDSW**: the same TrackEval HOTA / CLEAR code and the same
    Kitti2DBox preprocessing (distractors, ignore regions), but similarity =
    max(0, 1 - d / (2 r)) with d the BEV distance between the track's output position and the
    labelled 3-D location, r = 2 m (car) and 1 m (pedestrian); CLEAR's 0.5 threshold is d < r.
  - Paired bootstrap over the 11 val sequences (1000 resamples, seed 0) for every difference.

## Pre-registered decision rule

Primary contrast: **M3cal minus M2cal**, SGBM, val, TensorRT FP16 detections. Four tracking
deltas: Delta HOTA car, Delta HOTA ped, Delta BEV-HOTA car, Delta BEV-HOTA ped.

- **KILL** if every one of the four deltas is < +0.005 (the range heuristic is within 0.5 HOTA
  points everywhere), *or* if `M1 fixed` is already consistent (val 90% coverage within
  +-5 pp in every car range bin with n >= 50, TensorRT detections) so there is no problem to fix.
- **GO** if both
  1. at least one of the four deltas is >= +0.005 with its bootstrap 95% CI lower bound > 0, and
  2. M3cal improves val mean NLL over M2cal by >= 0.02 nats/detection on stereo-source
     detections (TensorRT detections) for that class, i.e. the per-object terms carry
     information beyond range, not just a tracker side effect.
- **INCONCLUSIVE** otherwise (e.g. a delta >= 0.005 whose CI includes 0, or a tracking gain with
  no NLL gain).

GMStereo (Scene Flow) results are reported as a replication and do not enter the rule. The
secondary analysis (product fusion of stereo and height prior with the calibrated covariances,
instead of late selection) is exploratory and does not enter the rule either.

## Results

### Verdict: KILL

Both pre-registered KILL conditions hold, and GO condition 2 fails as well:

1. **All four primary deltas (M3cal − M2cal, SGBM) are negative**, so none reaches +0.005.

   | metric | car Δ [95% CI] | pedestrian Δ [95% CI] |
   |---|---|---|
   | HOTA (TrackEval 2-D) | −0.0049 [−0.0180, +0.0022] | −0.0115 [−0.0283, −0.0051] |
   | BEV-HOTA | −0.0012 [−0.0051, +0.0033] | −0.0107 [−0.0314, +0.0013] |

2. **A fitted fixed R is already consistent at the 90% level for cars.** With M1, val 90% coverage
   on TensorRT detections is 0.90 / 0.93 / 0.89 in the <20 / 20–40 / ≥40 m bins (n = 2648 /
   3784 / 671). All three are within ±5 pp, so this KILL branch fires too.
3. **NLL gain is below the 0.02 nats threshold.** M3cal vs M2cal on stereo-source TensorRT
   detections: car 2.081 vs 2.089 (−0.008 nats); pedestrian 1.801 vs 0.835 (worse).

The GMStereo (Scene Flow) replication agrees. Every M3 − M2 delta is within ±0.002 HOTA, and ML
sets the per-object disparity-spread weight to about 0 for cars (exp(θ4) ≈ 1e-14).

The roadmap's concern was that the contribution would reduce to tuning. That is the outcome: the
per-object disparity terms add no tracking signal beyond range. Whatever there is to gain comes
from fitting R per depth source at all, not from the stereo Jacobian.

### Setup as run

- **Code.**
  - `cpp/apps/track_dets.cpp`: `--dump-meas` and `--meas-file` options.
  - `cpp/src/lidar.cpp`: cluster 1/z median and MAD, and the valid-pixel count in the box.
  - `scripts/pilot_dispcov.py`: dump → fit → calib → track.
  - `scripts/pilot_dispcov_figure.py`.
- **Outputs:** `results/pilot_dispcov/{fits,calibration,tracking,extra}.json`.
- **Regression check.** M0_repo (the shipped tracker with no `--meas-file`, run through the
  modified binary) reproduces the repo's numbers exactly: car HOTA 0.6852 with SGBM and 0.6992
  with GMStereo-SF, the same as `tuned_depth_fusion_*` in `results/improve/tracker_ablation.json`.
- **Data volume.** 86 dump runs (2 depth sources × (10 train + 3 × 11 val)) and 14 × 11 tracker
  runs. Train fit: 7,721 car and 1,352 ped/cyclist stereo-source boxes (SGBM).
- **Deviations from the plan, none affecting the rule.**
  - The CPU Slurm job sat pending on `cse595f26_class` because other agents' jobs used up the
    account's 2-running-job limit (`AssocMaxJobsLimit`). I cancelled it and ran the pilot
    `nice -n 19` with 2 threads on the login node instead.
  - The `cse595f26_class` scratch allocation returned ENOSPC, so the work directory is
    `/home/fsyang/pilots/dispcov_work` (142 MB of cache, safe to delete).

### Tracking (val, 11 sequences, TensorRT FP16 detections, retuned filter)

SGBM:

| variant | car HOTA | car AssA | car IDSW | ped HOTA | ped IDSW | BEV-HOTA car | BEV-MOTA car | BEV-HOTA ped |
|---|---|---|---|---|---|---|---|---|
| M0 shipped R | 0.685 | 0.711 | 158 | 0.441 | 346 | 0.444 | 0.196 | 0.519 |
| M1 fixed | 0.682 | 0.713 | 207 | 0.449 | 304 | 0.491 | 0.310 | 0.525 |
| M2 range | 0.681 | 0.706 | 186 | **0.465** | **301** | 0.498 | 0.311 | 0.552 |
| M2cal | 0.688 | 0.721 | 182 | 0.460 | 324 | 0.504 | 0.313 | 0.552 |
| M3 dispcov | 0.678 | 0.701 | 189 | 0.453 | 313 | 0.496 | 0.306 | 0.542 |
| M3cal | 0.683 | 0.711 | 181 | 0.449 | 326 | 0.503 | 0.316 | 0.541 |
| F2cal (exploratory) | **0.696** | **0.738** | **125** | 0.463 | 315 | **0.537** | **0.360** | 0.553 |
| F3cal (exploratory) | 0.696 | 0.737 | 131 | 0.455 | 320 | 0.534 | 0.357 | 0.551 |

GMStereo (Scene Flow), replication:

| variant | car HOTA | car IDSW | ped HOTA | BEV-HOTA car | BEV-HOTA ped |
|---|---|---|---|---|---|
| M0 shipped R | 0.699 | 129 | 0.441 | 0.451 | 0.516 |
| M2cal | 0.695 | 130 | 0.452 | 0.493 | 0.536 |
| M3cal | 0.694 | 133 | 0.452 | 0.493 | 0.535 |
| F2cal | 0.699 | 106 | 0.457 | 0.517 | 0.534 |
| F3cal | 0.699 | 106 | 0.454 | 0.517 | 0.528 |

Other contrasts, SGBM (Δ HOTA with 95% CI):

| contrast | car | ped | BEV car | BEV ped |
|---|---|---|---|---|
| M3 − M2 (both uncalibrated) | −0.003 [−0.007, +0.000] | −0.012 [−0.043, +0.000] | −0.001 [−0.006, +0.003] | −0.009 [−0.037, +0.001] |
| M2cal − M0 shipped | +0.002 [−0.002, +0.008] | +0.019 [−0.015, +0.028] | **+0.060 [+0.040, +0.103]** | +0.033 [−0.036, +0.052] |
| F2cal − M0 shipped (exploratory) | **+0.011 [+0.001, +0.019]** | +0.022 [−0.018, +0.033] | **+0.092 [+0.069, +0.136]** | +0.034 [−0.032, +0.048] |

### Calibration (val)

![calibration, SGBM](results/pilot_dispcov/calibration_sgbm.png)

*Top: coverage of the 90% Mahalanobis ellipse by range bin, all detections that reach the
tracker (TensorRT FP16, matched to labels). Bottom: empirical against nominal coverage on
stereo-source detections. GMStereo version: `results/pilot_dispcov/calibration_gm_sceneflow.png`.*

Stereo-source boxes, SGBM. Each cell is mean NLL (nats) / 90% coverage:

| split | class | M0 shipped | M1 fixed | M2 range | M3 dispcov | M2cal | M3cal |
|---|---|---|---|---|---|---|---|
| labelled boxes | car | 2.90 / 0.98 | 2.23 / 0.90 | 2.28 / 0.90 | 2.27 / 0.90 | 2.31 / 0.90 | 2.33 / 0.90 |
| labelled boxes | ped | 0.99 / 0.94 | **0.39** / 0.92 | 0.87 / 0.89 | 0.86 / 0.88 | 1.60 / 0.86 | 1.69 / 0.82 |
| TensorRT dets | car | 2.88 / 0.98 | 2.16 / 0.92 | 2.10 / 0.92 | **2.07** / 0.92 | 2.09 / 0.92 | 2.08 / 0.91 |
| TensorRT dets | ped | 0.60 / 0.97 | **0.04** / 0.96 | 0.35 / 0.94 | 0.87 / 0.93 | 0.84 / 0.93 | 1.80 / 0.89 |

What the calibration results show:

- **The shipped R is inconsistent, but the problem is the height-prior branch, not stereo.**
  - Over all car detections, 90% coverage is 0.55 at <20 m, and mean NLL is 359 nats because the
    analytic height-prior covariance is far too small.
  - The stereo branch is over-covered instead: 0.98, after the ×3 inflation.
  - Any fitted R removes most of this: M1, M2 and M3 all reach 0.89–0.93.
- **Per-object disparity terms barely rank errors.** Spearman ρ between predicted σ_along and
  |along-ray error| within each range bin (SGBM, TensorRT detections; M2 → M3):

  | class | <20 m | 20–40 m | ≥40 m |
  |---|---|---|---|
  | car | 0.03 → 0.17 | 0.43 → 0.43 | 0.32 → 0.21 |
  | pedestrian | −0.34 → −0.28 | 0.33 → 0.14 | – |

  The only gain is for near cars, where the error is dominated by the centre-offset model rather
  than by disparity noise.
- **Why the method fails: errors come from the geometry model, not the disparity.**
  - The fitted car model is σ_along² ≈ 0.50 m² + 5e-6·Z⁴. Its residual is the mismatch between
    the visible surface and the box centre, plus clusters on the wrong surface.
  - ML gives the MAD term a weight near 0. For pedestrians it gives weight only to the
    invalid-pixel fraction (exp(θ5) ≈ 13), and that does not transfer to validation.
- **The errors are heavy-tailed.**
  - Every Gaussian model is over-covered at low nominal levels and near-correct at 90% (bottom
    panels).
  - For pedestrians, the conformal step (scale 0.6–0.8 per bin on train) shrinks R and raises
    validation NLL.
  - A plain fixed R has the best pedestrian NLL.

### Exploratory finding worth keeping (outside the decision rule)

Fusing the stereo and height-prior estimates as a Gaussian product with *calibrated* range-model
covariances (F2cal), instead of the repo's late selection, beats the shipped SGBM tracker:

- car HOTA 0.685 → 0.696 (CI +0.001 to +0.019);
- car ID switches 158 → 125;
- car BEV-HOTA 0.444 → 0.537 (CI +0.069 to +0.136).

It is also above the shipped tracker without stereo (car HOTA 0.692). This is the
"fit the filter noise per depth source" step that the README lists under Limitations. It is a
good engineering change for the repo, but it is not a method paper and does not need DispCov
(F3cal ≈ F2cal). The result is post hoc, from one configuration, and the 2-D HOTA interval only
just excludes 0.

### Limitations of this pilot

- **Fit data.** The train fit uses labelled boxes with 2 px jitter, because there are no detector
  outputs on train and the detector was fine-tuned there. As a result, pedestrian coverage on
  validation TensorRT detections falls below target after conformal scaling (0.89 for M3cal).
- **Disparity statistics** come from the cached depth maps: every 2nd pixel, cm quantisation.
  The invalid fraction mixes SGBM left-right/uniqueness failures with out-of-range depth.
  Recomputing them from full-resolution SGBM disparity, with its own validity mask, would be
  cleaner. But ML already sets the MAD term near 0, so a large effect is unlikely.
- **Untested variants.**
  - inverse-depth state (method step 5);
  - a heavy-tailed (Student-t) measurement model;
  - the CalibTrack-style learned head.
  The pilot rules out the core claim (analytic per-object stereo R beats a calibrated range
  heuristic), not every uncertainty-aware tracker.

### Compute used

| account / resource | use |
|---|---|
| `cse595f26_class`, standard (CPU) | 1 job submitted (979880). It never started (`AssocMaxJobsLimit`) and was cancelled: 0 core-h |
| `cse595f26_class`, GPU | 0 V100-h (budget 2) |
| login node, `nice -n 19`, 2 threads | ≈ 9 CPU-min: build of `track_dets`, a 5-sequence smoke test, the full run (326 s wall, 413 s user CPU) and the bootstrap re-score |
| `eecs504s001w26`, `cse583w26_class`, `cse584f26_class` | not used (cached depth maps on `cse584f26_class` scratch were only read) |

Reproduce: `sbatch slurm/pilot_dispcov.sbatch` (or `python scripts/pilot_dispcov.py all`), then
`python scripts/pilot_dispcov_figure.py --src sgbm`.
