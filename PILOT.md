# DispCov-MOT pilot: does per-object stereo-disparity covariance beat a range heuristic?

Status: **pre-registration** (written and committed before any pilot experiment was run).
Results, figure and verdict are appended below the line "Results" after the runs.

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

(to be filled after the runs)
