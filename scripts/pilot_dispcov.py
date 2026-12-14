"""DispCov-MOT pilot (see PILOT.md for the pre-registered protocol).

Stages (run in order; every stage caches its output under --work):
  dump   run track_dets with --dump-meas: train (labelled boxes + 2 px jitter), val (labelled
         boxes, labelled boxes + jitter, TensorRT FP16 detections) for SGBM and GMStereo-SF.
  fit    fit the covariance models (M1 fixed, M2 range, M3 dispcov) on train by Gaussian ML,
         then the split-conformal scale per (source, class group, range bin).
  calib  calibration metrics on val (coverage, NLL, ANEES, Spearman), JSON + figure.
  track  write per-detection measurement files for every variant, run the tracker on the val
         TensorRT detections, score TrackEval 2-D HOTA and BEV-HOTA, paired bootstrap.

    python scripts/pilot_dispcov.py all --out results/pilot_dispcov
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from rt3d.kitti import TRACKING_TRAIN_SEQS, TRACKING_VAL_SEQS  # noqa: E402

TRAIN = sorted(TRACKING_TRAIN_SEQS)
VAL = sorted(TRACKING_VAL_SEQS)
KITTI = Path(os.environ.get("KITTI_TRAINING",
                            "/scratch/cse584f26_class_root/cse584f26_class/fsyang/kitti/tracking/training"))
DEPTH = Path("/scratch/cse584f26_class_root/cse584f26_class/fsyang/rt3d_improve/depth")
SOURCES = ("sgbm", "gm_sceneflow")  # gm_kitti15 is leaked: never used
TRACKER = "--lift height --low-score-thr 0.3 --accel-std 4.0 --score-thr 0.5"
STD_SCALE = 3.0  # repo's --lidar-std-scale
CHI2_90 = float(chi2.ppf(0.9, 2))
BINS = ((0, 20), (20, 40), (40, 1e9))
BIN_NAMES = ("<20m", "20-40m", ">=40m")
GROUPS = {"car": (0,), "ped": (1, 2)}  # class groups for fitting (repo: cyclists use ped params)
CLASSES = {"car": 0, "pedestrian": 1, "cyclist": 2}
COLS = ("frame idx cls score status x1 y1 x2 y2 cam_ok cam_x cam_y cam_cxx cam_cxy cam_cyy st_ok "
        "st_x st_y n_valid_box n_cluster n_grid inv_z_med inv_z_mad used_stereo gt_ok gt_x gt_y "
        "track_id occluded").split()


def repo_params(src: str) -> list[str]:
    return (ROOT / "results/improve/lift" / src / "params.txt").read_text().split()


# ----------------------------------------------------------------------------- dump
def run_dump(a, src: str, split: str, seq: str) -> None:
    out = Path(a.work) / "dump" / src / split
    trk = Path(a.work) / "tracks" / src / "M0_repo" / "data" if split == "val_trt" else out / "trk"
    out.mkdir(parents=True, exist_ok=True)
    trk.mkdir(parents=True, exist_ok=True)
    dets = Path(a.work) / "dets" / f"{seq}.txt" if split == "val_trt" else KITTI / "label_02" / f"{seq}.txt"
    cmd = [a.track_bin, "--dets", str(dets), "--calib", str(KITTI / "calib" / f"{seq}.txt"),
           "--oxts", str(KITTI / "oxts" / f"{seq}.txt"), "--out", str(trk / f"{seq}.txt"),
           "--depth-file", str(DEPTH / src / f"{seq}.u16"), *TRACKER.split(), *repo_params(src),
           "--dump-meas", str(out / f"{seq}.txt")]
    if split.endswith("_jit"):
        cmd += ["--oracle-noise", "2", "--seed", "0"]
    subprocess.run(cmd, check=True, capture_output=True)


def stage_dump(a) -> None:
    jobs = [(s, "train_jit", q) for s in SOURCES for q in TRAIN]
    jobs += [(s, sp, q) for s in SOURCES for sp in ("val_or", "val_jit", "val_trt") for q in VAL]
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: run_dump(a, *j), jobs))
    print(f"dump: {len(jobs)} runs")


def load_dump(work: str, src: str, split: str, seqs: list[str]) -> dict:
    parts = []
    for i, s in enumerate(seqs):
        x = np.loadtxt(Path(work) / "dump" / src / split / f"{s}.txt", comments="#", ndmin=2)
        parts.append(np.hstack([x, np.full((len(x), 1), int(s))]))
    x = np.vstack(parts)
    d = {c: x[:, i] for i, c in enumerate(COLS)}
    d["seq"] = x[:, -1].astype(int)
    for c in ("frame", "idx", "cls", "status", "cam_ok", "st_ok", "used_stereo", "gt_ok", "track_id"):
        d[c] = d[c].astype(int)
    return d


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def attach_gt_trt(trt: dict, gt: dict) -> None:
    """GT BEV position of each TensorRT detection: same class, Hungarian on image IoU >= 0.5."""
    from scipy.optimize import linear_sum_assignment

    n = len(trt["frame"])
    trt["gt_ok"] = np.zeros(n, int)
    trt["gt_x"] = np.zeros(n)
    trt["gt_y"] = np.zeros(n)
    trt["gt_h"] = np.zeros(n)
    gkey = {}
    for i in np.where((gt["gt_ok"] == 1) & (gt["cls"] >= 0))[0]:
        gkey.setdefault((gt["seq"][i], gt["frame"][i], gt["cls"][i]), []).append(i)
    tkey = {}
    for i in np.where(trt["cls"] >= 0)[0]:
        tkey.setdefault((trt["seq"][i], trt["frame"][i], trt["cls"][i]), []).append(i)
    for k, ti in tkey.items():
        gi = gkey.get(k)
        if not gi:
            continue
        box = lambda d, ix: np.stack([d[c][ix] for c in ("x1", "y1", "x2", "y2")], 1)  # noqa: E731
        m = iou_matrix(box(trt, ti), box(gt, gi))
        r, c = linear_sum_assignment(-m)
        for rr, cc in zip(r, c):
            if m[rr, cc] >= 0.5:
                t, g = ti[rr], gi[cc]
                trt["gt_ok"][t] = 1
                trt["gt_x"][t], trt["gt_y"][t] = gt["gt_x"][g], gt["gt_y"][g]
                trt["gt_h"][t] = gt["y2"][g] - gt["y1"][g]


def features(d: dict) -> dict:
    """Per-box measurement actually used by the tracker, ray frame, errors and DispCov stats."""
    st = d["used_stereo"] == 1
    lifted = (d["status"] >= 0) & (st | (d["cam_ok"] == 1))
    px = np.where(st, d["st_x"], d["cam_x"])
    py = np.where(st, d["st_y"], d["cam_y"])
    r = np.hypot(px, py)
    dirx, diry = px / np.maximum(r, 1e-6), py / np.maximum(r, 1e-6)
    ex, ey = px - d["gt_x"], py - d["gt_y"]
    f = dict(lifted=lifted, stereo=st & lifted, px=px, py=py, r=r, dirx=dirx, diry=diry,
             ea=ex * dirx + ey * diry, ec=-ex * diry + ey * dirx,
             mad=1.4826 * d["inv_z_mad"],
             rho=np.clip(1 - d["n_valid_box"] / np.maximum(d["n_grid"], 1), 0, 1),
             cls=d["cls"], grp=np.where(d["cls"] == 0, 0, 1),
             cam_cxx=d["cam_cxx"], cam_cxy=d["cam_cxy"], cam_cyy=d["cam_cyy"])
    if "gt_h" not in d:
        d["gt_h"] = d["y2"] - d["y1"]
    f["eval"] = lifted & (d["gt_ok"] == 1) & (d["gt_h"] >= 25) & (d["cls"] >= 0)
    # camera (height-prior) branch on its own, for product fusion
    rc = np.hypot(d["cam_x"], d["cam_y"])
    f.update(cam=(d["status"] >= 0) & (d["cam_ok"] == 1), cx=d["cam_x"], cy=d["cam_y"], rc=rc,
             cdirx=d["cam_x"] / np.maximum(rc, 1e-6), cdiry=d["cam_y"] / np.maximum(rc, 1e-6))
    return f


# ----------------------------------------------------------------------------- models
def variances(model: str, th: np.ndarray, r, mad, rho):
    e = np.exp
    if model == "M1":
        va = np.full_like(r, e(2 * th[0]))
        vc = np.full_like(r, e(2 * th[1]))
    elif model == "M2":
        va = e(2 * th[0]) + e(2 * th[1]) * r ** 4
        vc = e(2 * th[2]) + e(2 * th[3]) * r ** 2
    elif model == "M3":
        va = e(2 * th[0]) + r ** 4 * (e(2 * th[1]) + e(th[4]) * mad ** 2) * (1 + e(th[5]) * rho)
        vc = e(2 * th[2]) + e(2 * th[3]) * r ** 2
    else:
        raise ValueError(model)
    return va, vc


NPAR = {"M1": 2, "M2": 4, "M3": 6}
INIT = {"M1": [0.0, -1.0], "M2": [-1.0, -6.0, -2.0, -4.0], "M3": [-1.0, -6.0, -2.0, -4.0, 0.0, 0.0]}


def nll(va, vc, ea, ec):
    return 0.5 * (ea ** 2 / va + ec ** 2 / vc + np.log(va) + np.log(vc)) + np.log(2 * np.pi)


def fit_model(model: str, r, mad, rho, ea, ec) -> list[float]:
    best = None
    for shift in (0.0, -1.0, 1.0):
        x0 = np.array(INIT[model]) + shift
        res = minimize(lambda th: nll(*variances(model, th, r, mad, rho), ea, ec).mean(), x0,
                       method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-9})
        res = minimize(lambda th: nll(*variances(model, th, r, mad, rho), ea, ec).mean(), res.x,
                       method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    return [float(v) for v in best.x]


def bin_of(r):
    return np.digitize(r, [20.0, 40.0])


def conformal_scale(d2: np.ndarray) -> float:
    n = len(d2)
    if n < 10:
        return 1.0
    k = min(n, int(np.ceil((n + 1) * 0.9)))
    return float(np.sort(d2)[k - 1] / CHI2_90)


def stage_fit(a) -> dict:
    fits = {}
    for src in SOURCES:
        d = load_dump(a.work, src, "train_jit", TRAIN)
        f = features(d)
        ok = f["eval"]
        fs = {}
        for gname, gi in (("car", 0), ("ped", 1)):
            for branch, m in (("stereo", ok & f["stereo"] & (f["grp"] == gi)),
                              ("camera", ok & ~f["stereo"] & (f["grp"] == gi))):
                args = (f["r"][m], f["mad"][m], f["rho"][m], f["ea"][m], f["ec"][m])
                for model in ("M1", "M2") + (("M3",) if branch == "stereo" else ()):
                    th = fit_model(model, *args)
                    va, vc = variances(model, np.array(th), *args[:3])
                    d2 = args[3] ** 2 / va + args[4] ** 2 / vc
                    b = bin_of(args[0])
                    scales = [conformal_scale(d2[b == k]) for k in range(3)]
                    fs[f"{src}/{gname}/{branch}/{model}"] = {
                        "theta": th, "n": int(m.sum()), "train_nll": float(nll(va, vc, *args[3:]).mean()),
                        "conformal_scale": scales, "n_per_bin": [int((b == k).sum()) for k in range(3)]}
            # camera branch on every box (for product fusion), M2 form
            mc = (d["status"] >= 0) & (d["cam_ok"] == 1) & (d["gt_ok"] == 1) & (f["grp"] == gi) & \
                 ((d["y2"] - d["y1"]) >= 25)
            ex, ey = f["cx"][mc] - d["gt_x"][mc], f["cy"][mc] - d["gt_y"][mc]
            ea = ex * f["cdirx"][mc] + ey * f["cdiry"][mc]
            ec = -ex * f["cdiry"][mc] + ey * f["cdirx"][mc]
            z = np.zeros(mc.sum())
            th = fit_model("M2", f["rc"][mc], z, z, ea, ec)
            fs[f"{src}/{gname}/camera_all/M2"] = {"theta": th, "n": int(mc.sum())}
        fits.update(fs)
        # conformal scale of the product-fused measurement (computed with the fitted models)
        for base in ("M2", "M3"):
            P, C, used = measurement(fs, src, base, f, cal=True, fused=True, fused_scales=None)
            both = ok & f["stereo"] & f["cam"]
            e = np.stack([f["px_f"] - d["gt_x"], f["py_f"] - d["gt_y"]], 1)[both]
            d2 = np.einsum("ni,nij,nj->n", e, np.linalg.inv(C[both]), e)
            b = bin_of(np.hypot(*P[both].T))
            for gname, gi in (("car", 0), ("ped", 1)):
                m = f["grp"][both] == gi
                fits[f"{src}/{gname}/fused/{base}"] = {
                    "conformal_scale": [conformal_scale(d2[m & (b == k)]) for k in range(3)]}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "fits.json").write_text(json.dumps(fits, indent=1) + "\n")
    for k, v in fits.items():
        if "theta" in v and "train_nll" in v:
            print(f"fit {k:34s} n={v['n']:6d} nll={v['train_nll']:.3f} scale={np.round(v['conformal_scale'], 2)} "
                  f"theta={np.round(v['theta'], 2)}")
    return fits


def cov_from(va, vc, dx, dy):
    C = np.empty((len(va), 2, 2))
    C[:, 0, 0] = va * dx * dx + vc * dy * dy
    C[:, 0, 1] = C[:, 1, 0] = (va - vc) * dx * dy
    C[:, 1, 1] = va * dy * dy + vc * dx * dx
    return C


def branch_cov(fits, src, model, f, branch, cal, idx=None):
    """(va, vc) for each box under `model` for `branch` (stereo / camera) with the fitted
    parameters of its class group; conformal scale per range bin when cal."""
    n = len(f["r"])
    va, vc = np.ones(n), np.ones(n)
    m_eff = model if (branch == "stereo" or model != "M3") else "M2"
    for gname, gi in (("car", 0), ("ped", 1)):
        g = f["grp"] == gi
        key = f"{src}/{gname}/{branch}/{m_eff}"
        th = np.array(fits[key]["theta"])
        a_, c_ = variances(m_eff, th, f["r"][g], f["mad"][g], f["rho"][g])
        if cal:
            s = np.array(fits[key]["conformal_scale"])[bin_of(f["r"][g])]
            a_, c_ = a_ * s, c_ * s
        va[g], vc[g] = a_, c_
    return va, vc


def measurement(fits, src, model, f, cal, fused=False, fused_scales=True):
    """Position (n,2), covariance (n,2,2) and validity of every box under a variant."""
    n = len(f["r"])
    P = np.stack([f["px"], f["py"]], 1)
    if model == "M0":
        # repo: stereo constant along/across (x std scale 3), camera analytic height prior
        C = np.empty((n, 2, 2))
        sa = np.where(f["grp"] == 0, 1.413, 0.213) * STD_SCALE
        sc = np.where(f["grp"] == 0, 0.177, 0.100) * STD_SCALE
        if src == "gm_sceneflow":
            sa = np.where(f["grp"] == 0, 1.475, 0.234) * STD_SCALE
            sc = np.where(f["grp"] == 0, 0.169, 0.100) * STD_SCALE
        Cs = cov_from(sa ** 2, sc ** 2, f["dirx"], f["diry"])
        Cc = np.stack([np.stack([f["cam_cxx"], f["cam_cxy"]], 1), np.stack([f["cam_cxy"], f["cam_cyy"]], 1)], 1)
        C = np.where(f["stereo"][:, None, None], Cs, Cc)
        return P, C, f["lifted"]
    va_s, vc_s = branch_cov(fits, src, model, f, "stereo", cal)
    va_c, vc_c = branch_cov(fits, src, model, f, "camera", cal)
    C = np.where(f["stereo"][:, None, None], cov_from(va_s, vc_s, f["dirx"], f["diry"]),
                 cov_from(va_c, vc_c, f["dirx"], f["diry"]))
    if not fused:
        return P, C, f["lifted"]
    # product fusion of the stereo point with the height-prior point (both calibrated models)
    # when the repo's consistency check chose stereo; else the camera measurement as above.
    fc = dict(f, r=f["rc"])
    va_a, vc_a = branch_cov(fits, src, "M2", fc, "camera_all", False)
    Ca = cov_from(va_a, vc_a, f["cdirx"], f["cdiry"])
    both = f["stereo"] & f["cam"]
    Cs = cov_from(va_s, vc_s, f["dirx"], f["diry"])
    Pc = np.stack([f["cx"], f["cy"]], 1)
    Is, Ia = np.linalg.inv(Cs[both]), np.linalg.inv(Ca[both])
    Cf = np.linalg.inv(Is + Ia)
    Pf = np.einsum("nij,nj->ni", Cf, np.einsum("nij,nj->ni", Is, P[both]) + np.einsum("nij,nj->ni", Ia, Pc[both]))
    P, C = P.copy(), C.copy()
    P[both], C[both] = Pf, Cf
    if fused_scales:
        for gname, gi in (("car", 0), ("ped", 1)):
            s = np.array(fits[f"{src}/{gname}/fused/{model}"]["conformal_scale"])
            g = both & (f["grp"] == gi)
            C[g] *= s[bin_of(np.hypot(*P[g].T))][:, None, None]
    f["px_f"], f["py_f"] = P[:, 0], P[:, 1]
    return P, C, f["lifted"]


VARIANTS = {  # name: (model, conformal, product fusion)
    "M0_repo": ("M0", False, False), "M1_fixed": ("M1", False, False),
    "M2_range": ("M2", False, False), "M2cal": ("M2", True, False),
    "M3_dispcov": ("M3", False, False), "M3cal": ("M3", True, False),
    "F2cal": ("M2", True, True), "F3cal": ("M3", True, True),
}


# ----------------------------------------------------------------------------- calibration
def calib_metrics(P, C, d, f, mask) -> dict:
    e = P[mask] - np.stack([d["gt_x"][mask], d["gt_y"][mask]], 1)
    Ci = np.linalg.inv(C[mask])
    d2 = np.einsum("ni,nij,nj->n", e, Ci, e)
    logdet = np.log(np.linalg.det(C[mask]))
    nl = 0.5 * d2 + 0.5 * logdet + np.log(2 * np.pi)
    return {"n": int(mask.sum()), "cov90": float(np.mean(d2 <= CHI2_90)),
            "cov68": float(np.mean(d2 <= chi2.ppf(0.68, 2))), "nll": float(nl.mean()),
            "nll_median": float(np.median(nl)), "anees": float(d2.mean() / 2),
            "coverage_curve": [float(np.mean(d2 <= chi2.ppf(p, 2))) for p in np.linspace(0.05, 0.95, 19)]}


def stage_calib(a) -> dict:
    fits = json.loads((Path(a.out) / "fits.json").read_text())
    out = {}
    for src in SOURCES:
        gt = load_dump(a.work, src, "val_or", VAL)
        for split in ("val_or", "val_jit", "val_trt"):
            d = gt if split == "val_or" else load_dump(a.work, src, split, VAL)
            if split == "val_trt":
                attach_gt_trt(d, gt)
            f = features(d)
            for v, (model, cal, fused) in VARIANTS.items():
                P, C, _ = measurement(fits, src, model, f, cal, fused)
                for cname, ci in CLASSES.items():
                    for sub, sm in (("all", f["eval"]), ("stereo", f["eval"] & f["stereo"]),
                                    ("camera", f["eval"] & ~f["stereo"])):
                        base = sm & (f["cls"] == ci)
                        if base.sum() == 0:
                            continue
                        key = f"{src}/{split}/{v}/{cname}/{sub}"
                        res = {"pooled": calib_metrics(P, C, d, f, base)}
                        b = bin_of(np.hypot(d["gt_x"], d["gt_y"]))
                        for k, bn in enumerate(BIN_NAMES):
                            if (base & (b == k)).sum() >= 5:
                                res[bn] = calib_metrics(P, C, d, f, base & (b == k))
                        if sub == "stereo" and not fused:
                            # Spearman: predicted along-ray std vs |along-ray error|, within bin
                            va = np.einsum("ni,nij,nj->n", np.stack([f["dirx"], f["diry"]], 1), C,
                                           np.stack([f["dirx"], f["diry"]], 1))
                            for k, bn in enumerate(BIN_NAMES):
                                mk = base & (b == k)
                                if mk.sum() >= 20 and bn in res:
                                    res[bn]["spearman_sigma_err"] = float(
                                        spearmanr(np.sqrt(va[mk]), np.abs(f["ea"][mk])).statistic)
                        out[key] = res
    (Path(a.out) / "calibration.json").write_text(json.dumps(out, indent=1) + "\n")
    for key in sorted(out):
        if "/stereo" in key or "/all" in key:
            if "/val_trt/" in key and ("/car/" in key or "/pedestrian/" in key):
                p = out[key]["pooled"]
                bins = " ".join(f"{bn}:{out[key][bn]['cov90']:.2f}" for bn in BIN_NAMES if bn in out[key])
                print(f"{key:48s} n={p['n']:5d} cov90={p['cov90']:.3f} nll={p['nll']:.3f} [{bins}]")
    return out


# ----------------------------------------------------------------------------- tracking
def write_meas(path: Path, d: dict, P, C, valid) -> None:
    rows = np.column_stack([d["frame"], d["idx"], valid.astype(int), P[:, 0], P[:, 1],
                            C[:, 0, 0], C[:, 0, 1], C[:, 1, 1]])
    np.savetxt(path, rows, fmt=["%d", "%d", "%d", "%.5f", "%.5f", "%.6g", "%.6g", "%.6g"])


def run_track(a, src, variant, seq) -> None:
    out = Path(a.work) / "tracks" / src / variant / "data"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [a.track_bin, "--dets", str(Path(a.work) / "dets" / f"{seq}.txt"),
           "--calib", str(KITTI / "calib" / f"{seq}.txt"), "--oxts", str(KITTI / "oxts" / f"{seq}.txt"),
           "--out", str(out / f"{seq}.txt"), "--depth-file", str(DEPTH / src / f"{seq}.u16"),
           *TRACKER.split(), *repo_params(src),
           "--meas-file", str(Path(a.work) / "meas" / src / variant / f"{seq}.txt")]
    subprocess.run(cmd, check=True, capture_output=True)


def te_eval(gt: Path, trackers: Path, names: list[str], bev: bool, workers: int) -> dict:
    for alias, typ in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, alias):
            setattr(np, alias, typ)
    import trackeval as te

    class KittiBEV(te.datasets.Kitti2DBox):
        """Kitti2DBox with the same preprocessing (distractors, ignore regions, min height,
        all decided on image IoU), but scored on BEV centre distance:
        similarity = max(0, 1 - d / (2 r)), r = 2 m car, 1 m pedestrian."""
        R = {"car": 2.0, "pedestrian": 1.0}

        @staticmethod
        def _calculate_box_ious(b1, b2, box_format="xywh", do_ioa=False):
            # dets carry two extra BEV columns; image-box geometry uses the first four only
            return te.datasets.Kitti2DBox._calculate_box_ious(
                np.atleast_2d(b1)[:, :4], np.atleast_2d(b2)[:, :4], box_format, do_ioa)

        def _load_simple_text_file(self, *args, **kw):
            read, ign = super()._load_simple_text_file(*args, **kw)
            self._last_read = read
            return read, ign

        def _load_raw_file(self, tracker, seq, is_gt):
            raw = super()._load_raw_file(tracker, seq, is_gt)
            read = self._last_read
            key = "gt_dets" if is_gt else "tracker_dets"
            for t in range(raw["num_timesteps"]):
                rows = read.get(str(t))
                xz = np.asarray(rows, dtype=float)[:, [13, 15]] if rows else np.empty((0, 2))
                raw[key][t] = np.hstack([np.atleast_2d(raw[key][t]), xz.reshape(-1, 2)])
            return raw

        def get_preprocessed_seq_data(self, raw_data, cls):
            data = super().get_preprocessed_seq_data(raw_data, cls)
            r = self.R[cls]
            for t in range(data["num_timesteps"]):
                g, k = data["gt_dets"][t][:, 4:6], data["tracker_dets"][t][:, 4:6]
                dist = np.linalg.norm(g[:, None, :] - k[None, :, :], axis=2)
                data["similarity_scores"][t] = np.clip(1 - dist / (2 * r), 0, None)
            return data

    ds = KittiBEV if bev else te.datasets.Kitti2DBox
    cfg = ds.get_default_dataset_config()
    cfg.update({"GT_FOLDER": str(gt), "TRACKERS_FOLDER": str(trackers), "TRACKERS_TO_EVAL": names,
                "SPLIT_TO_EVAL": "val", "PRINT_CONFIG": False,
                "OUTPUT_FOLDER": str(trackers.parent / ("te_bev" if bev else "te_2d"))})
    ecfg = te.Evaluator.get_default_eval_config()
    ecfg.update({"PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
                 "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                 "USE_PARALLEL": False})
    dataset = ds(cfg)
    q = {"PRINT_CONFIG": False}
    res, _ = te.Evaluator(ecfg).evaluate([dataset], [te.metrics.HOTA(q), te.metrics.CLEAR(q), te.metrics.Identity(q)])
    return res[dataset.get_name()]


def bootstrap_delta(per_seq: dict, a: str, b: str, n: int = 1000) -> dict:
    from tune_tracker import combine

    rs = np.random.default_rng(0)
    diffs = {"car": [], "pedestrian": []}
    for _ in range(n):
        pick = [VAL[i] for i in rs.integers(0, len(VAL), len(VAL))]
        keys = [f"{s}#{k}" for k, s in enumerate(pick)]
        ra = combine({k: per_seq[a][s] for k, s in zip(keys, pick)}, keys)
        rb = combine({k: per_seq[b][s] for k, s in zip(keys, pick)}, keys)
        for c in diffs:
            diffs[c].append(ra[c]["HOTA"] - rb[c]["HOTA"])
    return {c: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for c, v in diffs.items()}


def stage_track(a) -> dict:
    from rt3d.kitti_track_eval import make_gt_folder
    from tune_tracker import combine

    fits = json.loads((Path(a.out) / "fits.json").read_text())
    jobs = []
    for src in SOURCES:
        d = load_dump(a.work, src, "val_trt", VAL)
        f = features(d)
        for v, (model, cal, fused) in VARIANTS.items():
            if v == "M0_repo":
                continue  # the dump run already produced the shipped tracker's output
            P, C, valid = measurement(fits, src, model, f, cal, fused)
            for s in VAL:
                m = d["seq"] == int(s)
                p = Path(a.work) / "meas" / src / v
                p.mkdir(parents=True, exist_ok=True)
                write_meas(p / f"{s}.txt", {k: d[k][m] for k in ("frame", "idx")}, P[m], C[m], valid[m])
                jobs.append((src, v, s))
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: run_track(a, *j), jobs))
    gt = Path(a.work) / "gt_val"
    make_gt_folder(KITTI, VAL, gt, "val")
    names = list(VARIANTS)
    out = {}
    for src in SOURCES:
        trackers = Path(a.work) / "tracks" / src
        res = {}
        for bev in (False, True):
            r = te_eval(gt, trackers, names, bev, a.workers)
            per_seq = {n: {s: r[n][s] for s in VAL} for n in names}
            tag = "bev" if bev else "2d"
            for n in names:
                res.setdefault(n, {})[tag] = combine(per_seq[n], VAL)
            for x, y in (("M3cal", "M2cal"), ("M3_dispcov", "M2_range"), ("F3cal", "F2cal"),
                         ("M2cal", "M0_repo"), ("M3cal", "M0_repo"), ("M2cal", "M1_fixed"),
                         ("M3cal", "M1_fixed")):
                comb_x, comb_y = res[x][tag], res[y][tag]
                res.setdefault(f"delta {x} - {y}", {})[tag] = {
                    c: {"dHOTA": comb_x[c]["HOTA"] - comb_y[c]["HOTA"],
                        "dIDSW": comb_x[c]["IDSW"] - comb_y[c]["IDSW"],
                        "dAssA": comb_x[c]["AssA"] - comb_y[c]["AssA"]} for c in ("car", "pedestrian")}
                res[f"delta {x} - {y}"][tag]["ci95"] = bootstrap_delta(per_seq, x, y)
        out[src] = res
    (Path(a.out) / "tracking.json").write_text(json.dumps(out, indent=1) + "\n")
    for src in SOURCES:
        for n in names:
            r2, rb = out[src][n]["2d"], out[src][n]["bev"]
            print(f"{src:12s} {n:11s} 2D car {r2['car']['HOTA']:.4f} ped {r2['pedestrian']['HOTA']:.4f} "
                  f"IDSW {r2['car']['IDSW']}/{r2['pedestrian']['IDSW']} | BEV car {rb['car']['HOTA']:.4f} "
                  f"ped {rb['pedestrian']['HOTA']:.4f} MOTA {rb['car']['MOTA']:.3f}/{rb['pedestrian']['MOTA']:.3f}")
        for k, v in out[src].items():
            if k.startswith("delta"):
                print(f"{src:12s} {k:24s} " + " | ".join(
                    f"{t}: car {v[t]['car']['dHOTA']:+.4f} [{v[t]['ci95']['car'][0]:+.4f},{v[t]['ci95']['car'][1]:+.4f}]"
                    f" ped {v[t]['pedestrian']['dHOTA']:+.4f} [{v[t]['ci95']['pedestrian'][0]:+.4f},"
                    f"{v[t]['ci95']['pedestrian'][1]:+.4f}]" for t in ("2d", "bev")))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("dump", "fit", "calib", "track", "all"))
    p.add_argument("--work", default=os.environ.get("DISPCOV_WORK", str(ROOT.parent / "dispcov_work")))
    p.add_argument("--out", default=str(ROOT / "results/pilot_dispcov"))
    p.add_argument("--track-bin", default=str(ROOT / "build-pilot/track_dets"))
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for st in (("dump", "fit", "calib", "track") if a.stage == "all" else (a.stage,)):
        {"dump": stage_dump, "fit": stage_fit, "calib": stage_calib, "track": stage_track}[st](a)


if __name__ == "__main__":
    main()
