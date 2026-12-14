"""Calibrated product-of-Gaussians fusion of depth and height-prior estimates (track_dets
--meas-model, rt3d/meas_model.hpp): fit, leave-one-sequence-out validation, comparison.

Origin: the exploratory "F2cal" variant of the DispCov pilot (branch pilot/dispcov, PILOT.md,
scripts/pilot_dispcov.py). There it was chosen after seeing the validation results (post hoc,
one configuration) and its noise was fitted on jittered labelled boxes of the training
sequences. This script re-validates it with the C++ implementation:

  dump   track_dets --dump-meas on train (labelled boxes + 2 px jitter), val labels (for the
         labelled BEV positions) and val TensorRT FP16 detections, per depth source.
  fit    range-model covariances by Gaussian ML + split-conformal scales, written as
         --meas-model files:
           train   on the 10 training sequences (the pilot's protocol; no validation data);
           loso    per held-out validation sequence, on the TensorRT detections of the other
                   ten (matched to labels at IoU >= 0.5). The held-out sequence is never used
                   to fit or calibrate its own model.
  track  every configuration on the 11 validation sequences, TrackEval 2-D HOTA and BEV-HOTA
         (same Kitti2DBox preprocessing, similarity max(0, 1 - d / 2r), r = 2 m car, 1 m ped),
         track position error; paired bootstrap over sequences (1000 resamples) against
         (a) the original tracker on main and (b) the PR #4 final tracker.

    python scripts/meas_model_eval.py all --out results/improve/meas_model.json

GMStereo with KITTI 2015 weights is never used (its training frames are validation frames).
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
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from rt3d.kitti import TRACKING_TRAIN_SEQS, TRACKING_VAL_SEQS  # noqa: E402

TRAIN = sorted(TRACKING_TRAIN_SEQS)
VAL = sorted(TRACKING_VAL_SEQS)
SCRATCH = "/scratch/cse584f26_class_root/cse584f26_class/fsyang"
KITTI = Path(os.environ.get("KITTI_TRAINING", f"{SCRATCH}/kitti/tracking/training"))
DEPTH = Path(os.environ.get("RT3D_DEPTH", f"{SCRATCH}/rt3d_improve/depth"))
DETS = ROOT / "results/raw/kitti_dets/trt_fp16"
SOURCES = ("sgbm", "gm_sceneflow")
MAIN = "--lift height"                                                 # (a) tracker on main
PR4 = "--lift height --low-score-thr 0.3 --accel-std 4.0 --score-thr 0.5"  # (b) PR #4 final
CHI2_90 = float(chi2.ppf(0.9, 2))
COLS = ("frame idx cls score status x1 y1 x2 y2 cam_ok cam_x cam_y cam_cxx cam_cxy cam_cyy st_ok "
        "st_x st_y n_valid_box n_cluster n_grid inv_z_med inv_z_mad used_stereo gt_ok gt_x gt_y "
        "track_id occluded").split()


def depth_flags(src: str, seq: str) -> list[str]:
    return ["--depth-file", str(DEPTH / src / f"{seq}.u16"),
            *(ROOT / "results/improve/lift" / src / "params.txt").read_text().split()]


def track_cmd(a, dets: Path, seq: str, out: Path, flags: list[str]) -> list[str]:
    return [a.track_bin, "--dets", str(dets), "--calib", str(KITTI / "calib" / f"{seq}.txt"),
            "--oxts", str(KITTI / "oxts" / f"{seq}.txt"), "--out", str(out), *flags]


# ----------------------------------------------------------------------------- dump
def run_dump(a, src: str, split: str, seq: str) -> None:
    out = Path(a.work) / "dump" / src / split
    out.mkdir(parents=True, exist_ok=True)
    dets = DETS / f"{seq}.txt" if split == "val_trt" else KITTI / "label_02" / f"{seq}.txt"
    flags = PR4.split() + depth_flags(src, seq) + ["--dump-meas", str(out / f"{seq}.txt")]
    if split == "train_jit":
        flags += ["--oracle-noise", "2", "--seed", "0"]
    subprocess.run(track_cmd(a, dets, seq, out / f"{seq}.trk", flags), check=True, capture_output=True)


def stage_dump(a) -> None:
    jobs = [(s, "train_jit", q) for s in SOURCES for q in TRAIN]
    jobs += [(s, sp, q) for s in SOURCES for sp in ("val_or", "val_trt") for q in VAL]
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: run_dump(a, *j), jobs))
    print(f"dump: {len(jobs)} runs")


def load_dump(a, src: str, split: str, seqs: list[str]) -> dict:
    parts = []
    for s in seqs:
        x = np.loadtxt(Path(a.work) / "dump" / src / split / f"{s}.txt", comments="#", ndmin=2)
        parts.append(np.hstack([x, np.full((len(x), 1), int(s))]))
    x = np.vstack(parts)
    d = {c: x[:, i] for i, c in enumerate(COLS)}
    d["seq"] = x[:, -1].astype(int)
    for c in ("frame", "idx", "cls", "status", "cam_ok", "st_ok", "used_stereo", "gt_ok", "track_id"):
        d[c] = d[c].astype(int)
    d["gt_h"] = d["y2"] - d["y1"]
    return d


def attach_gt(trt: dict, gt: dict) -> None:
    """Labelled BEV position of each detection: same class, Hungarian on image IoU >= 0.5."""
    from scipy.optimize import linear_sum_assignment

    n = len(trt["frame"])
    trt["gt_ok"], trt["gt_x"], trt["gt_y"], trt["gt_h"] = np.zeros(n, int), np.zeros(n), np.zeros(n), np.zeros(n)
    gkey, tkey = {}, {}
    for i in np.where((gt["gt_ok"] == 1) & (gt["cls"] >= 0))[0]:
        gkey.setdefault((gt["seq"][i], gt["frame"][i], gt["cls"][i]), []).append(i)
    for i in np.where(trt["cls"] >= 0)[0]:
        tkey.setdefault((trt["seq"][i], trt["frame"][i], trt["cls"][i]), []).append(i)
    box = lambda d, ix: np.stack([d[c][ix] for c in ("x1", "y1", "x2", "y2")], 1)  # noqa: E731
    for k, ti in tkey.items():
        gi = gkey.get(k)
        if not gi:
            continue
        A, B = box(trt, ti), box(gt, gi)
        iw = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
        ih = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
        inter = iw * ih
        area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
        m = inter / (area(A)[:, None] + area(B)[None, :] - inter)
        for rr, cc in zip(*linear_sum_assignment(-m)):
            if m[rr, cc] >= 0.5:
                t, g = ti[rr], gi[cc]
                trt["gt_ok"][t] = 1
                trt["gt_x"][t], trt["gt_y"][t] = gt["gt_x"][g], gt["gt_y"][g]
                trt["gt_h"][t] = gt["y2"][g] - gt["y1"][g]


# ----------------------------------------------------------------------------- fit
def var_m2(th, r):
    e = np.exp
    return e(2 * th[0]) + e(2 * th[1]) * r ** 4, e(2 * th[2]) + e(2 * th[3]) * r ** 2


def nll(va, vc, ea, ec):
    return 0.5 * (ea ** 2 / va + ec ** 2 / vc + np.log(va) + np.log(vc)) + np.log(2 * np.pi)


def fit_m2(r, ea, ec) -> list[float]:
    best = None
    for shift in (0.0, -1.0, 1.0):
        x0 = np.array([-1.0, -6.0, -2.0, -4.0]) + shift
        f = lambda th: nll(*var_m2(th, r), ea, ec).mean()  # noqa: E731
        res = minimize(f, x0, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-9})
        res = minimize(f, res.x, method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    return [float(v) for v in best.x]


def conformal_scale(d2: np.ndarray) -> float:
    n = len(d2)
    if n < 10:
        return 1.0
    k = min(n, int(np.ceil((n + 1) * 0.9)))
    return float(np.sort(d2)[k - 1] / CHI2_90)


def bins(r):
    return np.digitize(r, [20.0, 40.0])


def ray_err(px, py, gx, gy):
    r = np.hypot(px, py)
    dx, dy = px / np.maximum(r, 1e-6), py / np.maximum(r, 1e-6)
    ex, ey = px - gx, py - gy
    return r, ex * dx + ey * dy, -ex * dy + ey * dx


def ray_cov(px, py, va, vc):
    r = np.hypot(px, py)
    dx, dy = px / np.maximum(r, 1e-6), py / np.maximum(r, 1e-6)
    C = np.empty((len(va), 2, 2))
    C[:, 0, 0] = va * dx * dx + vc * dy * dy
    C[:, 0, 1] = C[:, 1, 0] = (va - vc) * dx * dy
    C[:, 1, 1] = va * dy * dy + vc * dx * dx
    return C


def fit_model(d: dict) -> dict:
    """The F2cal model (pilot) from one dump with labelled positions attached."""
    st = d["used_stereo"] == 1
    lifted = (d["status"] >= 0) & (st | (d["cam_ok"] == 1))
    ok = lifted & (d["gt_ok"] == 1) & (d["gt_h"] >= 25) & (d["cls"] >= 0)
    cam = (d["status"] >= 0) & (d["cam_ok"] == 1)
    grp = np.where(d["cls"] == 0, 0, 1)
    px, py = np.where(st, d["st_x"], d["cam_x"]), np.where(st, d["st_y"], d["cam_y"])
    model = {}
    for gname, gi in (("car", 0), ("ped", 1)):
        g = {}
        for name, m in (("depth", ok & st & (grp == gi)), ("camera", ok & ~st & (grp == gi))):
            r, ea, ec = ray_err(px[m], py[m], d["gt_x"][m], d["gt_y"][m])
            th = fit_m2(r, ea, ec)
            va, vc = var_m2(np.array(th), r)
            b = bins(r)
            g[name] = {"theta": th, "n": int(m.sum()),
                       "scale": [conformal_scale((ea ** 2 / va + ec ** 2 / vc)[b == k]) for k in range(3)]}
        mc = cam & (d["gt_ok"] == 1) & (grp == gi) & (d["gt_h"] >= 25)
        r, ea, ec = ray_err(d["cam_x"][mc], d["cam_y"][mc], d["gt_x"][mc], d["gt_y"][mc])
        g["camera_all"] = {"theta": fit_m2(r, ea, ec), "n": int(mc.sum())}
        # conformal scale of the product-fused estimate
        both = ok & st & cam & (grp == gi)
        s = np.array(g["depth"]["scale"])
        r_s = np.hypot(d["st_x"][both], d["st_y"][both])
        Cs = ray_cov(d["st_x"][both], d["st_y"][both], *(v * s[bins(r_s)] for v in var_m2(np.array(g["depth"]["theta"]), r_s)))
        r_c = np.hypot(d["cam_x"][both], d["cam_y"][both])
        Ca = ray_cov(d["cam_x"][both], d["cam_y"][both], *var_m2(np.array(g["camera_all"]["theta"]), r_c))
        Is, Ia = np.linalg.inv(Cs), np.linalg.inv(Ca)
        Cf = np.linalg.inv(Is + Ia)
        Ps, Pc = np.stack([d["st_x"][both], d["st_y"][both]], 1), np.stack([d["cam_x"][both], d["cam_y"][both]], 1)
        Pf = np.einsum("nij,nj->ni", Cf, np.einsum("nij,nj->ni", Is, Ps) + np.einsum("nij,nj->ni", Ia, Pc))
        e = Pf - np.stack([d["gt_x"][both], d["gt_y"][both]], 1)
        d2 = np.einsum("ni,nij,nj->n", e, np.linalg.inv(Cf), e)
        b = bins(np.hypot(*Pf.T))
        g["fused"] = {"scale": [conformal_scale(d2[b == k]) for k in range(3)], "n": int(both.sum())}
        model[gname] = g
    return model


def write_model(path: Path, m: dict) -> None:
    lines = ["# fitted by scripts/meas_model_eval.py", "product_fusion 1"]
    for gname, g in m.items():
        for src in ("depth", "camera", "camera_all"):
            lines.append(f"{gname} {src} theta " + " ".join(f"{v:.6f}" for v in g[src]["theta"]))
        for src in ("depth", "camera", "fused"):
            lines.append(f"{gname} {src} scale " + " ".join(f"{v:.6f}" for v in g[src]["scale"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def stage_fit(a) -> dict:
    fits = {}
    for src in SOURCES:
        tr = load_dump(a, src, "train_jit", TRAIN)
        fits[f"{src}/train"] = fit_model(tr)
        write_model(Path(a.work) / "models" / src / "train.txt", fits[f"{src}/train"])
        vt, vo = load_dump(a, src, "val_trt", VAL), load_dump(a, src, "val_or", VAL)
        attach_gt(vt, vo)
        for s in VAL:
            keep = vt["seq"] != int(s)
            sub = {k: v[keep] for k, v in vt.items()}
            fits[f"{src}/loso_{s}"] = fit_model(sub)
            write_model(Path(a.work) / "models" / src / f"loso_{s}.txt", fits[f"{src}/loso_{s}"])
        print(f"fit {src}: train + {len(VAL)} folds")
    Path(a.work, "fits.json").write_text(json.dumps(fits, indent=1) + "\n")
    return fits


# ----------------------------------------------------------------------------- track + score
def configs(src: str) -> dict:
    """name -> function(seq) -> flags."""
    return {
        "a_main": lambda s: MAIN.split(),
        "b_pr4": lambda s: PR4.split(),
        "c_pr4_depth_late_fusion": lambda s: PR4.split() + depth_flags(src, s),
        "F2cal_train_fit": lambda s: PR4.split() + depth_flags(src, s) + [
            "--meas-model", f"MODELS/{src}/train.txt"],
        "F2cal_loso": lambda s: PR4.split() + depth_flags(src, s) + [
            "--meas-model", f"MODELS/{src}/loso_{s}.txt"],
    }


def track_errors(seq: str, path: Path) -> dict:
    """Per-row BEV error of the output tracks vs the labelled 3-D location (same matching as
    rt3d.kitti_track_eval.bev_error: best image IoU >= 0.5 within the class)."""
    from rt3d.kitti_track_eval import _rows

    def iou(p, q):
        iw = min(p[2], q[2]) - max(p[0], q[0])
        ih = min(p[3], q[3]) - max(p[1], q[1])
        if iw <= 0 or ih <= 0:
            return 0.0
        i = iw * ih
        return i / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i)

    gt: dict = {}
    for line in (KITTI / "label_02" / f"{seq}.txt").read_text().splitlines():
        f = line.split()
        if f[2] in ("Car", "Pedestrian"):
            gt.setdefault((int(f[0]), f[2]), []).append([float(x) for x in (f[6], f[7], f[8], f[9], f[13], f[15])])
    err = {"car": [], "pedestrian": []}
    for key, rows in _rows(path).items():
        cands = gt.get(key, [])
        for r in rows:
            best = max(cands, key=lambda g: iou(r, g), default=None)
            if best is not None and iou(r, best) >= 0.5:
                err["car" if key[1] == "Car" else "pedestrian"].append(float(np.hypot(r[4] - best[4], r[5] - best[5])))
    return err


def stage_track(a) -> dict:
    from bev_hota import te_eval
    from rt3d.kitti_track_eval import make_gt_folder
    from tune_tracker import combine

    gt = Path(a.work) / "gt_val"
    make_gt_folder(KITTI, VAL, gt, "val")
    out = {"protocol": __doc__.split("\n\n")[0], "sources": {}}
    for src in SOURCES:
        cf = configs(src)
        trackers = Path(a.work) / "tracks" / src
        jobs = []
        for name, fl in cf.items():
            (trackers / name / "data").mkdir(parents=True, exist_ok=True)
            for s in VAL:
                flags = [x.replace("MODELS", str(Path(a.work) / "models")) for x in fl(s)]
                jobs.append(track_cmd(a, DETS / f"{s}.txt", s, trackers / name / "data" / f"{s}.txt", flags))
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lambda c: subprocess.run(c, check=True, capture_output=True), jobs))
        names = list(cf)
        per = {}
        for tag, bev in (("2d", False), ("bev", True)):
            r = te_eval(gt, trackers, names, bev)
            per[tag] = {n: {s: r[n][s] for s in VAL} for n in names}
        errs = {n: {s: track_errors(s, trackers / n / "data" / f"{s}.txt") for s in VAL} for n in names}

        def metrics(n, seqs, keys=None):
            keys = keys or seqs
            res = {}
            for tag in ("2d", "bev"):
                c = combine({k: per[tag][n][s] for k, s in zip(keys, seqs)}, keys)
                for cls in ("car", "pedestrian"):
                    res[f"{cls}_{'HOTA' if tag == '2d' else 'BEV_HOTA'}"] = c[cls]["HOTA"]
                    if tag == "2d":
                        res[f"{cls}_IDSW"] = c[cls]["IDSW"]
                        res[f"{cls}_AssA"] = c[cls]["AssA"]
                        res[f"{cls}_DetA"] = c[cls]["DetA"]
                    else:
                        res[f"{cls}_BEV_MOTA"] = c[cls]["MOTA"]
            for cls in ("car", "pedestrian"):
                e = np.concatenate([errs[n][s][cls] for s in seqs])
                res[f"{cls}_pos_err_median_m"] = float(np.median(e)) if len(e) else float("nan")
            return res

        res = {n: metrics(n, VAL) for n in names}
        rs = np.random.default_rng(0)
        picks = [[VAL[i] for i in rs.integers(0, len(VAL), len(VAL))] for _ in range(a.boot)]
        boot = {n: [] for n in names}
        for pick in picks:
            keys = [f"{s}#{k}" for k, s in enumerate(pick)]
            for n in names:
                boot[n].append(metrics(n, pick, keys))
        deltas = {}
        for x in ("F2cal_loso", "F2cal_train_fit", "c_pr4_depth_late_fusion", "b_pr4"):
            for y in ("a_main", "b_pr4", "c_pr4_depth_late_fusion"):
                if x == y or (x == "b_pr4" and y != "a_main"):
                    continue
                dd = {}
                for k in res[x]:
                    v = np.array([bx[k] - by[k] for bx, by in zip(boot[x], boot[y])])
                    dd[k] = {"delta": res[x][k] - res[y][k],
                             "ci95": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]}
                deltas[f"{x} - {y}"] = dd
        out["sources"][src] = {"configs": {n: " ".join(cf[n]("SEQ")) for n in names}, "results": res,
                               "deltas": deltas}
        for n in names:
            r_ = res[n]
            print(f"{src:12s} {n:24s} car HOTA {r_['car_HOTA']:.4f} BEV {r_['car_BEV_HOTA']:.4f} IDSW "
                  f"{r_['car_IDSW']:4d} err {r_['car_pos_err_median_m']:.2f} | ped HOTA {r_['pedestrian_HOTA']:.4f} "
                  f"BEV {r_['pedestrian_BEV_HOTA']:.4f} IDSW {r_['pedestrian_IDSW']:4d} err {r_['pedestrian_pos_err_median_m']:.2f}")
        for k, dd in deltas.items():
            print(f"{src:12s} {k:52s} " + " ".join(
                f"{m} {dd[m]['delta']:+.4f}[{dd[m]['ci95'][0]:+.4f},{dd[m]['ci95'][1]:+.4f}]"
                for m in ("car_HOTA", "car_BEV_HOTA", "pedestrian_HOTA", "pedestrian_BEV_HOTA")))
    fits = json.loads(Path(a.work, "fits.json").read_text())
    out["fits"] = fits
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("dump", "fit", "track", "all"))
    p.add_argument("--work", default=f"{SCRATCH}/rt3d_improve/meas_model")
    p.add_argument("--out", default=str(ROOT / "results/improve/meas_model.json"))
    p.add_argument("--track-bin", default=str(ROOT / "build-improve/track_dets"))
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    p.add_argument("--boot", type=int, default=1000)
    a = p.parse_args()
    for st in (("dump", "fit", "track") if a.stage == "all" else (a.stage,)):
        {"dump": stage_dump, "fit": stage_fit, "track": stage_track}[st](a)


if __name__ == "__main__":
    main()
