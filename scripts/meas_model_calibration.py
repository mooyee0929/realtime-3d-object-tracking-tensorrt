"""Coverage of the 90% measurement ellipse by range, for the calibrated depth fusion
(track_dets --meas-model; README "Improvements", section 5).

Held-out protocol: each validation sequence is scored with the leave-one-sequence-out model
fitted on the other ten (scripts/meas_model_eval.py fit), on the dump of its TensorRT FP16
detections with labelled positions attached (image IoU >= 0.5). Three measurement models:

  shipped      late fusion as on main: stereo point with the fixed noise of
               results/improve/lift/<src>/params.txt (--lidar-std-* x --lidar-std-scale), or
               the height-prior point with its own covariance
  range fit    the range model fitted by maximum likelihood, product fusion, no conformal scale
  calibrated   range fit + split-conformal scales (what --meas-model runs)

    python scripts/meas_model_calibration.py --out results/improve/meas_model_calibration.json

Also writes the per-sequence median track position error of the PR #4 tracker and of
--meas-model (SGBM, LOSO). Needs the dumps and tracks of `meas_model_eval.py` in --work.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from meas_model_eval import (CHI2_90, ROOT, SOURCES, VAL, attach_gt, bins, load_dump, ray_cov,
                             var_m2)

RANGES = ("0-20m", "20-40m", "40m+")


def shipped_std(src: str) -> dict:
    p = (ROOT / "results/improve/lift" / src / "params.txt").read_text().split()
    get = lambda k: p[p.index(k) + 1]  # noqa: E731
    s = float(get("--lidar-std-scale"))
    car = [s * float(v) for v in get("--lidar-std-car").split(",")]
    ped = [s * float(v) for v in get("--lidar-std-ped").split(",")]
    return {0: car, 1: ped}


def measurement(d: dict, m: dict | None, src: str, conformal: bool):
    """(P, C) per row; m is a fitted model ({car, ped}) or None for the shipped late fusion."""
    n = len(d["frame"])
    st = (d["used_stereo"] == 1) & (d["st_ok"] == 1)
    grp = np.where(d["cls"] == 0, 0, 1)
    Pst, Pc = np.stack([d["st_x"], d["st_y"]], 1), np.stack([d["cam_x"], d["cam_y"]], 1)
    Ccam = np.empty((n, 2, 2))
    Ccam[:, 0, 0], Ccam[:, 0, 1], Ccam[:, 1, 1] = d["cam_cxx"], d["cam_cxy"], d["cam_cyy"]
    Ccam[:, 1, 0] = Ccam[:, 0, 1]
    P, C = np.where(st[:, None], Pst, Pc), np.zeros((n, 2, 2))
    if m is None:
        C[:] = Ccam
        sd = shipped_std(src)
        for gi in (0, 1):
            k = st & (grp == gi)
            sa, sc = sd[gi]
            C[k] = ray_cov(Pst[k, 0], Pst[k, 1], np.full(k.sum(), sa ** 2), np.full(k.sum(), sc ** 2))
        return P, C
    cam = d["cam_ok"] == 1
    for gi, gname in ((0, "car"), (1, "ped")):
        g = m[gname]
        sc = lambda key, r: (np.array(g[key]["scale"])[bins(r)] if conformal else np.ones(len(r)))  # noqa: E731
        k = ~st & (grp == gi)
        r = np.hypot(*Pc[k].T)
        C[k] = ray_cov(Pc[k, 0], Pc[k, 1], *(v * sc("camera", r) for v in var_m2(np.array(g["camera"]["theta"]), r)))
        k = st & (grp == gi)
        r = np.hypot(*Pst[k].T)
        C[k] = ray_cov(Pst[k, 0], Pst[k, 1], *(v * sc("depth", r) for v in var_m2(np.array(g["depth"]["theta"]), r)))
        b = k & cam
        rc = np.hypot(*Pc[b].T)
        Ca = ray_cov(Pc[b, 0], Pc[b, 1], *var_m2(np.array(g["camera_all"]["theta"]), rc))
        Is, Ia = np.linalg.inv(C[b]), np.linalg.inv(Ca)
        Cf = np.linalg.inv(Is + Ia)
        Pf = np.einsum("nij,nj->ni", Cf, np.einsum("nij,nj->ni", Is, Pst[b]) + np.einsum("nij,nj->ni", Ia, Pc[b]))
        if conformal:
            Cf = Cf * sc("fused", np.hypot(*Pf.T))[:, None, None]
        P[b], C[b] = Pf, Cf
    return P, C


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/cse584f26_class_root/cse584f26_class/fsyang/rt3d_improve/meas_model")
    ap.add_argument("--fits", default=str(ROOT / "results/improve/meas_model.json"))
    ap.add_argument("--out", default=str(ROOT / "results/improve/meas_model_calibration.json"))
    a = ap.parse_args()
    fits = json.loads(Path(a.fits).read_text())["fits"]
    out = {"protocol": __doc__.strip().split("\n\n")[1], "ranges": list(RANGES), "sources": {}}
    for src in SOURCES:
        vt, vo = load_dump(a, src, "val_trt", VAL), load_dump(a, src, "val_or", VAL)
        attach_gt(vt, vo)
        lifted = (vt["status"] >= 0) & (((vt["used_stereo"] == 1) & (vt["st_ok"] == 1)) | (vt["cam_ok"] == 1))
        ev = lifted & (vt["gt_ok"] == 1) & (vt["gt_h"] >= 25)
        res = {}
        for name, conformal, shipped in (("shipped", False, True), ("range_fit", False, False),
                                         ("calibrated", True, False)):
            d2_all, r_all, cls_all = [], [], []
            for s in VAL:
                k = vt["seq"] == int(s)
                d = {c: v[k] for c, v in vt.items()}
                P, C = measurement(d, None if shipped else fits[f"{src}/loso_{s}"], src, conformal)
                e = ev[k]
                err = P[e] - np.stack([d["gt_x"][e], d["gt_y"][e]], 1)
                d2_all.append(np.einsum("ni,nij,nj->n", err, np.linalg.inv(C[e]), err))
                r_all.append(np.hypot(d["gt_x"][e], d["gt_y"][e]))
                cls_all.append(d["cls"][e])
            d2, r, cl = np.concatenate(d2_all), np.concatenate(r_all), np.concatenate(cls_all)
            res[name] = {}
            for cname, ci in (("car", 0), ("pedestrian", 1)):
                res[name][cname] = {}
                for bi, bname in enumerate(RANGES):
                    sel = (cl == ci) & (bins(r) == bi)
                    res[name][cname][bname] = {"n": int(sel.sum()),
                                               "coverage90": float(np.mean(d2[sel] <= CHI2_90)) if sel.sum() else None}
        out["sources"][src] = res
        print(src, json.dumps({k: {c: [v[c][b]["coverage90"] and round(v[c][b]["coverage90"], 3) for b in RANGES]
                                   for c in v} for k, v in res.items()}))
    # per-sequence median track position error, default (b) vs --meas-model (LOSO), SGBM
    from meas_model_eval import track_errors
    trk = Path(a.work) / "tracks" / "sgbm"
    out["per_sequence_median_pos_err_m_sgbm"] = {
        s: {c: {k: float(np.median(e[c])) if e[c] else None
                for k, e in (("b_pr4", track_errors(s, trk / "b_pr4/data" / f"{s}.txt")),
                             ("F2cal_loso", track_errors(s, trk / "F2cal_loso/data" / f"{s}.txt")))}
            for c in ("car", "pedestrian")} for s in VAL}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
