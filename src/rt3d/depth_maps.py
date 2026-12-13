"""Dense depth for the KITTI tracking sequences, for camera-only 3-D lifting (pseudo-LiDAR).

Each method writes one file per sequence, <out>/<seq>.u16, read by the C++ side
(cpp/include/rt3d/depth_map.hpp):

    header (32 bytes): b"RT3DDEP1", int32 n_frames, height, width, step, scale_per_m, reserved
    then n_frames x ceil(height/step) x ceil(width/step) uint16: depth * scale_per_m at pixel
    (step*i, step*j) of the left colour image (image_02), 0 = no depth.

Depth is in the left colour camera's frame (z forward, metres). Methods:

    sgbm        OpenCV StereoSGBM on image_02 / image_03 (CPU), depth = fx * B / disparity
    gmstereo    GMStereo (unimatch, MIT) stereo network, --weights picks the checkpoint
    dav2        Depth Anything V2 metric outdoor (monocular), --hf-model picks the size

    python -m rt3d.depth_maps --method sgbm --out DIR [--seqs 0001,0006] [--workers 16]
    python -m rt3d.depth_maps --method gmstereo --unimatch DIR --weights F.pth --out DIR
    python -m rt3d.depth_maps --method dav2 --hf-model depth-anything/... --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

from rt3d.kitti import TRACKING_TRAIN_SEQS, TRACKING_VAL_SEQS, kitti_root, tracking_training_dir

MAGIC = b"RT3DDEP1"
SCALE_PER_M = 100  # centimetres: uint16 covers 0-655 m
MAX_DEPTH_M = 80.0
MIN_DEPTH_M = 1.0


def read_projections(calib: Path) -> dict[str, np.ndarray]:
    out = {}
    for line in calib.read_text().splitlines():
        key, _, rest = line.partition(" ")
        key = key.rstrip(":")
        if key in ("P0", "P1", "P2", "P3"):
            out[key] = np.array([float(x) for x in rest.split()]).reshape(3, 4)
    return out


def stereo_geometry(calib: Path) -> tuple[float, float]:
    """(fx, baseline in metres) of the image_02 / image_03 colour pair."""
    p = read_projections(calib)
    fx = p["P2"][0, 0]
    baseline = (p["P2"][0, 3] - p["P3"][0, 3]) / fx
    return fx, baseline


def encode(depth: np.ndarray, step: int) -> np.ndarray:
    d = depth[::step, ::step].astype(np.float64)
    ok = np.isfinite(d) & (d >= MIN_DEPTH_M) & (d <= MAX_DEPTH_M)
    out = np.zeros(d.shape, np.uint16)
    out[ok] = np.round(d[ok] * SCALE_PER_M).astype(np.uint16)
    return out


def write_header(f, n: int, h: int, w: int, step: int) -> None:
    f.write(MAGIC + struct.pack("<6i", n, h, w, step, SCALE_PER_M, 0))


def read_depth_file(path: Path) -> tuple[np.ndarray, int]:
    """(n, ceil(h/step), ceil(w/step)) metres, step. For tests and figures."""
    raw = path.read_bytes()
    assert raw[:8] == MAGIC, path
    n, h, w, step, scale, _ = struct.unpack("<6i", raw[8:32])
    gh, gw = -(-h // step), -(-w // step)
    a = np.frombuffer(raw[32:], np.uint16).reshape(n, gh, gw)
    return a.astype(np.float32) / scale, step


def frames(training: Path, seq: str) -> list[Path]:
    return sorted((training / "image_02" / seq).glob("*.png"))


# ---------------------------------------------------------------- SGBM (CPU)

def sgbm_disparity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    import cv2

    block = 5
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=block,
                                 P1=8 * 3 * block * block, P2=32 * 3 * block * block,
                                 disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
                                 speckleRange=2, preFilterCap=63, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = sgbm.compute(left, right).astype(np.float32) / 16.0
    disp[disp <= 0.5] = np.nan
    return disp


def _sgbm_seq(args: tuple[str, str, str, int]) -> tuple[str, int, float]:
    import cv2

    cv2.setNumThreads(1)
    training, seq, out, step = Path(args[0]), args[1], Path(args[2]), args[3]
    fx, base = stereo_geometry(training / "calib" / f"{seq}.txt")
    paths = frames(training, seq)
    t0 = time.time()
    tmp = out / f"{seq}.u16.tmp"
    with open(tmp, "wb") as f:
        first = cv2.imread(str(paths[0]))
        write_header(f, len(paths), first.shape[0], first.shape[1], step)
        for p in paths:
            left = cv2.imread(str(p))
            right = cv2.imread(str(training / "image_03" / seq / p.name))
            disp = sgbm_disparity(left, right)
            f.write(encode(fx * base / disp, step).tobytes())
    tmp.rename(out / f"{seq}.u16")
    return seq, len(paths), (time.time() - t0) / len(paths)


# ---------------------------------------------------------------- GMStereo (GPU)

class GmStereo:
    """unimatch GMStereo, KITTI submission settings (scale 2, 3 refinement steps)."""

    def __init__(self, unimatch_dir: str, weights: str, size: tuple[int, int] = (384, 1248)):
        import torch

        sys.path.insert(0, unimatch_dir)
        from unimatch.unimatch import UniMatch  # noqa: E402

        self.torch = torch
        self.model = UniMatch(feature_channels=128, num_scales=2, upsample_factor=4, num_head=1,
                              ffn_dim_expansion=4, num_transformer_layers=6, reg_refine=True,
                              task="stereo").cuda().eval()
        ck = torch.load(weights, map_location="cuda")
        self.model.load_state_dict(ck["model"], strict=True)
        self.size = size  # multiple of 32, close to KITTI's 375 x 1242
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def __call__(self, left_rgb: np.ndarray, right_rgb: np.ndarray) -> np.ndarray:
        torch, F = self.torch, self.torch.nn.functional
        h, w = left_rgb.shape[:2]

        def prep(im):
            t = torch.from_numpy(im).cuda().permute(2, 0, 1)[None].float() / 255.0
            t = (t - self.mean) / self.std
            return F.interpolate(t, size=self.size, mode="bilinear", align_corners=True)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            disp = self.model(prep(left_rgb), prep(right_rgb), attn_type="self_swin2d_cross_swin1d",
                              attn_splits_list=[2, 8], corr_radius_list=[-1, 4],
                              prop_radius_list=[-1, 1], num_reg_refine=3, task="stereo")["flow_preds"][-1]
        disp = F.interpolate(disp.float()[:, None], size=(h, w), mode="bilinear", align_corners=True)[0, 0]
        disp = disp * (w / float(self.size[1]))
        d = disp.cpu().numpy()
        d[d <= 0.5] = np.nan
        return d


# ---------------------------------------------------------------- Depth Anything V2 (GPU)

class DepthAnythingMetric:
    def __init__(self, hf_model: str):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.proc = AutoImageProcessor.from_pretrained(hf_model)
        self.model = AutoModelForDepthEstimation.from_pretrained(hf_model).cuda().half().eval()

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        torch = self.torch
        inp = self.proc(images=rgb, return_tensors="pt")
        with torch.no_grad():
            pred = self.model(pixel_values=inp["pixel_values"].cuda().half()).predicted_depth
        pred = torch.nn.functional.interpolate(pred.float()[:, None], size=rgb.shape[:2],
                                               mode="bilinear", align_corners=False)[0, 0]
        return pred.cpu().numpy()


def run_gpu(method, training: Path, seqs: list[str], out: Path, step: int) -> dict:
    import cv2

    stats = {}
    for seq in seqs:
        fx, base = stereo_geometry(training / "calib" / f"{seq}.txt")
        paths = frames(training, seq)
        tmp = out / f"{seq}.u16.tmp"
        t_net = 0.0
        with open(tmp, "wb") as f:
            for k, p in enumerate(paths):
                left = cv2.imread(str(p))[:, :, ::-1].copy()
                if k == 0:
                    write_header(f, len(paths), left.shape[0], left.shape[1], step)
                method_t0 = time.time()
                if isinstance(method, GmStereo):
                    right = cv2.imread(str(training / "image_03" / seq / p.name))[:, :, ::-1].copy()
                    depth = fx * base / method(left, right)
                else:
                    depth = method(left)
                method.torch.cuda.synchronize()
                if k >= 5:  # skip warm-up frames in the timing
                    t_net += time.time() - method_t0
                f.write(encode(depth, step).tobytes())
        tmp.rename(out / f"{seq}.u16")
        stats[seq] = {"frames": len(paths), "ms_per_frame": 1000 * t_net / max(1, len(paths) - 5)}
        print(f"{seq}: {len(paths)} frames, {stats[seq]['ms_per_frame']:.1f} ms/frame", flush=True)
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=("sgbm", "gmstereo", "dav2"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--kitti-root", default=None)
    p.add_argument("--seqs", default=",".join(sorted(TRACKING_TRAIN_SEQS + TRACKING_VAL_SEQS)))
    p.add_argument("--step", type=int, default=2)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--unimatch", default=None)
    p.add_argument("--weights", default=None)
    p.add_argument("--hf-model", default="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf")
    a = p.parse_args()

    training = tracking_training_dir(kitti_root(a.kitti_root))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seqs = [s for s in a.seqs.split(",") if not (out / f"{s}.u16").exists()]
    t0 = time.time()
    if a.method == "sgbm":
        from multiprocessing import Pool

        with Pool(a.workers) as pool:
            stats = {s: {"frames": n, "ms_per_frame": 1000 * t}
                     for s, n, t in pool.imap_unordered(
                         _sgbm_seq, [(str(training), s, str(out), a.step) for s in seqs])}
    elif a.method == "gmstereo":
        stats = run_gpu(GmStereo(a.unimatch, a.weights), training, seqs, out, a.step)
    else:
        stats = run_gpu(DepthAnythingMetric(a.hf_model), training, seqs, out, a.step)
    meta = out / "meta.json"
    old = json.loads(meta.read_text()) if meta.exists() else {"per_seq": {}}
    old.update({"method": a.method, "weights": a.weights, "hf_model": a.hf_model if a.method == "dav2" else None,
                "step": a.step, "scale_per_m": SCALE_PER_M})
    old["per_seq"].update(stats)
    meta.write_text(json.dumps(old, indent=2) + "\n")
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
