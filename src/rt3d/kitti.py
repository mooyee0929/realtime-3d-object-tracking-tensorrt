"""KITTI object-detection and tracking formats, and a detection dataset for fine-tuning.

The dataset itself must be downloaded by the user after registering at
https://www.cvlibs.net/datasets/kitti/ (see data/README.md). Its location is configurable:
every entry point takes --kitti-root and falls back to the KITTI_ROOT environment variable.

Tracking images may stay inside data_tracking_image_2.zip: set KITTI_IMAGE_ZIP (or pass
image_zip) and frames are read as "<zip>::training/image_02/<seq>/<frame>.png".

Expected layout under KITTI_ROOT:
    object/training/{image_2,label_2,calib}/000000.{png,txt}
    tracking/training/{image_02/0000/000000.png, label_02/0000.txt, calib/0000.txt, oxts/0000.txt}
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rt3d.labels import KITTI_CLASSES


# Sequence split of the KITTI tracking training set used by AB3DMOT and later work
# (Weng et al. 2020): 11 validation sequences, 10 training sequences.
TRACKING_VAL_SEQS = ("0001", "0006", "0008", "0010", "0012", "0013", "0014", "0015", "0016",
                     "0018", "0019")
TRACKING_TRAIN_SEQS = tuple(f"{i:04d}" for i in range(21) if f"{i:04d}" not in TRACKING_VAL_SEQS)


def kitti_root(arg: str | None = None) -> Path:
    root = arg or os.environ.get("KITTI_ROOT")
    if not root:
        raise SystemExit("KITTI location unknown: pass --kitti-root or set KITTI_ROOT")
    p = Path(root)
    if not p.is_dir():
        raise SystemExit(f"KITTI root {p} does not exist")
    return p


def tracking_training_dir(root: str | Path) -> Path:
    """Accepts KITTI_ROOT pointing at the folder that contains `tracking/` or at `tracking/`
    itself; returns .../tracking/training."""
    root = Path(root)
    for cand in (root / "training", root / "tracking" / "training"):
        if (cand / "label_02").is_dir():
            return cand
    raise SystemExit(f"no tracking/training/label_02 under {root}")


def sequence_length(training_dir: Path, seq: str) -> int:
    """Frames in a sequence: one OXTS line per frame (works before images are extracted)."""
    return sum(1 for line in (training_dir / "oxts" / f"{seq}.txt").read_text().splitlines()
               if line.strip())


@dataclass
class KittiObject:
    type: str
    truncated: float
    occluded: int
    alpha: float
    bbox: tuple[float, float, float, float]  # x1 y1 x2 y2 [px]
    dimensions: tuple[float, float, float]   # h w l [m]
    location: tuple[float, float, float]     # x y z in camera coordinates [m] (bottom centre)
    rotation_y: float
    score: float | None = None
    frame: int | None = None                 # tracking labels only
    track_id: int | None = None              # tracking labels only (-1 for DontCare)


def _parse_fields(f: list[str], frame=None, track_id=None) -> KittiObject:
    v = [float(x) for x in f[1:15]]
    return KittiObject(
        type=f[0], truncated=v[0], occluded=int(v[1]), alpha=v[2], bbox=(v[3], v[4], v[5], v[6]),
        dimensions=(v[7], v[8], v[9]), location=(v[10], v[11], v[12]), rotation_y=v[13],
        score=float(f[15]) if len(f) > 15 else None, frame=frame, track_id=track_id)


def parse_object_labels(path: str | Path) -> list[KittiObject]:
    """KITTI object label_2 file: one object per line, 15 (or 16 with score) fields."""
    out = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if f:
            out.append(_parse_fields(f))
    return out


def parse_tracking_labels(path: str | Path) -> list[KittiObject]:
    """KITTI tracking label_02 file: `frame track_id` followed by the object fields."""
    out = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if f:
            out.append(_parse_fields(f[2:], frame=int(f[0]), track_id=int(f[1])))
    return out


def parse_calib(path: str | Path) -> dict[str, np.ndarray]:
    """Calibration file -> {'P2': 3x4, 'R0_rect' or 'R_rect': 3x3, ...}."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
        else:
            parts = line.split()
            if not parts:
                continue
            k, v = parts[0], " ".join(parts[1:])
        vals = np.array([float(x) for x in v.split()])
        if vals.size == 12:
            out[k.strip()] = vals.reshape(3, 4)
        elif vals.size == 9:
            out[k.strip()] = vals.reshape(3, 3)
        else:
            out[k.strip()] = vals
    return out


def oxts_to_poses(rows: np.ndarray) -> np.ndarray:
    """OXTS rows (lat, lon, alt, roll, pitch, yaw, ...) -> N x 3 planar poses (x, y, yaw), first
    frame at the origin; Mercator projection as in the KITTI devkit (same as cpp kitti_io)."""
    er = 6378137.0
    rows = np.atleast_2d(rows)
    scale = math.cos(rows[0, 0] * math.pi / 180.0)
    mx = scale * rows[:, 1] * math.pi * er / 180.0
    my = scale * er * np.log(np.tan((90.0 + rows[:, 0]) * math.pi / 360.0))
    return np.stack([mx - mx[0], my - my[0], rows[:, 5]], axis=1)


class KittiDetection:
    """KITTI object training images with Car / Pedestrian / Cyclist boxes.

    Items are (uint8 HxWx3 RGB image, target) where target follows the Hugging Face DETR
    convention: {"class_labels": int64 [N], "boxes": float32 [N, 4] normalized cxcywh}.
    Other KITTI types (Van, Truck, DontCare, ...) are dropped.
    """

    def __init__(self, root: str | Path, split_ids: list[str] | None = None,
                 subdir: str = "object/training"):
        self.base = Path(root) / subdir
        img_dir = self.base / "image_2"
        if not img_dir.is_dir():
            raise SystemExit(f"{img_dir} not found: is KITTI_ROOT the folder containing object/?")
        self.ids = split_ids or sorted(p.stem for p in img_dir.glob("*.png"))

    def __len__(self) -> int:
        return len(self.ids)

    def annotations(self, i: int) -> list[KittiObject]:
        return [o for o in parse_object_labels(self.base / "label_2" / f"{self.ids[i]}.txt")
                if o.type in KITTI_CLASSES]

    def __getitem__(self, i: int):
        from rt3d.preprocess import load_rgb

        img = load_rgb(self.base / "image_2" / f"{self.ids[i]}.png")
        h, w = img.shape[:2]
        objs = self.annotations(i)
        labels = np.array([KITTI_CLASSES.index(o.type) for o in objs], dtype=np.int64)
        boxes = np.zeros((len(objs), 4), dtype=np.float32)
        for k, o in enumerate(objs):
            x1, y1, x2, y2 = o.bbox
            boxes[k] = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
        return img, {"class_labels": labels, "boxes": boxes}


class KittiTrackingDetection:
    """Frames of KITTI tracking sequences as a detection dataset (Car / Pedestrian / Cyclist),
    for fine-tuning when only the tracking benchmark is available. Same item format as
    KittiDetection. `stride` subsamples frames (consecutive frames are nearly identical)."""

    def __init__(self, root: str | Path, seqs: tuple[str, ...] | list[str], stride: int = 1,
                 image_zip: str | Path | None = None):
        self.base = tracking_training_dir(root)
        self.image_zip = image_zip if image_zip is not None else os.environ.get("KITTI_IMAGE_ZIP")
        self.items: list[tuple[str, int]] = []
        self.labels: dict[str, dict[int, list[KittiObject]]] = {}
        for seq in seqs:
            per_frame: dict[int, list[KittiObject]] = {}
            for o in parse_tracking_labels(self.base / "label_02" / f"{seq}.txt"):
                if o.type in KITTI_CLASSES:
                    per_frame.setdefault(o.frame, []).append(o)
            self.labels[seq] = per_frame
            n = sequence_length(self.base, seq)
            self.items += [(seq, f) for f in range(0, n, stride)]

    def __len__(self) -> int:
        return len(self.items)

    def image_path(self, i: int) -> str:
        """A file path, or "<zip>::training/image_02/<seq>/<frame>.png" when the images are
        read from data_tracking_image_2.zip (KITTI_IMAGE_ZIP) instead of being extracted."""
        seq, f = self.items[i]
        if self.image_zip:
            return f"{self.image_zip}::training/image_02/{seq}/{f:06d}.png"
        return str(self.base / "image_02" / seq / f"{f:06d}.png")

    def annotations(self, i: int) -> list[KittiObject]:
        seq, f = self.items[i]
        return self.labels[seq].get(f, [])

    def __getitem__(self, i: int):
        from rt3d.preprocess import load_rgb

        img = load_rgb(self.image_path(i))
        h, w = img.shape[:2]
        objs = self.annotations(i)
        labels = np.array([KITTI_CLASSES.index(o.type) for o in objs], dtype=np.int64)
        boxes = np.zeros((len(objs), 4), dtype=np.float32)
        for k, o in enumerate(objs):
            x1, y1, x2, y2 = o.bbox
            boxes[k] = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
        return img, {"class_labels": labels, "boxes": boxes}


def split_ids(root: str | Path, val_fraction: float = 0.1, seed: int = 0) -> tuple[list[str], list[str]]:
    """Random train/val split of the object training set (reproducible)."""
    ids = sorted(p.stem for p in (Path(root) / "object/training/image_2").glob("*.png"))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    n_val = max(1, int(round(val_fraction * len(ids))))
    val = sorted(ids[i] for i in perm[:n_val])
    train = sorted(ids[i] for i in perm[n_val:])
    return train, val


def write_synthetic_sample(root: str | Path, n_images: int = 4, seed: int = 0) -> Path:
    """Writes a tiny dataset in the KITTI object/tracking layout (random rectangles on noise),
    for tests and smoke runs only. Returns the root."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    root = Path(root)
    obj = root / "object/training"
    trk = root / "tracking/training"
    for d in (obj / "image_2", obj / "label_2", obj / "calib", trk / "image_02/0000", trk / "calib",
              trk / "oxts"):
        d.mkdir(parents=True, exist_ok=True)
    w, h = 1242, 375
    p2 = "P2: 7.215377e+02 0.0 6.095593e+02 4.485728e+01 0.0 7.215377e+02 1.728540e+02 " \
         "2.163791e-01 0.0 0.0 1.0 2.745884e-03"
    track_lines = []
    for i in range(n_images):
        img = rng.integers(0, 60, (h, w, 3), dtype=np.uint8)
        lines = []
        for k, cls in enumerate(KITTI_CLASSES + ("DontCare",)):
            x1 = int(rng.integers(0, w - 200))
            y1 = int(rng.integers(100, h - 120))
            bw, bh = (160, 90) if cls == "Car" else (50, 110)
            colour = [(200, 40, 40), (40, 200, 40), (40, 40, 200), (90, 90, 90)][k]
            img[y1:y1 + bh, x1:x1 + bw] = colour
            fields = (f"{cls} 0.00 0 -1.57 {x1:.2f} {y1:.2f} {x1 + bw:.2f} {y1 + bh:.2f} "
                      f"1.50 1.60 3.90 1.00 1.65 {10 + 3 * k:.2f} 0.01")
            lines.append(fields)
            track_lines.append(f"{i} {k if cls != 'DontCare' else -1} {fields}")
        Image.fromarray(img).save(obj / "image_2" / f"{i:06d}.png")
        Image.fromarray(img).save(trk / "image_02/0000" / f"{i:06d}.png")
        (obj / "label_2" / f"{i:06d}.txt").write_text("\n".join(lines) + "\n")
        (obj / "calib" / f"{i:06d}.txt").write_text(p2 + "\n")
    (trk / "label_02").mkdir(exist_ok=True)
    oxts = [f"{49.0 + 1e-5 * i} 8.4 110 0 0 1.5707963 " + " ".join(["0"] * 24) for i in range(n_images)]
    # Sequence 0000 and a copy as 0001, so sequence splits can be tested.
    for seq in ("0000", "0001"):
        (trk / "label_02" / f"{seq}.txt").write_text("\n".join(track_lines) + "\n")
        (trk / "calib" / f"{seq}.txt").write_text(p2 + "\n")
        (trk / "oxts" / f"{seq}.txt").write_text("\n".join(oxts) + "\n")
        (trk / "image_02" / seq).mkdir(parents=True, exist_ok=True)
        for i in range(n_images):
            src = trk / "image_02/0000" / f"{i:06d}.png"
            dst = trk / "image_02" / seq / f"{i:06d}.png"
            if not dst.exists():
                dst.write_bytes(src.read_bytes())
    return root
