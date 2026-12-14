"""Render the README demo: a KITTI tracking clip with the tracker's boxes and two bird's-eye views.

Top: the camera frame with the tracked 2-D boxes and track IDs (camera + LiDAR late fusion run).
Bottom: bird's-eye view (camera coordinates, x right, z forward) of the LiDAR scan, the labelled
objects (hollow rings) and the tracker's object positions, for the camera-only height-prior lift
(left) and for late fusion with LiDAR (right). Both tracker runs are `track_dets` on the cached
TensorRT FP16 detections; see scripts/make_figures.sh.

    python scripts/make_demo.py --kitti-root $KITTI_ROOT --seq 0001 --start 255 --frames 90 \
        --camera cam.txt --fusion fusion.txt --out-dir frames/ \
        [--webp demo.webp --webp-width 800] [--poster bev.png --poster-frame 300]
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rt3d.kitti import oxts_to_poses, parse_calib, parse_tracking_labels

CLASSES = ("Car", "Pedestrian", "Cyclist")
# Categorical slots from the chart palette (fixed order); track IDs cycle through them, and the
# ID number printed on every box carries identity, so colour is only a secondary cue.
ID_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CAMERA_COLOR = "#f47230"   # slot 2, orange
FUSION_COLOR = "#257de0"   # slot 1, blue
STEREO_COLOR = "#00b894"   # slot 3, green
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
LIDAR = "#b8b8b8"
DARK_TEXT_ON = {"#f2a600"}  # near-black label inside yellow, white elsewhere

WIDTH = 1000
BEV_X = (-16.0, 16.0)  # metres, lateral
BEV_Z = (0.0, 36.0)    # metres, forward
BEV_H = 330


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    import matplotlib
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def read_tracks(path: Path) -> dict[int, list[tuple]]:
    """KITTI tracking rows -> frame -> [(track_id, cls, x1, y1, x2, y2, x, z)]."""
    out: dict[int, list[tuple]] = defaultdict(list)
    for line in path.read_text().splitlines():
        f = line.split()
        if not f:
            continue
        out[int(f[0])].append((int(f[1]), f[2], *map(float, f[6:10]), float(f[13]), float(f[15])))
    return out


def velo_to_cam(calib: dict[str, np.ndarray]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :4] = calib["Tr_velo_cam"]
    R = np.eye(4)
    R[:3, :3] = calib["R_rect"]
    return R @ T


def load_scan(path: Path, T: np.ndarray) -> np.ndarray | None:
    if not path.exists():
        return None
    pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]
    cam = (T[:3, :3] @ pts.T).T + T[:3, 3]
    # Keep points between about 0.25 m and 2.6 m above the road (camera y points down, camera at
    # 1.65 m) so the ground does not flood the view.
    keep = (cam[:, 1] < 1.4) & (cam[:, 1] > -1.0) & (cam[:, 2] > BEV_Z[0]) & (cam[:, 2] < BEV_Z[1])
    keep &= (cam[:, 0] > BEV_X[0]) & (cam[:, 0] < BEV_X[1])
    return cam[keep][:, [0, 2]]


class Bev:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.s = min((w - 20) / (BEV_X[1] - BEV_X[0]), (h - 40) / (BEV_Z[1] - BEV_Z[0]))
        self.cx = w / 2
        self.by = h - 14

    def px(self, x: float, z: float) -> tuple[float, float]:
        return self.cx + x * self.s, self.by - z * self.s

    def inside(self, x: float, z: float) -> bool:
        return BEV_X[0] < x < BEV_X[1] and BEV_Z[0] < z < BEV_Z[1]


def draw_bev(title: str, color: str, scan, gt, tracks, trails, w: int) -> Image.Image:
    img = Image.new("RGB", (w, BEV_H), SURFACE)
    d = ImageDraw.Draw(img)
    b = Bev(w, BEV_H)
    for z in range(10, int(BEV_Z[1]) + 1, 10):  # range rings as hairlines
        _, y = b.px(0, z)
        d.line([(8, y), (w - 8, y)], fill=GRID, width=1)
        d.text((10, y - 13), f"{z} m", fill=INK_2, font=font(11))
    if scan is not None and len(scan):
        u = np.round(b.cx + scan[:, 0] * b.s).astype(int)
        v = np.round(b.by - scan[:, 1] * b.s).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < BEV_H)
        arr = np.asarray(img).copy()
        arr[v[ok], u[ok]] = tuple(int(LIDAR[i:i + 2], 16) for i in (1, 3, 5))
        img = Image.fromarray(arr)
        d = ImageDraw.Draw(img)
    # Ego vehicle
    x0, y0 = b.px(0, 0)
    d.polygon([(x0, y0 - 12), (x0 - 6, y0 + 2), (x0 + 6, y0 + 2)], fill=INK)
    for x, z in gt:
        if b.inside(x, z):
            u, v = b.px(x, z)
            d.ellipse([u - 7, v - 7, u + 7, v + 7], outline=INK, width=2)
    for tid, pts in trails.items():
        q = [b.px(x, z) for x, z in pts if b.inside(x, z)]
        if len(q) > 1:
            d.line(q, fill=color, width=2, joint="curve")
    for tid, x, z in tracks:
        if b.inside(x, z):
            u, v = b.px(x, z)
            d.ellipse([u - 6, v - 6, u + 6, v + 6], fill=SURFACE)  # 2 px surface ring
            d.ellipse([u - 4, v - 4, u + 4, v + 4], fill=color)
    # Title with a colour key beside the text (text stays in ink colours)
    d.ellipse([10, 9, 20, 19], fill=color)
    d.text((26, 6), title, fill=INK, font=font(14, bold=True))
    return img


def legend_strip(w: int, colors: list[str], scan: bool = True) -> Image.Image:
    img = Image.new("RGB", (w, 26), SURFACE)
    d = ImageDraw.Draw(img)
    f = font(12)
    x = 10
    d.ellipse([x, 8, x + 12, 20], outline=INK, width=2)
    d.text((x + 18, 6), "labelled object (KITTI ground truth)", fill=INK_2, font=f)
    x += 270
    if scan:
        for dx in range(0, 18, 3):
            d.point((x + dx, 14), fill=LIDAR)
            d.point((x + dx + 1, 12), fill=LIDAR)
        d.text((x + 24, 6), "LiDAR points 0.25–2.6 m above the road", fill=INK_2, font=f)
        x += 290
    d.polygon([(x + 6, 6), (x, 20), (x + 12, 20)], fill=INK)
    d.text((x + 18, 6), "ego car", fill=INK_2, font=f)
    x += 80
    for k, c in enumerate(colors):
        d.ellipse([x + 13 * k, 9, x + 13 * k + 10, 19], fill=c)
    d.text((x + 13 * len(colors) + 4, 6), "tracked object, trail = last 1 s", fill=INK_2, font=f)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kitti-root", required=True, help="KITTI tracking root (contains training/)")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--camera", required=True, help="track_dets output, camera height-prior lift")
    ap.add_argument("--fusion", required=True, help="track_dets output, camera + LiDAR late fusion")
    ap.add_argument("--stereo", help="optional third run (camera-only stereo-depth lift), drawn "
                    "between the two; its boxes are then the ones drawn on the image")
    ap.add_argument("--stereo-title", default="Camera only: stereo depth")
    ap.add_argument("--camera-title", default="Camera only: height-prior lift")
    ap.add_argument("--fusion-title", default="Camera + LiDAR late fusion")
    ap.add_argument("--no-scan", action="store_true", help="do not draw the LiDAR points")
    ap.add_argument("--out-dir", required=True, help="one PNG per frame (input for an MP4)")
    ap.add_argument("--webp", help="also write an animated WebP of all frames")
    ap.add_argument("--webp-width", type=int, default=800)
    ap.add_argument("--webp-quality", type=int, default=50)
    ap.add_argument("--poster", help="also write the two bird's-eye views of --poster-frame")
    ap.add_argument("--poster-frame", type=int)
    a = ap.parse_args()

    tr = Path(a.kitti_root) / "training"
    calib = parse_calib(tr / "calib" / f"{a.seq}.txt")
    T = velo_to_cam(calib)
    labels = defaultdict(list)
    for o in parse_tracking_labels(tr / "label_02" / f"{a.seq}.txt"):
        if o.type in CLASSES:
            labels[o.frame].append((o.location[0], o.location[2]))
    runs = [(a.camera_title, CAMERA_COLOR, read_tracks(Path(a.camera)))]
    if a.stereo:
        runs.append((a.stereo_title, STEREO_COLOR, read_tracks(Path(a.stereo))))
    runs.append((a.fusion_title, FUSION_COLOR, read_tracks(Path(a.fusion))))
    box_tracks = runs[1][2] if a.stereo else runs[-1][2]
    trails_all = [defaultdict(lambda: deque(maxlen=10)) for _ in runs]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Trails are kept in the world frame (OXTS poses) and drawn in the current camera frame.
    poses = oxts_to_poses(np.loadtxt(tr / "oxts" / f"{a.seq}.txt"))

    def to_current(trail, fr):
        # Trails are stored in the world (first-frame) frame; express them in frame `fr`.
        x, y, yaw = poses[fr]
        c, s = np.cos(yaw), np.sin(yaw)
        res = []
        for wx, wy in trail:
            dx, dy = wx - x, wy - y
            fx, fy = c * dx + s * dy, -s * dx + c * dy  # ego frame: x forward, y left
            res.append((-fy, fx))                     # camera BEV: x right, z forward
        return res

    def to_world(xc, zc, fr):
        x, y, yaw = poses[fr]
        fx, fy = zc, -xc
        c, s = np.cos(yaw), np.sin(yaw)
        return x + c * fx - s * fy, y + s * fx + c * fy

    pw = WIDTH // len(runs)
    for i, fr in enumerate(range(a.start, a.start + a.frames)):
        img_path = tr / "image_02" / a.seq / f"{fr:06d}.png"
        if not img_path.exists():
            break
        im = Image.open(img_path).convert("RGB")
        sx = WIDTH / im.width
        im = im.resize((WIDTH, round(im.height * sx)), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        for tid, cls, x1, y1, x2, y2, *_ in box_tracks.get(fr, []):
            col = ID_COLORS[tid % len(ID_COLORS)]
            d.rectangle([x1 * sx, y1 * sx, x2 * sx, y2 * sx], outline=col, width=2)
            tag = f"{tid}"
            f = font(12, bold=True)
            tw = d.textlength(tag, font=f)
            d.rectangle([x1 * sx, y1 * sx - 16, x1 * sx + tw + 8, y1 * sx], fill=col)
            d.text((x1 * sx + 4, y1 * sx - 15), tag,
                   fill="#0b0b0b" if col in DARK_TEXT_ON else "#ffffff", font=f)
        header = Image.new("RGB", (WIDTH, 28), SURFACE)
        hd = ImageDraw.Draw(header)
        hd.text((10, 6), f"KITTI tracking {a.seq}, frame {fr}", fill=INK, font=font(14, bold=True))
        hd.text((260, 7), "RT-DETR R18 in TensorRT FP16 -> 3-D lifting -> EKF tracker (C++)",
                fill=INK_2, font=font(13))

        scan = None if a.no_scan else load_scan(tr / "velodyne" / a.seq / f"{fr:06d}.bin", T)
        bevs = []
        for (title, color, tracks), trails in zip(runs, trails_all):
            cur = [(t[0], t[6], t[7]) for t in tracks.get(fr, [])]
            for tid, x, z in cur:
                trails[tid].append(to_world(x, z, fr))
            live = {tid for tid, *_ in cur}
            for tid in list(trails):
                if tid not in live:
                    del trails[tid]
            bevs.append(draw_bev(title, color, scan, labels.get(fr, []), cur,
                                 {k: to_current(v, fr) for k, v in trails.items()}, pw))
        canvas = Image.new("RGB", (WIDTH, header.height + im.height + BEV_H + 26 + 2), SURFACE)
        y = 0
        for part in (header, im):
            canvas.paste(part, (0, y))
            y += part.height
        for k, bev in enumerate(bevs):
            canvas.paste(bev, (k * pw, y))
            if k:
                ImageDraw.Draw(canvas).line([(k * pw, y + 4), (k * pw, y + BEV_H - 4)], fill=GRID, width=1)
        y += BEV_H
        canvas.paste(legend_strip(WIDTH, [c for _, c, _ in runs], not a.no_scan), (0, y + 2))
        canvas.save(out / f"{i:04d}.png")
        if a.poster and fr == a.poster_frame:
            bev_top = header.height + im.height
            canvas.crop((0, bev_top, WIDTH, canvas.height)).save(a.poster, optimize=True)
    print(f"wrote {i + 1} frames to {out}")
    if a.webp:
        frames = []
        for k in range(i + 1):
            f = Image.open(out / f"{k:04d}.png").convert("RGB")
            frames.append(f.resize((a.webp_width, round(f.height * a.webp_width / f.width)),
                                   Image.LANCZOS))
        frames[0].save(a.webp, save_all=True, append_images=frames[1:], duration=100, loop=0,
                       quality=a.webp_quality, method=6)
        print(f"wrote {a.webp}")


if __name__ == "__main__":
    main()
