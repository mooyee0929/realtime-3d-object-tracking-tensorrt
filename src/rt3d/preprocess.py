"""Detector preprocessing shared by every backend.

The C++ runtime implements the same function (cpp/src/image.cpp): bilinear resize on the
cv2.INTER_LINEAR sampling grid (half-pixel centres, edge clamp, no antialiasing), scale to
[0, 1], HWC RGB -> CHW float32. Keeping one definition is what makes PyTorch / ONNX Runtime /
TensorRT outputs comparable bit-for-bit up to the network itself.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

INPUT_SIZE = 640


_ZIPS: dict[tuple[int, str], "zipfile.ZipFile"] = {}


def _zip_member(archive: str, member: str) -> bytes:
    """Reads one member, keeping one open handle per (process, archive): safe with forked
    DataLoader workers, and no re-reading of the central directory per image."""
    import os
    import zipfile

    key = (os.getpid(), archive)
    if key not in _ZIPS:
        _ZIPS[key] = zipfile.ZipFile(archive)
    return _ZIPS[key].read(member)


def load_rgb(path: str | Path) -> np.ndarray:
    """Returns an HxWx3 uint8 RGB array. `path` may be "<archive.zip>::<member>" (the same
    convention as the C++ loader), so datasets can stay packed."""
    path = str(path)
    if "::" in path:
        import io

        archive, member = path.split("::", 1)
        with Image.open(io.BytesIO(_zip_member(archive, member))) as im:
            return np.asarray(im.convert("RGB"))
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _taps(src: int, dst: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scale = src / dst
    s = (np.arange(dst, dtype=np.float64) + 0.5) * scale - 0.5
    s = np.maximum(s, 0.0)
    i0 = np.minimum(np.floor(s).astype(np.int64), src - 1)
    i1 = np.minimum(i0 + 1, src - 1)
    frac = (s - i0).astype(np.float32)
    return i0, i1, frac


def preprocess(img: np.ndarray, size: int | tuple[int, int] = INPUT_SIZE) -> np.ndarray:
    """HxWx3 uint8 RGB -> 1x3xHxW float32 in [0, 1]; size is S or (width, height)."""
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError(f"expected HxWx3 uint8, got {img.shape} {img.dtype}")
    out_w, out_h = (size, size) if isinstance(size, int) else size
    h, w, _ = img.shape
    x0, x1, fx = _taps(w, out_w)
    y0, y1, fy = _taps(h, out_h)
    f = img.astype(np.float32)
    top = f[y0][:, x0] + (f[y0][:, x1] - f[y0][:, x0]) * fx[None, :, None]
    bot = f[y1][:, x0] + (f[y1][:, x1] - f[y1][:, x0]) * fx[None, :, None]
    out = (top + (bot - top) * fy[:, None, None]) * np.float32(1.0 / 255.0)
    return np.ascontiguousarray(out.transpose(2, 0, 1)[None])
