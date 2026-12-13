"""Raw detector outputs on disk, the common currency of every backend.

<dump_dir>/<image stem>.bin = float32 logits [Q*C] followed by boxes [Q*4]; the C++
bench_detector writes the same format, so Python and C++ backends are scored by one code path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

NUM_QUERIES = 300


def write_dump(path: str | Path, logits: np.ndarray, boxes: np.ndarray) -> None:
    np.concatenate([np.asarray(logits, np.float32).ravel(),
                    np.asarray(boxes, np.float32).ravel()]).tofile(path)


def read_dump(path: str | Path, num_queries: int = NUM_QUERIES) -> tuple[np.ndarray, np.ndarray]:
    a = np.fromfile(path, dtype=np.float32)
    n_boxes = num_queries * 4
    num_classes = (a.size - n_boxes) // num_queries
    if num_classes * num_queries + n_boxes != a.size:
        raise ValueError(f"{path}: size {a.size} does not fit {num_queries} queries")
    return (a[: num_queries * num_classes].reshape(num_queries, num_classes),
            a[num_queries * num_classes:].reshape(num_queries, 4))


def read_list(list_file: str | Path, max_images: int | None = None) -> list[str]:
    names = [n.strip() for n in Path(list_file).read_text().splitlines() if n.strip()]
    return names[:max_images] if max_images else names
