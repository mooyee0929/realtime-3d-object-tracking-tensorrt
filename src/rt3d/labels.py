"""Label maps (torch-free)."""

from __future__ import annotations

import json
from pathlib import Path

KITTI_CLASSES = ("Car", "Pedestrian", "Cyclist")


def id2label(model_dir: str | Path) -> dict[int, str]:
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    return {int(k): v for k, v in cfg["id2label"].items()}
