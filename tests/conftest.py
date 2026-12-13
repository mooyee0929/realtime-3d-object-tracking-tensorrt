import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO / "data/models/rtdetr_r18vd"
COCO_DIR = REPO / "data/coco"


@pytest.fixture(scope="session")
def repo() -> Path:
    os.chdir(REPO)
    return REPO


@pytest.fixture(scope="session")
def model_dir() -> Path:
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("detector weights not downloaded (see data/README.md)")
    return MODEL_DIR


@pytest.fixture(scope="session")
def coco_images() -> list[Path]:
    files = sorted((COCO_DIR / "val2017").glob("*.jpg"))[:3]
    if not files:
        pytest.skip("COCO sample images not downloaded (see data/README.md)")
    return files
