import json

import pytest

from rt3d.coco_eval import coco_category_map
from tests.conftest import COCO_DIR, MODEL_DIR


def test_category_map_matches_names_with_aliases():
    ann = COCO_DIR / "annotations/instances_val2017.json"
    if not ann.exists() or not (MODEL_DIR / "config.json").exists():
        pytest.skip("COCO annotations / model config not downloaded")
    from rt3d.labels import id2label

    cats = json.loads(ann.read_text())["categories"]
    m = coco_category_map(cats, id2label(MODEL_DIR))
    assert len(m) == 80 and m[0] == 1 and m[79] == 90  # person ... toothbrush


def test_category_map_rejects_reordered_labels():
    cats = [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}]
    assert coco_category_map(cats, {0: "person", 1: "car"}) == {0: 1, 1: 3}
    with pytest.raises(ValueError):
        coco_category_map(cats, {0: "car", 1: "person"})
