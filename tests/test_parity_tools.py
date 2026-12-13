import numpy as np

from rt3d.dumps import read_dump, write_dump
from rt3d.parity import compare


def _fake(seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(-8, 1, (300, 80)).astype(np.float32)
    logits[:5, 3] = 4.0  # five confident detections
    boxes = rng.uniform(0.2, 0.8, (300, 4)).astype(np.float32)
    boxes[:, 2:] *= 0.3
    return logits, boxes


def test_dump_round_trip(tmp_path):
    lg, bx = _fake()
    write_dump(tmp_path / "a.bin", lg, bx)
    lg2, bx2 = read_dump(tmp_path / "a.bin")
    assert (lg == lg2).all() and (bx == bx2).all()


def test_identical_outputs():
    r = compare(_fake(), _fake())
    assert r["raw_box_max_abs"] == 0 and r["raw_logit_max_abs"] == 0
    assert r["det_recall"] == 1.0 and r["det_precision"] == 1.0 and r["n_ref_dets"] == 5
    assert r["matched_iou_mean"] == 1.0 and r["matched_score_abs_max"] == 0.0


def test_shifted_boxes_break_detection_parity():
    lg, bx = _fake()
    bx2 = bx.copy()
    bx2[:5, 0] += 0.05  # move the confident boxes by 32 px
    r = compare((lg, bx), (lg, bx2))
    assert r["raw_box_max_abs"] > 0.04
    assert r["det_recall"] < 0.5


def test_query_reordering_is_not_a_parity_failure():
    lg, bx = _fake()
    perm = np.random.default_rng(1).permutation(300)
    r = compare((lg, bx), (lg[perm], bx[perm]))
    assert r["raw_box_max_abs"] > 0.1  # per-query comparison is meaningless here
    assert r["det_recall"] == 1.0 and r["matched_iou_mean"] == 1.0
