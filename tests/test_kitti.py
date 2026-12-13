from pathlib import Path

import numpy as np
import pytest

from rt3d.kitti import (TRACKING_TRAIN_SEQS, TRACKING_VAL_SEQS, KittiDetection,
                        KittiTrackingDetection, kitti_root, tracking_training_dir, oxts_to_poses, parse_calib,
                        parse_object_labels, parse_tracking_labels, split_ids,
                        write_synthetic_sample)


@pytest.fixture()
def sample(tmp_path):
    return write_synthetic_sample(tmp_path / "kitti", n_images=5)


def test_object_labels(sample):
    objs = parse_object_labels(sample / "object/training/label_2/000000.txt")
    assert [o.type for o in objs] == ["Car", "Pedestrian", "Cyclist", "DontCare"]
    assert objs[0].dimensions == (1.5, 1.6, 3.9)
    assert objs[0].bbox[2] - objs[0].bbox[0] == pytest.approx(160)


def test_tracking_labels(sample):
    objs = parse_tracking_labels(sample / "tracking/training/label_02/0000.txt")
    assert len(objs) == 5 * 4
    assert objs[0].frame == 0 and objs[0].track_id == 0
    assert objs[3].type == "DontCare" and objs[3].track_id == -1


def test_calib(sample):
    c = parse_calib(sample / "object/training/calib/000000.txt")
    assert c["P2"].shape == (3, 4)
    assert c["P2"][0, 0] == pytest.approx(721.5377)


def test_dataset_targets(sample):
    ds = KittiDetection(sample)
    assert len(ds) == 5
    img, t = ds[0]
    assert img.shape == (375, 1242, 3)
    assert t["class_labels"].tolist() == [0, 1, 2]  # DontCare dropped
    b = t["boxes"]
    assert ((b >= 0) & (b <= 1)).all()
    objs = ds.annotations(0)
    x1, y1, x2, y2 = objs[0].bbox
    np.testing.assert_allclose(b[0], [(x1 + x2) / 2 / 1242, (y1 + y2) / 2 / 375, (x2 - x1) / 1242,
                                      (y2 - y1) / 375], rtol=1e-5)


def test_split_is_disjoint_and_reproducible(sample):
    tr, va = split_ids(sample, 0.4, seed=1)
    assert set(tr).isdisjoint(va) and len(tr) + len(va) == 5
    assert split_ids(sample, 0.4, seed=1) == (tr, va)


def test_oxts_poses_driving_north():
    rows = np.array([[49.0 + 1e-5 * k, 8.4, 110, 0, 0, np.pi / 2] for k in range(5)])
    p = oxts_to_poses(rows)
    assert p[0].tolist() == [0, 0, np.pi / 2]
    assert abs(p[4, 0]) < 1e-6
    assert p[4, 1] == pytest.approx(4 * 1.1132, rel=0.01)  # same numbers as the C++ test


def test_root_from_env(sample, monkeypatch):
    monkeypatch.setenv("KITTI_ROOT", str(sample))
    assert kitti_root() == sample
    monkeypatch.delenv("KITTI_ROOT")
    with pytest.raises(SystemExit):
        kitti_root()


def test_tracking_split_is_the_ab3dmot_split():
    assert len(TRACKING_VAL_SEQS) == 11 and len(TRACKING_TRAIN_SEQS) == 10
    assert set(TRACKING_VAL_SEQS).isdisjoint(TRACKING_TRAIN_SEQS)


def test_tracking_root_resolution(sample):
    assert tracking_training_dir(sample) == sample / "tracking/training"
    assert tracking_training_dir(sample / "tracking") == sample / "tracking/training"


def test_tracking_frames_as_detection_dataset(sample):
    ds = KittiTrackingDetection(sample, ["0000", "0001"], stride=2)
    assert len(ds) == 2 * 3  # 5 frames per sequence, every 2nd
    img, t = ds[0]
    assert img.shape == (375, 1242, 3)
    assert t["class_labels"].tolist() == [0, 1, 2]
    assert Path(ds.image_path(3)).parent.name == "0001"


def test_tracking_frames_from_zip(sample, tmp_path):
    import zipfile

    zpath = tmp_path / "data_tracking_image_2.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for seq in ("0000", "0001"):
            for f in sorted((sample / "tracking/training/image_02" / seq).glob("*.png")):
                z.write(f, f"training/image_02/{seq}/{f.name}")
    ds_zip = KittiTrackingDetection(sample, ["0001"], image_zip=zpath)
    ds_dir = KittiTrackingDetection(sample, ["0001"], image_zip="")
    assert "::training/image_02/0001/000000.png" in ds_zip.image_path(0)
    a, ta = ds_zip[2]
    b, tb = ds_dir[2]
    assert (a == b).all() and (ta["boxes"] == tb["boxes"]).all()
