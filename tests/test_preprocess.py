import cv2
import numpy as np
import pytest

from rt3d.preprocess import preprocess


@pytest.mark.parametrize("shape,size", [((375, 1242), 640), ((480, 640), 640), ((100, 77), 640),
                                        ((375, 1242), (1280, 384))])
def test_matches_cv2_inter_linear(shape, size):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
    out = preprocess(img, size)
    w, h = (size, size) if isinstance(size, int) else size
    assert out.shape == (1, 3, h, w) and out.dtype == np.float32
    ref = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    # cv2 uses fixed-point weights and rounds to uint8: at most one grey level apart.
    assert np.abs(out[0].transpose(1, 2, 0) - ref).max() <= 1.0 / 255.0 + 1e-6


def test_identity_and_range():
    img = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    out = preprocess(img, 4)
    np.testing.assert_allclose(out[0].transpose(1, 2, 0), img / 255.0, atol=1e-7)


def test_same_numbers_as_cpp_unit_test():
    # Mirrors cpp/tests/test_image.cpp: 2 -> 4 pixel upsampling.
    img = np.array([[[0, 0, 0], [200, 200, 200]]], dtype=np.uint8)
    out = preprocess(img, (4, 1))[0, 0, 0] * 255
    np.testing.assert_allclose(out, [0, 50, 150, 200], atol=1e-3)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        preprocess(np.zeros((4, 4), np.uint8))
