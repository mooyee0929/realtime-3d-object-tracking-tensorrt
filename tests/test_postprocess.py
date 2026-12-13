import numpy as np
import pytest

from rt3d.postprocess import box_iou, postprocess


def test_mirrors_cpp_unit_test():
    logits = np.array([[-5, 2], [1, -5], [3, 0.5]], np.float32)
    boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.1, 0.1, 0.1, 0.1], [0.9, 0.9, 0.2, 0.2]], np.float32)
    d = postprocess(logits, boxes, 100, 200, top_k=2, score_threshold=0.5)
    assert d.labels.tolist() == [0, 1]
    np.testing.assert_allclose(d.boxes[0], [80, 160, 100, 200], atol=1e-4)
    np.testing.assert_allclose(d.boxes[1], [40, 60, 60, 140], atol=1e-4)
    assert d.scores[0] == pytest.approx(1 / (1 + np.exp(-3)))


def test_iou():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    np.testing.assert_allclose(box_iou(a, b)[0], [1.0, 1 / 3, 0.0], atol=1e-6)


@pytest.mark.slow
def test_matches_hugging_face_post_processing():
    torch = pytest.importorskip("torch")
    from transformers import RTDetrImageProcessor
    from transformers.models.rt_detr.modeling_rt_detr import RTDetrObjectDetectionOutput

    rng = np.random.default_rng(0)
    logits = rng.normal(-3, 2, (1, 300, 80)).astype(np.float32)
    boxes = rng.uniform(0.1, 0.9, (1, 300, 4)).astype(np.float32)
    boxes[..., 2:] *= 0.3
    out = RTDetrObjectDetectionOutput(logits=torch.from_numpy(logits), pred_boxes=torch.from_numpy(boxes))
    ref = RTDetrImageProcessor().post_process_object_detection(
        out, threshold=0.3, target_sizes=torch.tensor([[480, 640]]))[0]
    d = postprocess(logits[0], boxes[0], 640, 480, top_k=300, score_threshold=0.3)
    np.testing.assert_allclose(np.sort(d.scores), np.sort(ref["scores"].numpy()), atol=1e-6)
    order_ref = np.lexsort((ref["labels"].numpy(), -ref["scores"].numpy()))
    order = np.lexsort((d.labels, -d.scores))
    np.testing.assert_allclose(d.boxes[order], ref["boxes"].numpy()[order_ref], atol=1e-3)
    assert (d.labels[order] == ref["labels"].numpy()[order_ref]).all()
