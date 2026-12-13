"""PyTorch vs ONNX Runtime parity on real images (slow: loads the detector)."""

import numpy as np
import pytest

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def exported(tmp_path_factory, model_dir):
    from rt3d.export_onnx import export

    return export(model_dir, tmp_path_factory.mktemp("onnx") / "rtdetr.onnx")


def test_onnx_runtime_matches_pytorch(exported, model_dir, coco_images):
    import onnxruntime as ort
    import torch

    from rt3d.detector import load_detector
    from rt3d.parity import compare
    from rt3d.preprocess import load_rgb, preprocess

    model = load_detector(model_dir)
    sess = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
    for path in coco_images:
        x = preprocess(load_rgb(path))
        with torch.no_grad():
            lg, bx = model(torch.from_numpy(x))
        olg, obx = sess.run(["logits", "boxes"], {"images": x})
        r = compare((lg[0].numpy(), bx[0].numpy()), (olg[0], obx[0]))
        assert r["det_recall"] == 1.0 and r["det_precision"] == 1.0, r
        assert r["matched_iou_mean"] > 0.999, r
        assert r["matched_score_abs_max"] < 1e-3, r
        assert r["n_ref_dets"] > 0


def test_graph_interface(exported):
    import onnx

    m = onnx.load(str(exported))
    ins = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]
    outs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]
    assert ins == [("images", [1, 3, 640, 640])]
    assert outs == [("logits", [1, 300, 80]), ("boxes", [1, 300, 4])]
    assert max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")) <= 17


def test_detects_objects_on_coco(model_dir, coco_images):
    """Sanity: the pretrained model finds confident objects on real COCO images."""
    import torch

    from rt3d.detector import load_detector
    from rt3d.postprocess import postprocess
    from rt3d.preprocess import load_rgb, preprocess

    model = load_detector(model_dir)
    img = load_rgb(coco_images[0])
    with torch.no_grad():
        lg, bx = model(torch.from_numpy(preprocess(img)))
    d = postprocess(lg[0].numpy(), bx[0].numpy(), img.shape[1], img.shape[0], score_threshold=0.5)
    assert len(d.scores) >= 1
    assert np.all(d.boxes[:, 2] > d.boxes[:, 0])
