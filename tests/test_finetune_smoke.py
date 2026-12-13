"""Fine-tuning smoke test on a synthetic KITTI-format sample (slow: CPU forward/backward)."""

import json

import pytest

pytestmark = pytest.mark.slow


def test_two_steps_and_export(tmp_path, model_dir, monkeypatch):
    from rt3d import finetune
    from rt3d.export_onnx import export
    from rt3d.kitti import write_synthetic_sample

    root = write_synthetic_sample(tmp_path / "kitti", n_images=6)
    monkeypatch.setenv("KITTI_ROOT", str(root))
    out = tmp_path / "run"
    last = finetune.main(["--model", str(model_dir), "--out", str(out), "--steps", "2",
                          "--batch", "2", "--input-size", "320", "96", "--eval-every", "2",
                          "--val-fraction", "0.34"])
    assert last["step"] == 2 and last["loss"] > 0
    assert 0.0 <= last["val_AP"] <= 1.0
    assert (out / "best.pt").exists() and (out / "last.pt").exists()
    lines = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    assert lines[-1]["step"] == 2

    # The fine-tuned 3-class checkpoint exports with the same tensor interface.
    onnx_path = export(model_dir, tmp_path / "kitti.onnx", num_labels=3, weights=out / "best.pt")
    import onnx

    m = onnx.load(str(onnx_path))
    assert [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim] == [1, 300, 3]
