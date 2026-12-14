"""Write a small RT-DETR-shaped ONNX model with fixed random weights, for EP parity tests in CI.

The real detector (RT-DETR R18, about 80 MB) is not in the repository. This model has the same
interface as the exported detector, so the C++ OnnxRuntime backend loads it unchanged:

  images [1, 3, H, W] float in [0, 1]  ->  logits [1, Q, C], pred_boxes [1, Q, 4] (sigmoid cxcywh)

Inside: a strided conv stem, a residual conv block, flattening to tokens, one cross-attention
layer from learned queries to the tokens, an MLP, and class / box heads. Only ops that the
CoreML EP supports are used, so a parity test can require that no node falls back to the CPU.
Weights come from a seeded generator: the file is byte-identical for the same arguments.

  python scripts/make_tiny_detector_onnx.py --out build/tiny_detector.onnx
"""
from __future__ import annotations

import argparse

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build(size: int = 128, queries: int = 50, classes: int = 8, dim: int = 32, seed: int = 0):
    rng = np.random.default_rng(seed)
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def const(name: str, arr: np.ndarray) -> str:
        inits.append(numpy_helper.from_array(np.asarray(arr, dtype=np.float32), name))
        return name

    def shape_const(name: str, shape: list[int]) -> str:
        inits.append(numpy_helper.from_array(np.asarray(shape, dtype=np.int64), name))
        return name

    def he(*shape: int, fan_in: int) -> np.ndarray:
        return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=shape)

    def conv(x: str, name: str, cin: int, cout: int, stride: int, relu: bool = True) -> str:
        w = const(f"{name}.w", he(cout, cin, 3, 3, fan_in=cin * 9))
        b = const(f"{name}.b", rng.normal(0.0, 0.05, size=cout))
        y = f"{name}.out"
        nodes.append(helper.make_node("Conv", [x, w, b], [y], name=name, kernel_shape=[3, 3],
                                      strides=[stride, stride], pads=[1, 1, 1, 1]))
        if relu:
            nodes.append(helper.make_node("Relu", [y], [f"{name}.relu"], name=f"{name}.relu"))
            y = f"{name}.relu"
        return y

    def linear(x: str, name: str, din: int, dout: int, scale: float = 1.0,
               out: str | None = None) -> str:
        w = const(f"{name}.w", he(din, dout, fan_in=din) * scale)
        b = const(f"{name}.b", rng.normal(0.0, 0.05, size=dout))
        y = out or f"{name}.out"
        nodes.append(helper.make_node("MatMul", [x, w], [f"{name}.mm"], name=f"{name}.mm"))
        nodes.append(helper.make_node("Add", [f"{name}.mm", b], [y], name=f"{name}.add"))
        return y

    # Backbone: 128 -> 64 -> 32 (residual block) -> 16, i.e. 256 tokens of width `dim`.
    x = conv("images", "stem1", 3, 16, 2)
    x = conv(x, "stem2", 16, dim, 2)
    r = conv(x, "res1", dim, dim, 1)
    r = conv(r, "res2", dim, dim, 1, relu=False)
    nodes.append(helper.make_node("Add", [x, r], ["res.sum"], name="res.sum"))
    nodes.append(helper.make_node("Relu", ["res.sum"], ["res.out"], name="res.relu"))
    x = conv("res.out", "down", dim, dim, 2)
    side = size // 8
    tokens_n = side * side
    nodes.append(helper.make_node("Reshape", [x, shape_const("flat.shape", [1, dim, tokens_n])],
                                  ["flat"], name="flat"))
    nodes.append(helper.make_node("Transpose", ["flat"], ["tokens"], name="tokens", perm=[0, 2, 1]))

    # Cross-attention from `queries` learned query vectors to the tokens.
    q = const("queries", rng.normal(0.0, 1.0, size=(1, queries, dim)))
    k = linear("tokens", "attn.k", dim, dim)
    v = linear("tokens", "attn.v", dim, dim)
    nodes.append(helper.make_node("Transpose", [k], ["attn.kt"], name="attn.kt", perm=[0, 2, 1]))
    nodes.append(helper.make_node("MatMul", [q, "attn.kt"], ["attn.qk"], name="attn.qk"))
    scale = const("attn.scale", np.array(1.0 / np.sqrt(dim)))
    nodes.append(helper.make_node("Mul", ["attn.qk", scale], ["attn.scaled"], name="attn.scaled"))
    nodes.append(helper.make_node("Softmax", ["attn.scaled"], ["attn.p"], name="attn.softmax", axis=-1))
    nodes.append(helper.make_node("MatMul", ["attn.p", v], ["attn.ctx"], name="attn.ctx"))
    nodes.append(helper.make_node("Add", [q, "attn.ctx"], ["h1"], name="h1"))

    # MLP with a residual connection.
    m = linear("h1", "mlp.fc1", dim, 2 * dim)
    nodes.append(helper.make_node("Relu", [m], ["mlp.relu"], name="mlp.relu"))
    m = linear("mlp.relu", "mlp.fc2", 2 * dim, dim, scale=0.5)
    nodes.append(helper.make_node("Add", ["h1", m], ["h"], name="h"))

    # Heads: class logits and sigmoid boxes, as RT-DETR exports them.
    linear("h", "cls", dim, classes, scale=0.5, out="logits")
    bx = linear("h", "box", dim, 4, scale=0.5)
    nodes.append(helper.make_node("Sigmoid", [bx], ["pred_boxes"], name="pred_boxes"))

    graph = helper.make_graph(
        nodes, "tiny_rtdetr_like",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, queries, classes]),
         helper.make_tensor_value_info("pred_boxes", TensorProto.FLOAT, [1, queries, 4])],
        inits)
    model = helper.make_model(graph, producer_name="rt3d.make_tiny_detector_onnx",
                              opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=128, help="input height and width (multiple of 8)")
    ap.add_argument("--queries", type=int, default=50)
    ap.add_argument("--classes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert a.size % 8 == 0
    model = build(a.size, a.queries, a.classes, seed=a.seed)
    onnx.save(model, a.out)
    n = sum(int(np.prod(t.dims)) for t in model.graph.initializer)
    print(f"wrote {a.out}: {len(model.graph.node)} nodes, {n} parameters")


if __name__ == "__main__":
    main()
