"""Convert Google's YAMNet weights to the ONNX file SKYWATCH ships (skywatch/data/models/yamnet_*.onnx).

    curl -O https://storage.googleapis.com/audioset/yamnet.h5
    uv run --with h5py --with onnx python tools/export_yamnet.py yamnet.h5 skywatch/data/models/yamnet_fp16.onnx

YAMNet is a MobileNet-v1 trained on AudioSet, released by Google under Apache-2.0
(https://github.com/tensorflow/models/tree/master/research/audioset/yamnet). Only the format
changes here: batch norms are folded into the convolutions and weights are stored as float16.
The log-mel front end is not in the graph; it lives in skywatch/perception/yamnet.py.

Input  ``mel``: (N, 1, 96, 64) log-mel patches.  Outputs ``scores``: (N, 521), ``embedding``: (N, 1024).
"""

from __future__ import annotations

import argparse
import hashlib

import h5py
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

H5_SHA256 = "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744"
BN_EPS = 1e-4
STRIDES = [1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1]   # depthwise strides of layers 2..14


def build(h5: h5py.File) -> onnx.ModelProto:
    nodes, inits = [], []

    def const(name: str, a: np.ndarray) -> str:
        inits.append(numpy_helper.from_array(a.astype(np.float16), name + "_f16"))
        nodes.append(helper.make_node("Cast", [name + "_f16"], [name], to=TensorProto.FLOAT))
        return name

    def conv(x: str, name: str, path: str, stride: int, depthwise: bool) -> str:
        k = h5[f"{path}/{path}/{'depthwise_kernel' if depthwise else 'kernel'}:0"][()]
        bn = {p: h5[f"{path}/bn/{path}/bn/{p}:0"][()] for p in ("beta", "moving_mean", "moving_variance")}
        w = k.transpose(2, 3, 0, 1) if depthwise else k.transpose(3, 2, 0, 1)      # -> (out, in/group, h, w)
        g = 1 / np.sqrt(bn["moving_variance"] + BN_EPS)
        size = w.shape[2]
        # TensorFlow "SAME": stride 2 on an even size pads only after, stride 1 pads both sides
        pads = [0, 0, 0, 0] if size == 1 else [0, 0, 1, 1] if stride == 2 else [1, 1, 1, 1]
        nodes.append(helper.make_node(
            "Conv", [x, const(name + "_w", w * g[:, None, None, None]), const(name + "_b", bn["beta"] - bn["moving_mean"] * g)],
            [name], kernel_shape=[size, size], strides=[stride, stride], pads=pads, group=w.shape[0] if depthwise else 1))
        nodes.append(helper.make_node("Relu", [name], [name + "_relu"]))
        return name + "_relu"

    x = conv("mel", "l1", "layer1/conv", 2, False)
    for i, s in enumerate(STRIDES, start=2):
        x = conv(x, f"l{i}d", f"layer{i}/depthwise_conv", s, True)
        x = conv(x, f"l{i}p", f"layer{i}/pointwise_conv", 1, False)
    nodes.append(helper.make_node("GlobalAveragePool", [x], ["pool"]))
    nodes.append(helper.make_node("Flatten", ["pool"], ["embedding"], axis=1))
    nodes.append(helper.make_node("Gemm", ["embedding", const("fc_w", h5["logits/logits/kernel:0"][()].T),
                                           const("fc_b", h5["logits/logits/bias:0"][()])], ["logits"], transB=1))
    nodes.append(helper.make_node("Sigmoid", ["logits"], ["scores"]))
    graph = helper.make_graph(
        nodes, "yamnet", [helper.make_tensor_value_info("mel", TensorProto.FLOAT, ["N", 1, 96, 64])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["N", 521]),
         helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["N", 1024])], inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="skywatch/tools/export_yamnet.py")
    m.ir_version = 8
    m.doc_string = "YAMNet (Google, Apache-2.0), converted from yamnet.h5"
    onnx.checker.check_model(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("h5")
    ap.add_argument("out")
    a = ap.parse_args()
    with open(a.h5, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != H5_SHA256:
        raise SystemExit(f"{a.h5}: sha256 {digest} is not the published file ({H5_SHA256})")
    with h5py.File(a.h5) as h:
        onnx.save(build(h), a.out)
    with open(a.out, "rb") as f:
        print(a.out, hashlib.sha256(f.read()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
