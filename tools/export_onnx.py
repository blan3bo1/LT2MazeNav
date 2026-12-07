"""Export a pose network to the app's runtime format: ONNX with float16 weights.

The packaged apps run the network with ONNX Runtime instead of PyTorch (about a tenth of the size). ONNX is a
plain protobuf graph: loading it can't run code. Weights are stored as float16 (the same rounding the safetensors
release format uses) and cast back to float32 inside the graph; ONNX Runtime folds those casts at load time, so
the network computes in float32 exactly as before.

    .venv/bin/python tools/export_onnx.py models/bev_v2.f16.safetensors     -> models/bev_v2.f16.onnx
Prints the SHA-256 to pin in lt2nav/modelstore.py (MODELS).
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.model import PoseNet  # noqa: E402
from lt2nav.modelstore import load_checkpoint  # noqa: E402
from lt2nav.netio import IN_W, IN_H, OUTPUTS  # noqa: E402


class _Flat(torch.nn.Module):
    """PoseNet returns a dict; ONNX wants a tuple of named outputs."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        o = self.net(x)
        return tuple(o[k] for k in OUTPUTS)


def fp16_weights(model):
    """float32 initializers -> float16 initializer + Cast(to float32) node with the original name."""
    g = model.graph
    keep, casts = [], []
    for init in g.initializer:
        if init.data_type == onnx.TensorProto.FLOAT and int(np.prod(init.dims)) >= 16:
            a = numpy_helper.to_array(init).astype(np.float16)
            h = numpy_helper.from_array(a, init.name + "__f16")
            keep.append(h)
            casts.append(helper.make_node("Cast", [h.name], [init.name], to=onnx.TensorProto.FLOAT,
                                          name=init.name + "__cast"))
        else:
            keep.append(init)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    return model


def export(src, dst=None):
    src = Path(src)
    stem = src.name.split(".")[0]
    dst = Path(dst) if dst else src.parent / f"{stem}.f16.onnx"
    sd, n_cells, arch = load_checkpoint(src)
    sd = {k: (v.half().float() if v.is_floating_point() else v) for k, v in sd.items()}  # same rounding as release
    net = PoseNet(n_cells, pretrained=False, arch=arch)
    net.load_state_dict(sd, strict=False)
    net.eval()
    x = torch.zeros(1, 3, IN_H, IN_W)
    tmp = dst.with_suffix(".tmp.onnx")
    torch.onnx.export(_Flat(net), (x,), str(tmp), input_names=["image"], output_names=list(OUTPUTS),
                      opset_version=17, do_constant_folding=True, dynamo=False)
    m = onnx.load(str(tmp))
    m = fp16_weights(m)
    m.metadata_props.extend([onnx.StringStringEntryProto(key="format", value="lt2nav-posenet-onnx-1"),
                             onnx.StringStringEntryProto(key="n_cells", value=str(n_cells)),
                             onnx.StringStringEntryProto(key="arch", value=arch)])
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    tmp.unlink()
    h = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"{dst}  {dst.stat().st_size / 1e6:.1f} MB  sha256 {h}")
    return dst, h


if __name__ == "__main__":
    for a in sys.argv[1:]:
        export(a)
