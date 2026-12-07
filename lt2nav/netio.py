"""Network input / output helpers that don't need PyTorch (the packaged apps run the network with ONNX Runtime).

preprocess() matches model.preprocess_bgr exactly; OUTPUTS is the output order of the exported ONNX graph.
"""
import math

import numpy as np

IN_W, IN_H = 384, 216
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
OUTPUTS = ("cell", "yaw", "pitch", "height", "inside", "bev")


def preprocess(img_bgr):
    """uint8 BGR canonical image (any size, 16:9) -> normalized float32 array (1,3,IN_H,IN_W)."""
    from .imgops import resize_area
    im = resize_area(img_bgr, IN_W, IN_H)
    x = np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1)[None], np.float32) / np.float32(255.0)
    return (x - MEAN) / STD


def softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-float(z)))


def soft_argmax_local(prob, centers, k=12):
    """Probability over cells -> position estimate using the top cell and its neighbourhood."""
    i = int(np.argmax(prob))
    d = np.linalg.norm(centers - centers[i], axis=1)
    nb = np.argsort(d)[:k]
    w = prob[nb] / max(prob[nb].sum(), 1e-9)
    return (centers[nb] * w[:, None]).sum(0), i


def yaw_from_bins(prob):
    """Circular local soft-argmax over yaw bins -> radians."""
    n = len(prob)
    i = int(np.argmax(prob))
    idx = (np.arange(-3, 4) + i) % n
    ang = (idx + 0.5) * 2 * math.pi / n - math.pi
    w = prob[idx]
    return math.atan2((np.sin(ang) * w).sum(), (np.cos(ang) * w).sum())


class OnnxNet:
    """The pose network on ONNX Runtime. Returns the same dict of outputs as PoseNet, as numpy arrays."""

    def __init__(self, path, prefer_gpu=None):
        # CPU by default: it matches the PyTorch results to float rounding (CoreML is faster on a Mac, but computes in
        # reduced precision and its outputs drift a little more). LT2_COREML=1 opts in.
        if prefer_gpu is None:
            import os
            prefer_gpu = os.environ.get("LT2_COREML") == "1"
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        avail = ort.get_available_providers()
        prov = [p for p in (("CoreMLExecutionProvider",) if prefer_gpu else ()) if p in avail] + ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(path), so, providers=prov)
        self.providers = self.sess.get_providers()
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.n_cells = int(meta.get("n_cells", 0))
        self.has_bev = True

    def __call__(self, x):
        outs = self.sess.run(list(OUTPUTS), {"image": x})
        return dict(zip(OUTPUTS, outs))


class TorchNet:
    """The pose network on PyTorch (source checkouts / training checkpoints). Same interface as OnnxNet."""

    def __init__(self, path, device=None):
        import torch
        from .model import PoseNet
        from .modelstore import load_checkpoint
        self.torch = torch
        self.dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        sd, n_cells, arch = load_checkpoint(path)
        self.model = PoseNet(n_cells, pretrained=False, arch=arch)
        self.model.load_state_dict(sd, strict=False)
        self.model.to(self.dev).eval()
        self.n_cells = n_cells
        self.has_bev = any(k.startswith("bev.") for k in sd)
        self.providers = [str(self.dev)]

    def __call__(self, x):
        with self.torch.no_grad():
            o = self.model(self.torch.from_numpy(x).to(self.dev))
        return {k: v.float().cpu().numpy() for k, v in o.items()}


def load_net(path, device=None):
    """ONNX Runtime for .onnx files (packaged apps), PyTorch for training checkpoints / safetensors."""
    from pathlib import Path
    if Path(path).suffix == ".onnx":
        from .modelstore import verify
        verify(path)
        return OnnxNet(path)
    return TorchNet(path, device)
