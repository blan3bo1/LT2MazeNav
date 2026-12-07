"""Convert a training checkpoint (.pt, a Python pickle) into the release format: float16 safetensors.

safetensors holds only named arrays plus a small string header, so loading it can't run code (unlike torch.load
on a pickle). float16 halves the download (163 MB -> ~85 MB); the network is upcast back to float32 on load.

    .venv/bin/python tools/export_model.py models/bev_v2.pt          -> models/bev_v2.f16.safetensors
Prints the SHA-256 to pin in lt2nav/modelstore.py (MODELS).
"""
import hashlib
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.modelstore import FORMAT  # noqa: E402


def export(src, dst=None):
    src = Path(src)
    dst = Path(dst) if dst else src.with_suffix(".f16.safetensors")
    ck = torch.load(src, map_location="cpu", weights_only=True)
    sd = {}
    for k, v in ck["model"].items():
        v = v.detach().contiguous()
        sd[k] = v.half() if v.is_floating_point() else v
    meta = {"format": FORMAT, "arch": str(ck.get("arch", "resnet34")), "n_cells": str(int(ck["n_cells"]))}
    save_file(sd, str(dst), metadata=meta)
    h = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"{dst}  {dst.stat().st_size / 1e6:.1f} MB  sha256 {h}")
    return dst, h


if __name__ == "__main__":
    for a in sys.argv[1:]:
        export(a)
