"""Smoke test for packaged builds:  <app> --selftest   (prints SELFTEST OK and exits 0 on success).

Checks the parts a broken bundle usually lacks: torch + torchvision run the network, the maze data loads, the OS
backend imports, the Qt overlay paints (offscreen). With a model file present (or LT2_SELFTEST_DOWNLOAD=1) it
also loads the real, checksum-verified model.
"""
import os
import sys
import time


def run():
    t0 = time.time()
    import numpy as np
    import torch
    from .model import PoseNet, preprocess_bgr
    from .engine import to_canonical
    from .modelstore import MODELS, DEFAULT_MODEL, find, ensure, load_checkpoint
    from .cells import load_cells
    from .world import parts
    from .bev import FloorMap
    from .paths import RES, USER, FROZEN

    print(f"frozen={FROZEN} res={RES} user={USER} torch={torch.__version__}", flush=True)
    frame = np.full((720, 1280, 3), 40, np.uint8)
    x = preprocess_bgr(to_canonical(frame))
    p = find(DEFAULT_MODEL)
    if p is None and os.environ.get("LT2_SELFTEST_DOWNLOAD") == "1":
        p = ensure(DEFAULT_MODEL)
    if p is not None:
        sd, n, arch = load_checkpoint(p)
        net = PoseNet(n, pretrained=False, arch=arch)
        net.load_state_dict(sd, strict=False)
        print("model:", p.name, "verified", flush=True)
    else:
        net = PoseNet(8229, pretrained=False)
        print("model: none available, random weights", flush=True)
    with torch.no_grad():
        o = net.eval()(x)
    assert o["cell"].shape[-1] > 1000 and "bev" in o
    key, centers = load_cells()
    assert len(centers) > 1000
    assert len(parts()) > 100
    FloorMap()
    from .backends import current
    be = current()
    print("backend:", be.NAME, flush=True)
    if sys.platform != "darwin" or os.environ.get("LT2_SELFTEST_QT") == "1":
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication
        from .qt_app import Overlay

        class W:                      # minimal stand-in for the worker
            message = ""

            def hud_lines(self, st, a, d):
                from .worker import Worker
                return Worker.hud_lines(self, st, a, d)

        app = QApplication.instance() or QApplication([])
        ov = Overlay(W(), be)
        ov.resize(640, 360)
        ov.rect_native = (0, 0, 640, 360)
        ov.state = {"shapes": [{"poly": np.array([[100, 300], [320, 120], [540, 300]], float), "fill": (0.2, 0.5, 1, 0.6),
                                "stroke": (1, 1, 1, 0.8)}], "pin": None, "status": "", "dest_label": "Fine Arts Shop",
                    "remaining": 123.0, "door": 3, "door_until": None, "inside": 1.0}
        img = QImage(640, 360, QImage.Format_ARGB32)
        img.fill(0)
        ov.render(img)
        assert img.pixelColor(320, 250).alpha() > 0, "overlay didn't paint"
        print("qt: overlay painted", flush=True)
        del app
    print(f"SELFTEST OK ({time.time() - t0:.1f}s)", flush=True)
    return 0
