"""Smoke test for packaged builds:  <app> --selftest   (prints SELFTEST OK and exits 0 on success).

Checks the parts a broken bundle usually lacks: ONNX Runtime runs the real network (checksum-verified; downloaded
first with LT2_SELFTEST_DOWNLOAD=1), the maze data loads, the OS backend imports, the Qt overlay paints (offscreen).
"""
import os
import sys
import time


def run():
    t0 = time.time()
    import numpy as np
    import onnxruntime
    from .engine import to_canonical
    from .modelstore import DEFAULT_MODEL, find
    from .netio import load_net, preprocess
    from .cells import load_cells
    from .world import parts
    from .bev import FloorMap
    from .paths import FROZEN

    print(f"frozen={FROZEN} onnxruntime={onnxruntime.__version__}", flush=True)
    frame = np.full((720, 1280, 3), 40, np.uint8)
    p = find(DEFAULT_MODEL)
    if (p is None or p.suffix != ".onnx") and os.environ.get("LT2_SELFTEST_DOWNLOAD") == "1":
        from .modelstore import download
        p = download(DEFAULT_MODEL)
    if p is not None:
        net = load_net(p)
        o = net(preprocess(to_canonical(frame)))
        assert o["cell"].shape[-1] > 1000 and o["bev"].shape[-1] > 8
        print("model:", p.name, "verified, ran on", ",".join(getattr(net, "providers", [])), flush=True)
        # The whole pipeline (tracker, router, minimap drawing, PNG), so a bundle missing a module fails here.
        from .engine import NavEngine
        from .imgops import png_bytes
        from .minimap import MiniMap
        from .world import ENTRANCE
        eng = NavEngine(p, dest="fineart")
        rng = np.random.default_rng(0)
        for i in range(4):
            st = eng.step(rng.integers(0, 255, (720, 1280, 3), np.uint8), t=i * 0.1,
                          keys={"thr": 0.0, "steer": 0.0, "t": i * 0.1})
        route = eng.router.route(np.array(ENTRANCE, float), 1, "fineart")
        img = MiniMap(eng.router).render(route=route, cam=np.array(ENTRANCE, float), yaw=0.3, dest="fineart")
        assert png_bytes(img)[:4] == b"\x89PNG" and route is not None and len(route) > 10
        print(f"pipeline: {len(st)} state keys, route {len(route)} points, minimap {img.shape[1]}x{img.shape[0]}",
              flush=True)
    else:
        print("model: none available (set LT2_SELFTEST_DOWNLOAD=1 to test the network)", flush=True)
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
