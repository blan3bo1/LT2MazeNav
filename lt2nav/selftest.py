"""Smoke test for packaged builds:  <app> --selftest   (prints SELFTEST OK and exits 0 on success).

Checks the parts a broken bundle usually lacks: ONNX Runtime runs the real network (checksum-verified; downloaded
first with LT2_SELFTEST_DOWNLOAD=1), the maze data loads, the OS backend imports, the Qt overlay paints (offscreen).
"""
import os
import sys
import time


def _test_statspanel():
    """Read a real capture of Roblox's debug stats (8 px characters: 100 % Windows / non-Retina Mac) at the text sizes
    of other displays (Windows display scaling 125..300 %, Retina). Source checkouts only (tests/data)."""
    from pathlib import Path
    import numpy as np
    from .imgops import resize_area
    from .statspanel import PanelFeed
    f = Path(__file__).resolve().parents[1] / "tests" / "data" / "stats_streaming_8px.npz"
    if not f.exists():
        return
    z = np.load(f)
    crop, xyz = z["bgr"], tuple(z["xyz"])
    for k in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
        c = crop if k == 1 else resize_area(crop, round(crop.shape[1] * k), round(crop.shape[0] * k))
        frame = np.zeros((c.shape[0] * 3 + 40, c.shape[1] * 2 + 60, 3), np.uint8)
        frame[:] = (40, 70, 40)
        y0, x0 = frame.shape[0] - c.shape[0] - 20, frame.shape[1] - c.shape[1] - 30      # bottom right, like the game
        frame[y0:y0 + c.shape[0], x0:x0 + c.shape[1]] = c
        r = PanelFeed()(frame, 0.0)
        assert r is not None and np.allclose(r, xyz, atol=0.006), f"stats panel at {k * 100:.0f} %: read {r}"
    print("stats panel: read at 100-300 % text size", flush=True)


def _test_window_capture(app):
    """Windows Graphics Capture of one of our own windows: does window-only capture work on this machine?"""
    from PySide6.QtWidgets import QWidget
    from PySide6.QtCore import Qt
    from .backends.win import WindowCapture
    w = QWidget(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
    w.setStyleSheet("background: rgb(255, 0, 255);")
    w.setGeometry(100, 100, 320, 200)
    w.show()
    for _ in range(20):
        app.processEvents(); time.sleep(0.02)
    try:
        try:
            cap = WindowCapture(int(w.winId()))
        except Exception as e:  # noqa: BLE001   (reported, not fatal: some CI machines have no capture support)
            print("wgc: unavailable:", e, flush=True)
            return
        t0 = time.time()
        img = None
        while img is None and time.time() - t0 < 5:
            app.processEvents(); time.sleep(0.05)
            img = cap.latest()
        cap.stop()
        if img is None:
            print("wgc: no frames", flush=True)
        else:
            c = img[img.shape[0] // 2, img.shape[1] // 2]
            print(f"wgc: {img.shape[1]}x{img.shape[0]} frame, centre BGR {tuple(int(v) for v in c)}", flush=True)
            ok = c[0] > 200 and c[1] < 60 and c[2] > 200
            print("wgc:", "OK" if ok else "WRONG PICTURE", flush=True)
            assert ok, "window capture returned the wrong picture"
    finally:
        w.close()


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
        # The whole pipeline (tracker, router, directions, map, HUD), so a bundle missing a module fails here.
        from .engine import NavEngine
        from .imgops import png_bytes
        from .minimap import base_map
        from .directions import Directions
        from .hud import Hud
        from .settings import Settings
        from .world import ENTRANCE, DESTINATIONS, WAYPOINT
        eng = NavEngine(p, dest="fineart")
        rng = np.random.default_rng(0)
        for i in range(4):
            st = eng.step(rng.integers(0, 255, (720, 1280, 3), np.uint8), t=i * 0.1,
                          keys={"thr": 0.0, "steer": 0.0, "t": i * 0.1})
        r = eng.router
        route = r.route(np.array(ENTRANCE, float), 1, "fineart")
        assert route is not None and len(route) > 10
        man = Directions(r).next_maneuver(route, None, "Fine Arts Shop")
        assert man and man["text"]
        img = base_map(r)
        assert png_bytes(img)[:4] == b"\x89PNG"
        # a waypoint picked on the map: a spot along the route
        q = route[len(route) // 2]
        node = r.node_at_map_point(q[0], q[2])
        assert node is not None, "map point on the route not accepted"
        DESTINATIONS[WAYPOINT] = {"label": "Waypoint", "pos": tuple(r.xyz[node])}
        r.set_waypoint(node)
        wroute = r.route(np.array(ENTRANCE, float), 1, WAYPOINT)
        assert wroute is not None and len(wroute) > 10
        r.set_waypoint(None)
        del DESTINATIONS[WAYPOINT]

        class _W:                       # the bits of Worker the HUD uses
            dest = "fineart"
            images = {"map": png_bytes(img)}

            def map_ready(self): return True
            def router_targets(self): return r.targets
            def display_pose(self): return {"x": route[5][0], "z": route[5][2], "yaw": 0.5}
            def tracker_yaw(self): return 0.5
            def set_dest(self, k): pass
            def set_waypoint(self, x, z, radius=3.0): return True
            def clear_waypoint(self): pass

        import tempfile
        from pathlib import Path
        hud = Hud(_W(), Settings(Path(tempfile.gettempdir()) / "lt2nav_selftest_settings.json"))
        hst = {"route_full": route, "maneuver": man, "remaining": 500.0, "showing": True, "status": "", "dest": "fineart"}
        n_cmds = len(hud.build(1280, 720, hst))
        hud.big_open = True
        n_big = len(hud.build(1280, 720, hst))
        assert n_cmds > 10 and n_big > 10
        print(f"pipeline: {len(st)} state keys, route {len(route)} points, next: {man['text']}, "
              f"waypoint route {len(wroute)} points, map {img.shape[1]}x{img.shape[0]}, hud {n_cmds}/{n_big} cmds",
              flush=True)
    else:
        print("model: none available (set LT2_SELFTEST_DOWNLOAD=1 to test the network)", flush=True)
    _test_statspanel()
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
        from .qt_app import paint_cmds
        if p is not None:
            himg = QImage(1280, 720, QImage.Format_ARGB32)
            himg.fill(0)
            from PySide6.QtGui import QPainter
            qp = QPainter(himg)
            hud.big_open = False
            paint_cmds(qp, hud.build(1280, 720, hst), {"map": QImage.fromData(_W.images["map"], "PNG")})
            qp.end()
            assert himg.pixelColor(1100, 600).alpha() > 0, "HUD didn't paint"
        print("qt: overlay and HUD painted", flush=True)
        if sys.platform == "win32" and os.environ.get("LT2_SELFTEST_WGC") == "1":
            _test_window_capture(app)
        del app
    print(f"SELFTEST OK ({time.time() - t0:.1f}s)", flush=True)
    return 0
