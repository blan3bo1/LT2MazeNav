"""Smoke test for packaged builds:  <app> --selftest   (prints SELFTEST OK and exits 0 on success).

Checks the parts a broken bundle usually lacks: the map data loads (maze, Lumberland roads, world map, places), the
camera tracker fits, routes plan across the map and into the maze, the HUD builds both maps, the OS backend imports,
the Qt overlay paints (offscreen).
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
    from .paths import FROZEN
    from .engine import NavEngine
    from .imgops import png_bytes
    from .minimap import base_map
    from .directions import Directions
    from .hud import Hud
    from .settings import Settings
    from .world import ENTRANCE, DESTINATIONS, WAYPOINT, parts
    from .worldmap import image_bytes, Ground

    print(f"frozen={FROZEN}", flush=True)
    assert len(parts()) > 100
    # The whole pipeline (positions, camera tracker, planner, directions, maps, HUD): a bundle missing a module or a
    # data file fails here.
    eng = NavEngine(dest="fineart")
    eng.ground = Ground()
    # drive into the maze from the entrance (heading +z, i.e. yaw pi): the vehicle camera must follow, and the arrows show
    path = [np.array(ENTRANCE, float) + [0, 0, 2.0 * i] for i in range(12)]
    for i, fix in enumerate(path):
        st = eng.step(np.full((720, 1280, 3), 40, np.uint8), t=i * 0.1, keys={"thr": 0.0, "steer": 0.0, "t": i * 0.1},
                      fix=fix)
    assert st.get("fix") and eng.vcam.ready and abs(abs(eng.vcam.yaw) - np.pi) < 0.05, "vehicle camera heading"
    assert st["showing"] and st["shapes"], "no arrows drawn"
    # reversing back out: the car (and the camera) still face into the maze
    for i, fix in enumerate(path[::-1][:6]):
        eng.step(np.full((720, 1280, 3), 40, np.uint8), t=1.2 + i * 0.1, keys={"thr": -1.0, "steer": 0.0, "t": 0}, fix=fix)
    assert eng.vcam.reversing and abs(abs(eng.vcam.yaw) - np.pi) < 0.05, "reversing turned the camera round"
    r = eng.router
    route = r.route(np.array(ENTRANCE, float), 1, "fineart")
    assert route is not None and len(route) > 10
    dirs = Directions(r, eng.roads)
    man = dirs.next_maneuver(route, None, "Fine Arts Shop")
    assert man and man["text"]
    # across Lumberland: Wood R Us -> Link's Logic needs the ferry; Wood R Us -> Fine Arts ends in the maze
    wru = np.array(DESTINATIONS["p:wood_r_us"]["pos"], float)
    wroute = eng.planner.route(wru, 1, "p:link_s_logic")
    assert wroute is not None and len(wroute) > 10 and eng.planner.ferry_at is not None, "no ferry route"
    wman = dirs.next_maneuver(wroute, None, "Link's Logic", ferry=eng.planner.ferry_at)
    assert wman and wman["text"]
    mroute = eng.planner.route(wru, 1, "fineart")
    assert mroute is not None and np.linalg.norm(mroute[-1] - DESTINATIONS["fineart"]["pos"]) < 30
    img = base_map(r)
    images = {"map": png_bytes(img), "world": image_bytes()}
    assert images["map"][:4] == b"\x89PNG" and images["world"][:2] == b"\xff\xd8"
    # a waypoint picked on the maze map: a spot along the route
    q = route[len(route) // 2]
    node = r.node_at_map_point(q[0], q[2])
    assert node is not None, "map point on the route not accepted"
    DESTINATIONS[WAYPOINT] = {"label": "Waypoint", "pos": tuple(r.xyz[node])}
    r.set_waypoint(node)
    wp_route = r.route(np.array(ENTRANCE, float), 1, WAYPOINT)
    assert wp_route is not None and len(wp_route) > 10
    r.set_waypoint(None)
    del DESTINATIONS[WAYPOINT]

    class _W:                       # the bits of Worker the HUD uses
        dest = "fineart"
        maze = True

        def __init__(self): self.images = images
        def map_ready(self): return True
        def in_maze(self): return _W.maze
        def router_targets(self): return r.targets
        def car_pose(self): return (route[5][0], route[5][2], 0.5) if _W.maze else (wru[0], wru[2], 0.5)
        def set_dest(self, k): pass
        def set_waypoint(self, x, z, radius=3.0, maze=None): return True
        def clear_waypoint(self): pass

    import tempfile
    from pathlib import Path
    hud = Hud(_W(), Settings(Path(tempfile.gettempdir()) / "lt2nav_selftest_settings.json"))
    hst = {"route_full": route, "maneuver": man, "remaining": 500.0, "showing": True, "status": "", "dest": "fineart"}
    n_cmds = len(hud.build(1280, 720, hst))
    hud.big_open = True
    n_big = len(hud.build(1280, 720, hst))
    _W.maze = False
    wst = {"route_full": wroute, "maneuver": wman, "remaining": 3000.0, "showing": True, "status": "",
           "dest": "p:link_s_logic"}
    hud.big_open = False
    hud.big_open = True                       # reopened outside the maze: the Lumberland map
    n_world = len(hud.build(1280, 720, wst))
    # big map: zoom about the cursor, pan by dragging, click the maze outline, back with the Lumberland button
    from .hud import MAZE, WORLD
    L = hud._layout
    bx, by, bw, bh = L["big"]
    cx, cy = bx + bw / 2, by + bh / 2
    assert hud.big_frame is WORLD
    c0 = np.array(hud.big_center, float)
    assert hud.scroll(cx, cy, 3) and hud.big_zoom > 1.5, "big map didn't zoom"
    hud.press(cx, cy); hud.drag(cx + 60, cy + 40); hud.release(cx + 60, cy + 40)
    assert np.linalg.norm(np.array(hud.big_center) - c0) > 1, "big map didn't pan"
    hud.big_zoom = 1.0
    hud.build(1280, 720, wst)
    mx, my, mw, mh = hud._maze_rect(hud._big_view(hud._layout))
    hud.press(mx + mw / 2, my + mh / 2); hud.release(mx + mw / 2, my + mh / 2)
    assert hud.big_frame is MAZE, "clicking the maze didn't open the maze map"
    hud.build(1280, 720, wst)
    wx, wy, ww, wh = hud._layout["big_world"]
    hud.press(wx + ww / 2, wy + wh / 2); hud.release(wx + ww / 2, wy + wh / 2)
    assert hud.big_frame is WORLD, "the Lumberland button didn't go back"
    hud.big_open = False
    _W.maze = True
    assert n_cmds > 10 and n_big > 10 and n_world > 10
    print(f"pipeline: {len(st)} state keys, maze route {len(route)} points ({man['text']}), "
          f"world route {len(wroute)} points ({wman['text']}), waypoint route {len(wp_route)} points, "
          f"hud {n_cmds}/{n_big}/{n_world} cmds", flush=True)
    _test_statspanel()
    from .backends import current
    be = current()
    print("backend:", be.NAME, flush=True)
    if sys.platform == "darwin":
        import importlib            # PyObjC checks the view classes' method signatures on import
        importlib.import_module(".overlay_app", __package__)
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
        himg = QImage(1280, 720, QImage.Format_ARGB32)
        himg.fill(0)
        from PySide6.QtGui import QPainter
        qp = QPainter(himg)
        paint_cmds(qp, hud.build(1280, 720, hst), {k: QImage.fromData(v) for k, v in images.items()})
        qp.end()
        assert any(himg.pixelColor(x, y).alpha() > 0 for x in range(0, 1280, 16) for y in range(0, 720, 16)), \
            "HUD didn't paint"
        print("qt: overlay and HUD painted", flush=True)
        if sys.platform == "win32" and os.environ.get("LT2_SELFTEST_WGC") == "1":
            _test_window_capture(app)
        del app
    print(f"SELFTEST OK ({time.time() - t0:.1f}s)", flush=True)
    return 0
