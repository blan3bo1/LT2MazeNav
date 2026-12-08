"""The overlay's background work, shared by the macOS (Cocoa) and Windows/Linux (Qt) front ends.

A capture thread grabs the Roblox window; the worker thread reads the exact position from Roblox's debug stats,
runs the route planner and the camera fit (NavEngine) on each new frame, drives the autopilot, and leaves the latest
state for the UI thread to draw.
"""
import json
import os
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from .autopilot import Autopilot
from .imgops import png_bytes
from .paths import LOGS
from .statspanel import PanelFeed
from .world import DESTINATIONS, WAYPOINT

SAVE_EVERY = int(os.environ.get("LT2_SAVE_EVERY", "15"))


def shutdown_and_exit(worker=None, code=0):
    """Quit without the normal interpreter teardown.

    The capture / worker / camera-fit threads keep running while Python and C++ static objects are destroyed on a
    normal exit, and native libraries can abort when a thread touches one that is already gone. So: let go of the
    autopilot's keys, flush the logs, and leave with os._exit, which skips that teardown."""
    import sys
    try:
        if worker is not None:
            worker.paused = True
            worker.autopilot.shutdown()          # releases any key the autopilot is holding
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    for f in (sys.stdout, sys.stderr):
        try:
            f and f.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(code)


def save_frame(stem, frame):
    """Debug frames for tools/replay_live.py: JPEG when OpenCV is installed (source checkouts), else PNG."""
    try:
        import cv2
        cv2.imwrite(str(stem) + ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    except ImportError:
        Path(str(stem) + ".png").write_bytes(png_bytes(frame))


class Worker(threading.Thread):
    def __init__(self, backend, dest, door, fps, debug=False, stream_visible=True):
        super().__init__(daemon=True)
        self.be = backend
        self.debug = debug
        if debug:
            (LOGS / "live_frames").mkdir(parents=True, exist_ok=True)
            self._log = open(LOGS / "live_debug.jsonl", "a")
        self.dest, self.door, self.fps = dest, door, fps
        self.stream_visible = stream_visible
        self.paused = False
        self.lock = threading.Lock()
        self.latest = None          # (content rect, state)
        self.message = "Loading…"
        self.engine = None
        self.waypoint_request = None    # ("set", (x, y, z), maze node or None) | ("clear", None): worker thread
        self.images = {}                # HUD images by key ("map": maze from above, PNG; "world": Lumberland, JPEG)
        self.last_fix = None            # last exact position (debug stats), (x, y, z)
        self.directions = None
        self.grabber = None
        self.prev_dest = dest if dest != WAYPOINT else "fineart"
        self.win = None             # last Roblox window seen by the capture thread
        self.autopilot = Autopilot(frontmost=backend.frontmost)
        self.panel = PanelFeed()        # exact position from Roblox's debug stats panel, when it is open
        self.auto_panel = True          # open the panel (Shift+F3) when it isn't showing
        self.zoom = "normal"            # camera distance setting (vehcam.ZOOMS)
        self._panel_wait = None         # since when the coordinates have been missing while in game
        self._panel_state = None        # None | "trying" | "gave_up"
        self._panel_gave_up = 0.0
        self._panel_opens = self._panel_pages = 0
        self.keysampler = backend.KeySampler()
        self.keysampler.start()

    def set_dest(self, d):
        if d not in DESTINATIONS:
            return
        if d != WAYPOINT:
            self.prev_dest = d
        self.dest = d
        if self.engine:
            self.engine.set_destination(d)

    # ---------------------------------------------------------------------------------- waypoint (map clicks)
    def map_ready(self):
        return "map" in self.images

    def in_maze(self):
        """True while the last exact position is inside the maze cave (no position: whether the destination is
        in the maze)."""
        from .worldroute import in_cave
        if self.last_fix is not None:
            return in_cave(self.last_fix)
        return DESTINATIONS.get(self.dest, {}).get("cat") == "Maze"

    def router_targets(self):
        return self.engine.router.targets if self.engine is not None else {}

    def set_waypoint(self, x, z, radius=3.0, maze=None):
        """Route to the drivable spot at map point (x, z): in the maze when the maze map is showing (maze=True),
        else anywhere on Lumberland's dry ground. False if there's nowhere to drive there. UI thread."""
        if self.engine is None:
            return False
        maze = self.in_maze() if maze is None else maze
        if maze:
            r = self.engine.router
            node = r.node_at_map_point(x, z, radius=radius)
            if node is None:
                return False
            self.waypoint_request = ("set", tuple(float(v) for v in r.xyz[node]), node)
            return True
        from .worldmap import NO_GROUND
        g = self.engine.ground
        v, u = g.cell(x, z)
        if g.water[v, u] or g.h[v, u] == NO_GROUND:
            return False
        self.waypoint_request = ("set", (float(x), float(g.h[v, u]) + 3.0, float(z)), None)
        return True

    def clear_waypoint(self):
        self.waypoint_request = ("clear", None)

    def _apply_waypoint(self):
        req, self.waypoint_request = self.waypoint_request, None
        r = self.engine.router
        if req[0] == "set":
            _, pos, node = req
            DESTINATIONS[WAYPOINT] = {"label": "Waypoint", "pos": pos}
            r.set_waypoint(node)                # maze waypoints route on the maze graph; None clears it there
            self.dest = WAYPOINT
            self.engine.set_destination(WAYPOINT)
        else:
            r.set_waypoint(None)
            DESTINATIONS.pop(WAYPOINT, None)
            if self.dest == WAYPOINT:
                self.dest = self.prev_dest
                self.engine.set_destination(self.prev_dest)

    # ---------------------------------------------------------------------------------- pose for the maps
    def car_pose(self):
        """(x, z, yaw) of the car for the maps (UI thread), or None without a recent position."""
        e = self.engine
        if e is None or self.last_fix is None or time.time() - getattr(self, "t_fix", 0.0) > 2.0:
            return None
        return e.car_pose()

    def capture_isolated(self):
        """True when our own frames can't contain our overlay, so the overlay may be visible to screen capture."""
        g = self.grabber
        if g is None or not hasattr(g, "window_only"):
            return True                 # macOS / Linux: always capture the Roblox window's own picture
        return bool(g.window_only) and g.window_only_failed is None

    def set_stream_visible(self, on):
        g = self.grabber
        if g is not None and hasattr(g, "window_only"):
            g.window_only = bool(on)

    def run(self):
        try:
            from .engine import NavEngine
            from .minimap import base_map
            from .directions import Directions
            from .worldmap import image_bytes, Ground
            self.engine = NavEngine(dest=self.dest, door_override=self.door, zoom=self.zoom)
            self.engine.ground = Ground()
            self.images["map"] = png_bytes(base_map(self.engine.router))
            self.images["world"] = image_bytes()
            self.directions = Directions(self.engine.router, self.engine.roads)
            self.engine.router.node_at_map_point(0.0, 0.0)          # build the lookup now, not on the first click
            self.message = ""
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.message = f"Couldn't start: {e}"
            return
        from .gamestate import GameState
        self.game = GameState(log_dirs=self.be.ROBLOX_LOG_DIRS)
        self._cap = None            # ("ok", (window, image, capture time)) | ("nowin", None) | ("notgame", None)
        self._cap_n = 0
        self._cap_ev = threading.Event()
        threading.Thread(target=self.capture_loop, daemon=True).start()
        nmini, seen = 0, -1
        self.t_tick = time.time()
        if self.debug:
            threading.Thread(target=self._watchdog, daemon=True).start()
        while True:
            self._cap_ev.wait(0.5)
            self._cap_ev.clear()
            try:
                if self.paused or self._cap is None or self._cap_n == seen:
                    continue
                seen = self._cap_n
                t0 = time.time()
                self.tick(self._cap, nmini)
                self.t_tick = time.time()
                if self.debug and self.t_tick - t0 > 0.5:
                    self._debug_event("slow tick", s=round(self.t_tick - t0, 2), kind=self._cap[0])
                nmini += 1
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                if self.debug:
                    self._debug_event("tick error", error=traceback.format_exc(limit=3)[-400:])

    def _debug_event(self, what, **kw):
        try:
            self._log.write(json.dumps({"t": round(time.time(), 3), "event": what, **kw}) + "\n"); self._log.flush()
        except (OSError, ValueError):
            pass

    def _watchdog(self):
        """--debug: frames keep coming but no tick finishes for 5 s -> every thread's stack into logs/stall.txt."""
        import faulthandler
        dumped = False
        while True:
            time.sleep(1.0)
            stuck = time.time() - self.t_tick > 5.0 and not self.paused and self._cap is not None
            if stuck and not dumped:
                with open(LOGS / "stall.txt", "a") as f:
                    f.write(f"\n=== {time.time():.3f} no tick for {time.time() - self.t_tick:.1f} s, capture "
                            f"{self._cap[0]}, captures {self._cap_n}\n")
                    faulthandler.dump_traceback(file=f, all_threads=True)
                self._debug_event("stall", s=round(time.time() - self.t_tick, 1), kind=self._cap[0])
            dumped = stuck

    def capture_loop(self):
        """Grab frames continuously in parallel with processing (grab ~0.1 s, processing ~0.1 s)."""
        grabber = self.grabber = self.be.Grabber()
        if hasattr(grabber, "window_only"):
            grabber.window_only = self.stream_visible
        min_period = 1.0 / self.fps
        while True:
            t0 = time.time()
            try:
                if self.paused:
                    time.sleep(0.1)
                    continue
                w = self.be.find_roblox()
                self.win = w
                if w is None:
                    self._cap = ("nowin", None)
                elif self.game.poll() is False:
                    self._cap = ("notgame", None)
                else:
                    img = grabber.grab(w)
                    t1 = time.time()
                    self._cap = ("ok", (w, img, 0.5 * (t0 + t1))) if img is not None else ("nocap", None)
                self._cap_n += 1
                self._cap_ev.set()
                if self._cap[0] != "ok":
                    if self.debug and self._cap[0] != getattr(self, "_last_kind", "ok"):
                        self._debug_event("capture", kind=self._cap[0])
                    time.sleep(0.3)
                elif self.debug and getattr(self, "_last_kind", "ok") != "ok":
                    self._debug_event("capture", kind="ok")
                self._last_kind = self._cap[0]
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                time.sleep(0.5)
            time.sleep(max(0.0, min_period - (time.time() - t0)))

    def tick(self, cap, nmini):
        kind, data = cap
        if kind == "nowin":
            with self.lock:
                self.latest = None
            self.message = "Roblox window not found"
            return
        if kind == "notgame":
            with self.lock:
                self.latest = None
            if self.engine.fix is not None:
                self.engine.reset_tracking()
            self._panel_state, self._panel_wait = None, None      # a new game: offer the coordinates again
            self._panel_opens = self._panel_pages = 0
            if self.autopilot.enabled:
                self.autopilot.disengage("Autopilot off (left the game)")
            self.message = "Waiting for Lumber Tycoon 2…"
            return
        if kind == "nocap":
            if self.be.NAME == "macOS" and not self.be.capture_allowed():
                self.message = ("Allow Screen Recording for LT2 Maze Nav in System Settings > Privacy & Security, "
                                "then quit and reopen it")
            else:
                self.message = "Can't capture the Roblox window"
            return
        cmdf = LOGS / "cmd.txt"          # --debug: commands from a file (testing without the menu)
        if self.debug and cmdf.exists():
            for c in cmdf.read_text().split():
                if c == "autopilot_on":
                    self.autopilot.engage()
                elif c == "autopilot_off":
                    self.autopilot.disengage("Autopilot off")
                elif c in DESTINATIONS:
                    self.set_dest(c)
                elif c.startswith("dest:") and c[5:] in DESTINATIONS:
                    self.set_dest(c[5:])
            cmdf.unlink()
        if self.waypoint_request is not None:
            self._apply_waypoint()
        win, img, t_cap = data
        x, y, cw, ch = win["content"]
        scale = img.shape[1] / win["bounds"][2]
        frame = img[int(round(win["tb"] * scale)):, :]
        fix = self.panel(frame, t_cap)
        if fix is not None:
            self.last_fix = tuple(float(v) for v in fix[:3])
            self.t_fix = t_cap
        self._panel_autoopen(frame, t_cap)
        keys = self.keysampler.take()
        st = self.engine.step(frame, t=t_cap, keys=keys, fix=fix)  # timestamps = capture time, so drawing can catch up
        self.autopilot.control(st, self.engine, t_cap)
        st["frame_wh"] = (frame.shape[1], frame.shape[0])
        st["scale"] = (cw / frame.shape[1], ch / frame.shape[0])
        self.message = ""
        if self.debug:
            e = self.engine
            vc = e.vcam
            rec = {"t": round(t_cap, 3), "fix": None if fix is None else [round(float(v), 2) for v in fix],
                   "heading": None if e.heading.x is None else round(float(e.heading.x), 3),
                   "cam": None if vc.yaw is None else [round(vc.yaw, 3), round(vc.pitch_p, 3), vc.zoom,
                                                         bool(vc.reversing)],
                   "showing": st.get("showing"), "status": st.get("status", ""),
                   "door": st.get("door"), "rem": st.get("remaining"),
                   "ap": self.autopilot.status if self.autopilot.enabled else "",
                   "keys": [round(keys["thr"], 3), round(keys["steer"], 3), round(keys["t"], 3)]}
            self._log.write(json.dumps(rec) + "\n"); self._log.flush()
            if nmini % SAVE_EVERY == 0:
                save_frame(LOGS / "live_frames" / str(int(t_cap * 1000)), frame)
        self.rate = 0.8 * getattr(self, "rate", 0.0) + 0.2 / max(1e-3, t_cap - getattr(self, "_last_t", t_cap - 1))
        self._last_t = t_cap
        e = self.engine
        st["route_full"] = None
        st["maneuver"] = None
        if st.get("route") is not None and e.anchor.full is not None:
            ahead = e.anchor.full[e.anchor.idx:]
            st["route_full"] = ahead
            try:
                st["maneuver"] = self.directions.next_maneuver(ahead, st.get("remaining"), st["dest_label"],
                                                               ferry=e.ferry_ahead())
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        with self.lock:
            self.latest = ((x, y, cw, ch), st)

    PANEL_WAIT = 3.0     # s in game without the coordinates before starting to open them
    PAGE_STEP = 0.8      # s between key presses (time for the game to draw the result and us to read it)
    MAX_OPENS = 2        # Shift+F3 presses (it toggles: never keep hammering it)
    MAX_PAGES = 10       # Shift+1 presses (cycles the stats pages; the coordinates are on "Streaming")
    RETRY_AFTER = 60.0   # s after a failed attempt before trying again

    def _panel_autoopen(self, frame, t):
        """Bring up the coordinates in Roblox's debug stats so the exact position can be read from them:
        Shift+F3 shows the stats (only when no stats page is showing: it toggles), Shift+1 steps through the pages
        until "Streaming" (the game remembers the last page). One key press at a time, each result read before
        the next. Only while Roblox is the frontmost app (keys go to whatever is) and never while the autopilot drives.
        Whenever the coordinates go missing (closed, a respawn, a rejoin) they are brought back after a few seconds;
        the Display menu toggle turns this off. After a failed attempt it tries again a minute later."""
        if self.panel.visible(t):
            if self._panel_state == "trying":
                print("stats panel: coordinates showing", flush=True)
            self._panel_state, self._panel_wait = None, None
            self._panel_opens = self._panel_pages = 0
            return
        if self._panel_state == "gave_up" and t - self._panel_gave_up > self.RETRY_AFTER:
            self._panel_state, self._panel_wait = None, None
            self._panel_opens = self._panel_pages = 0
        if self._panel_state == "gave_up" or not self.auto_panel or self.autopilot.enabled:
            return
        if not self.be.frontmost(self.win) or not self.be.post_access_ok():
            self._panel_wait = None
            return
        if self._panel_wait is None:
            self._panel_wait = t
            return
        if t - self._panel_wait < (self.PANEL_WAIT if self._panel_state is None else self.PAGE_STEP):
            return
        try:
            if getattr(self, "_keys", None) is None:
                self._keys = self.be.Keys()
            # the stats open with the network page on the left and nothing on the right until Shift+1: look for a
            # page anywhere below the top bar, or a second Shift+F3 would close what the first opened
            if self.panel.sp.any_page(frame[frame.shape[0] // 12:]):
                if self._panel_pages >= self.MAX_PAGES:
                    self._panel_state, self._panel_gave_up = "gave_up", t
                    print("stats panel: no coordinates page found", flush=True)
                    return
                self._keys.combo("shift", "1")
                self._panel_pages += 1
                print("stats panel: Shift+1", flush=True)
            else:
                if self._panel_opens >= self.MAX_OPENS:
                    self._panel_state, self._panel_gave_up = "gave_up", t
                    print("stats panel: didn't open", flush=True)
                    return
                self._keys.combo("shift", "f3")
                self._panel_opens += 1
                print("stats panel: Shift+F3", flush=True)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self._panel_state, self._panel_gave_up = "gave_up", t
            return
        self._panel_state = "trying"
        self._panel_wait = t
        self.panel.t_try = -1e9            # look for the coordinates on the next frame

    def frame_shapes(self, latest, debug_log=None):
        """Shapes to draw now (route extrapolated to the current time), in overlay coordinates. UI thread."""
        (x, y, cw, ch), st = latest
        st = dict(st)
        st["shapes"], st["pin"] = [], None
        if st.get("render") is not None and self.engine is not None:
            fw, fh = st["frame_wh"]
            sx, sy = st["scale"]
            now = time.time()
            shapes, pin = self.engine.render_shapes(st["render"], now, fw, fh, max_ahead=0.4)
            if debug_log is not None:
                d = getattr(self.engine, "_disp", None)
                p = d and d.get("last")
                if p:
                    debug_log.write(json.dumps({"t": round(now, 4), "x": round(p["x"], 3), "z": round(p["z"], 3),
                                                "yaw": round(p["yaw"], 5), "pitch": round(p["pitch"], 5)}) + "\n")
            for sh in shapes:
                sh["poly"] = sh["poly"] * [sx, sy]
            if pin:
                pin = {k: (np.asarray(v) * [sx, sy] if k in ("top", "base") else v) for k, v in pin.items()}
            st["shapes"], st["pin"] = shapes, pin
        return (x, y, cw, ch), st

    def hud_lines(self, st, autopilot_status, debug_text=""):
        """[(text, size, bold, rgba)] for the status box. Both front ends draw these."""
        lines = []
        if self.message:
            lines.append((self.message, 14, True, (1, 0.85, 0.4, 1)))
        elif st is not None:
            if st["status"]:
                lines.append((st["status"], 14, True, (1, 0.85, 0.4, 1)))
            else:
                rem = st.get("remaining")
                lines.append((f"{st['dest_label']}  ·  {rem:.0f} studs" if rem is not None else st["dest_label"], 16, True, (1, 1, 1, 1)))
            if autopilot_status:
                lines.append((autopilot_status + ("  ·  F8 / W A S D to take over" if autopilot_status == "Autopilot on" else ""),
                              13, True, (0.55, 1.0, 0.6, 1)))
            until = st.get("door_until")
            maze = st.get("inside") or DESTINATIONS.get(st.get("dest"), {}).get("cat") == "Maze"
            if until and maze:
                lines.append((f"Maze door slot {st['door']} open until {until.strftime('%a %I:%M %p')}", 12, False,
                              (0.8, 0.85, 0.9, 1)))
        if debug_text:
            lines.append((debug_text, 11, False, (0.7, 0.9, 1.0, 1)))
        return [l for l in lines if l[0]]

    def debug_text(self, st):
        e = self.engine
        sp = float(np.hypot(e.vel[0], e.vel[2])) if e else 0.0
        rev = " · reversing" if e and e.vcam.reversing else ""
        return f"{getattr(self, 'rate', 0):.1f} updates/s · speed {sp:.0f} st/s{rev}"

    def set_zoom(self, zoom):
        self.zoom = zoom
        if self.engine is not None:
            self.engine.set_zoom(zoom)
