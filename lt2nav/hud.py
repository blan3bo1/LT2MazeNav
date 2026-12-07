"""The clickable HUD: turn-by-turn box, minimap with zoom buttons, and the big map for picking a waypoint.

Toolkit-neutral: Hud.build() returns a list of drawing commands in overlay coordinates (logical pixels of the game
area), and Hud.click() handles a click at a point. The macOS (Cocoa) and Windows / Linux (Qt) front ends paint the
commands in a small window of their own that takes clicks without taking focus from Roblox (see Hud.region).

Commands (colours are (r, g, b, a) floats):
    ("rect", x, y, w, h, radius, fill, stroke, stroke_w)
    ("clip", x, y, w, h, radius)        ("unclip",)
    ("image", key, (u0, v0, u1, v1), m, alpha)   image key's pixels u0..u1 x v0..v1 drawn with the affine map
                                                 m = (a, b, c, d, tx, ty): screen = (a*u + c*v + tx, b*u + d*v + ty)
    ("line", pts, colour, width)        open polyline, round joins / caps (pts: (N, 2))
    ("poly", pts, fill, stroke, stroke_w)
    ("circle", cx, cy, r, fill, stroke, stroke_w)
    ("text", s, x, y, size, bold, colour, align)   y = top of the text; align "l" / "c" / "r" (x = left / centre / right)
"""
import math
import time

import numpy as np

from .directions import fmt_dist
from .minimap import SCALE as MAP_SCALE, X0, X1, Z0, Z1
from .world import DESTINATIONS, ENTRANCE, WAYPOINT

ZOOMS = (100.0, 200.0, 400.0, None)      # minimap width in studs; None = the whole maze, north up
CAR_AHEAD = 12.0                          # the car is this far ahead of the third-person camera

PANEL = (0.09, 0.10, 0.12, 0.82)
PANEL_EDGE = (1, 1, 1, 0.16)
WHITE = (1, 1, 1, 1)
DIM = (0.78, 0.82, 0.88, 1)
ROUTE = (0.10, 0.55, 1.00, 1.0)          # the AR arrows' blue
ROUTE_EDGE = (0.02, 0.18, 0.40, 0.9)
WAYPOINT_COL = (0.86, 0.30, 0.92, 1.0)
DEST_COL = (0.20, 0.80, 0.70, 1.0)
ENTRANCE_COL = (0.45, 0.85, 0.45, 1.0)
BUTTON = (0.16, 0.17, 0.20, 0.92)
WARN = (1.0, 0.45, 0.35, 1)


def _rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class MapView:
    """world (x, z) <-> screen, for a map drawn in rect (x, y, w, h)."""

    def __init__(self, rect, center_xz, px_per_stud, angle, anchor=(0.5, 0.5)):
        self.rect = rect
        x, y, w, h = rect
        self.c = np.asarray(center_xz, float)
        self.k = px_per_stud
        self.R = _rot(angle)                      # rotates map axes (x east, z south) into screen axes
        self.o = np.array([x + w * anchor[0], y + h * anchor[1]])

    def to_screen(self, xz):
        return (np.atleast_2d(xz) - self.c) @ self.R.T * self.k + self.o

    def to_world(self, pt):
        return (np.atleast_2d(pt) - self.o) / self.k @ self.R + self.c

    def image_matrix(self):
        """Affine map from base-map image pixels to the screen."""
        # world = (X0, Z0) + uv / MAP_SCALE ; screen = R (world - c) k + o
        A = self.R * (self.k / MAP_SCALE)
        t = self.o + self.R @ (np.array([X0, Z0]) - self.c) * self.k
        return (A[0, 0], A[1, 0], A[0, 1], A[1, 1], t[0], t[1])

    def visible_image_rect(self, pad=4):
        x, y, w, h = self.rect
        corners = self.to_world(np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]], float))
        uv = (corners - [X0, Z0]) * MAP_SCALE
        u0, v0 = np.floor(uv.min(0)) - pad
        u1, v1 = np.ceil(uv.max(0)) + pad
        W, H = (X1 - X0) * MAP_SCALE, (Z1 - Z0) * MAP_SCALE
        return (max(0.0, u0), max(0.0, v0), min(W, u1), min(H, v1))


def turn_icon(kind, cx, cy, s, col):
    """Commands for a sat-nav manoeuvre arrow centred at (cx, cy), about s px tall."""
    w = max(2.0, s * 0.13)
    out = []

    def arrow(pts):
        pts = np.asarray(pts, float) * s + [cx, cy]
        out.append(("line", pts[:-1] if len(pts) > 2 else pts, col, w))
        a, b = pts[-2], pts[-1]
        d = b - a
        d = d / max(np.linalg.norm(d), 1e-6)
        n = np.array([-d[1], d[0]])
        hs = s * 0.2
        tip = b + d * hs * 0.55
        out.append(("poly", np.array([tip, b - d * hs * 0.45 + n * hs, b - d * hs * 0.45 - n * hs]), col, None, 0))

    side = 1 if kind.endswith("right") else -1
    if kind == "straight":
        arrow([(0, 0.42), (0, -0.25), (0, -0.28)])
    elif kind in ("left", "right"):
        arrow([(-0.12 * side, 0.42), (-0.12 * side, -0.08), (0.18 * side, -0.08), (0.22 * side, -0.08)])
    elif kind.startswith("slight"):
        arrow([(-0.08 * side, 0.42), (-0.08 * side, 0.05), (0.16 * side, -0.22), (0.19 * side, -0.25)])
    elif kind.startswith("sharp"):
        arrow([(-0.1 * side, 0.42), (-0.1 * side, -0.22), (0.16 * side, 0.12), (0.18 * side, 0.15)])
    elif kind.startswith("uturn"):
        t = np.linspace(0, math.pi, 14)
        arc = [(-0.14 * side * math.cos(a), -0.1 - 0.14 * math.sin(a)) for a in t]
        arrow([(-0.14 * side, 0.42)] + arc + [(0.14 * side, 0.22), (0.14 * side, 0.25)])
    else:                                                       # arrive: a map pin
        out.append(("circle", cx, cy - s * 0.12, s * 0.22, col, None, 0))
        out.append(("poly", np.array([[cx - s * 0.19, cy - s * 0.02], [cx + s * 0.19, cy - s * 0.02], [cx, cy + s * 0.4]]),
                    col, None, 0))
        out.append(("circle", cx, cy - s * 0.12, s * 0.09, (0, 0, 0, 0.55), None, 0))
    return out


class Hud:
    def __init__(self, worker, settings):
        self.worker = worker
        self.settings = settings
        self.big_open = False
        self.flash = None            # (text, until)
        self.hover = None
        self._layout = {}

    # ------------------------------------------------------------------------------------------- layout
    def layout(self, W, H, st):
        s = self.settings
        k = min(1.5, max(0.8, W / 1280.0))
        M = 14 * k
        PW = min(300 * k, W * 0.32)
        L = {"k": k}
        have_map = self.worker.map_ready()
        if self.big_open and have_map:
            bw = min(W * 0.86, (H * 0.86 - 44 * k) * (X1 - X0) / (Z1 - Z0))
            bh = bw * (Z1 - Z0) / (X1 - X0)
            bx, by = (W - bw) / 2, (H - bh - 44 * k) / 2 + 44 * k
            L["big"] = (bx, by, bw, bh)
            L["big_bar"] = (bx, by - 44 * k, bw, 44 * k)
            L["big_close"] = (bx + bw - 22 * k, by - 22 * k, 14 * k)
            if WAYPOINT in self.worker.router_targets():
                L["big_clear"] = (bx + bw - 176 * k, by - 36 * k, 130 * k, 28 * k)
            L["region"] = (bx - 2, by - 44 * k - 2, bw + 4, bh + 44 * k + 4)
            return L
        y = H - M
        if s["show_minimap"] and have_map:
            MH = PW * 0.64
            L["map"] = (W - M - PW, y - MH, PW, MH)
            zx = W - M - 20 * k
            L["zoom_in"] = (zx, y - MH + 20 * k, 13 * k)
            L["zoom_out"] = (zx, y - MH + 50 * k, 13 * k)
            y -= MH + 8 * k
        man = st.get("maneuver") if st else None
        if s["show_directions"] and man is not None and st.get("showing") and not st.get("status"):
            GH = 62 * k
            L["gps"] = (W - M - PW, y - GH, PW, GH)
            y -= GH
        if y < H - M:
            L["region"] = (W - M - PW - 2, y - 2, PW + 4, H - M - y + 4)
        return L

    def region(self, W, H, st):
        """The clickable window's rect (overlay coordinates), or None when nothing is shown."""
        self._layout = self.layout(W, H, st)
        return self._layout.get("region")

    # ------------------------------------------------------------------------------------------- pose
    def car_pose(self, st):
        """(x, z, yaw) of the car for the maps, or None."""
        p = self.worker.display_pose()
        if p is None and st and st.get("pose") is not None and st.get("inside", 0) >= 0.5:
            cam = st["pose"][1]
            yaw = self.worker.tracker_yaw()
            if yaw is not None:
                p = {"x": cam[0], "z": cam[2], "yaw": yaw}
        if p is None:
            return None
        f = np.array([-math.sin(p["yaw"]), -math.cos(p["yaw"])])
        return p["x"] + f[0] * CAR_AHEAD, p["z"] + f[1] * CAR_AHEAD, p["yaw"]

    # ------------------------------------------------------------------------------------------- drawing
    def build(self, W, H, st):
        L = self._layout = self.layout(W, H, st)
        cmds = []
        car = self.car_pose(st)
        if "big" in L:
            self._big_map(cmds, L, st, car)
        else:
            if "gps" in L:
                self._gps(cmds, L, st)
            if "map" in L:
                self._minimap(cmds, L, st, car)
        if self.flash and time.time() < self.flash[1]:
            r = L.get("big") or L.get("map")
            if r:
                k = L["k"]
                x, y, w, h = r
                cmds.append(("rect", x + w / 2 - 110 * k, y + h - 40 * k, 220 * k, 28 * k, 8 * k, (0.25, 0.05, 0.05, 0.9),
                             None, 0))
                cmds.append(("text", self.flash[0], x + w / 2, y + h - 35 * k, 13 * k, True, WHITE, "c"))
        return cmds

    def _gps(self, cmds, L, st):
        k = L["k"]
        x, y, w, h = L["gps"]
        man = st["maneuver"]
        cmds.append(("rect", x, y, w, h, 12 * k, PANEL, PANEL_EDGE, 1))
        box = h
        cmds.append(("rect", x + w - box, y, box, h, 12 * k, ROUTE, None, 0))
        cmds.append(("rect", x + w - box, y, 14 * k, h, 0, ROUTE, None, 0))        # square off the left edge
        cmds += turn_icon(man["kind"], x + w - box / 2, y + h / 2, h * 0.78, (1, 1, 1, 1))
        cmds.append(("text", man["text"], x + 16 * k, y + 9 * k, 19 * k, True, WHITE, "l"))
        cmds.append(("text", fmt_dist(man["dist"]), x + 16 * k, y + 35 * k, 15 * k, False, DIM, "l"))

    def _route_and_markers(self, cmds, view, st, car, k, heading_up, clamp):
        route = st.get("route_full") if st else None
        if route is not None and len(route) > 1:
            pts = view.to_screen(np.asarray(route)[:, [0, 2]])
            cmds.append(("line", pts, ROUTE_EDGE, 7 * k))
            cmds.append(("line", pts, ROUTE, 4.5 * k))
        x, y, w, h = view.rect

        def place(xz):
            p = view.to_screen(xz)[0]
            if not clamp:
                return p, True
            m = 10 * k
            q = np.array([min(max(p[0], x + m), x + w - m), min(max(p[1], y + m), y + h - m)])
            return q, bool(np.allclose(p, q))

        p, _ = place(np.array(ENTRANCE)[[0, 2]])
        cmds.append(("circle", p[0], p[1], 4 * k, ENTRANCE_COL, (0, 0, 0, 0.6), 1))
        dest = st.get("dest") if st else self.worker.dest
        for key, d in DESTINATIONS.items():
            if key == "entrance":
                continue
            wp = key == WAYPOINT
            p, inside = place(np.array(d["pos"])[[0, 2]])
            if not inside and key != dest:
                continue                                   # off this map: only the destination sticks to the edge
            r = (7 if (key == dest) else 5) * k
            col = WAYPOINT_COL if wp else DEST_COL
            if key != dest:
                col = (col[0], col[1], col[2], 0.75)
            cmds.append(("circle", p[0], p[1], r, col, (1, 1, 1, 0.9), 1.5 * k))
            if wp:
                cmds.append(("circle", p[0], p[1], r * 0.35, WHITE, None, 0))
        if car is not None:
            cx, cz, yaw = car
            p = view.to_screen(np.array([cx, cz]))[0]
            cmds.append(("circle", p[0], p[1], 10 * k, (0.08, 0.09, 0.11, 0.95), (1, 1, 1, 0.9), 1.5 * k))
            # arrow pointing along the car's heading, in screen space
            f = np.array([-math.sin(yaw), -math.cos(yaw)]) @ view.R.T
            f = f / max(np.linalg.norm(f), 1e-6)
            n = np.array([-f[1], f[0]])
            s = 6.5 * k
            tri = np.array([p + f * s, p - f * s * 0.7 + n * s * 0.75, p - f * s * 0.35, p - f * s * 0.7 - n * s * 0.75])
            cmds.append(("poly", tri, WHITE, None, 0))

    def _minimap(self, cmds, L, st, car):
        k = L["k"]
        x, y, w, h = r = L["map"]
        zoom = ZOOMS[max(0, min(len(ZOOMS) - 1, self.settings["map_zoom"]))]
        cmds.append(("rect", x, y, w, h, 14 * k, PANEL, None, 0))
        cmds.append(("clip", x, y, w, h, 14 * k))
        if zoom is None or car is None:
            # whole maze, north up
            kpx = min(w / (X1 - X0), h / (Z1 - Z0)) * 0.98
            view = MapView(r, ((X0 + X1) / 2, (Z0 + Z1) / 2), kpx, 0.0)
            heading_up = False
        else:
            cx, cz, yaw = car
            # rotate so the car's heading points up the screen: map forward f -> (0, -1)
            f = np.array([-math.sin(yaw), -math.cos(yaw)])
            ang = math.atan2(-1, 0) - math.atan2(f[1], f[0])
            view = MapView(r, (cx, cz), w / zoom, ang, anchor=(0.5, 0.68))
            heading_up = True
        cmds.append(("image", "map", view.visible_image_rect(), view.image_matrix(), 1.0))
        self._route_and_markers(cmds, view, st, car, k, heading_up, clamp=True)
        cmds.append(("unclip",))
        cmds.append(("rect", x, y, w, h, 14 * k, None, PANEL_EDGE, 1))
        # north marker on the edge
        if heading_up:
            c = np.array([x + w / 2, y + h / 2])
            nd = np.array([0.0, -1.0]) @ view.R.T
            t = min((w / 2 - 12 * k) / max(abs(nd[0]), 1e-6), (h / 2 - 12 * k) / max(abs(nd[1]), 1e-6))
            q = c + nd * t
            cmds.append(("circle", q[0], q[1], 9 * k, (0.08, 0.09, 0.11, 0.95), (1, 1, 1, 0.8), 1))
            cmds.append(("text", "N", q[0], q[1] - 7 * k, 11 * k, True, WHITE, "c"))
        # remaining distance, top left
        rem = st.get("remaining") if st else None
        if rem is not None and st.get("showing"):
            cmds.append(("rect", x + 8 * k, y + 8 * k, 92 * k, 22 * k, 7 * k, (0, 0, 0, 0.45), None, 0))
            cmds.append(("text", fmt_dist(rem), x + 54 * k, y + 11 * k, 12 * k, True, WHITE, "c"))
        # zoom buttons
        for key, label in (("zoom_in", "+"), ("zoom_out", "–")):
            bx, by, br = L[key]
            enabled = (self.settings["map_zoom"] > 0) if key == "zoom_in" else (self.settings["map_zoom"] < len(ZOOMS) - 1)
            cmds.append(("circle", bx, by, br, BUTTON, (1, 1, 1, 0.35 if enabled else 0.12), 1))
            cmds.append(("text", label, bx, by - 10 * k, 17 * k, True, WHITE if enabled else (1, 1, 1, 0.35), "c"))

    def _big_map(self, cmds, L, st, car):
        k = L["k"]
        x, y, w, h = L["big"]
        bx, by, bw, bh = L["big_bar"]
        cmds.append(("rect", bx - 2, by - 2, bw + 4, bh + h + 4, 14 * k, (0.06, 0.07, 0.08, 0.94), PANEL_EDGE, 1))
        cmds.append(("text", "Map", bx + 16 * k, by + 11 * k, 17 * k, True, WHITE, "l"))
        cmds.append(("text", "Click a spot to set a waypoint, or a dot to pick a destination", bx + 64 * k, by + 14 * k,
                     12 * k, False, DIM, "l"))
        if "big_clear" in L:
            cx, cy, cw, ch = L["big_clear"]
            cmds.append(("rect", cx, cy, cw, ch, 8 * k, BUTTON, (1, 1, 1, 0.3), 1))
            cmds.append(("text", "Clear waypoint", cx + cw / 2, cy + 6 * k, 12 * k, True, WHITE, "c"))
        qx, qy, qr = L["big_close"]
        cmds.append(("circle", qx, qy, qr, BUTTON, (1, 1, 1, 0.3), 1))
        d = qr * 0.4
        cmds.append(("line", np.array([[qx - d, qy - d], [qx + d, qy + d]]), WHITE, 2 * k))
        cmds.append(("line", np.array([[qx - d, qy + d], [qx + d, qy - d]]), WHITE, 2 * k))
        view = self._big_view(L)
        cmds.append(("clip", x, y, w, h, 10 * k))
        cmds.append(("image", "map", view.visible_image_rect(), view.image_matrix(), 1.0))
        self._route_and_markers(cmds, view, st, car, k * 1.1, False, clamp=False)
        # destination labels
        for key, dd in DESTINATIONS.items():
            p = view.to_screen(np.array(dd["pos"])[[0, 2]])[0]
            cmds.append(("text", dd["label"], p[0], p[1] + 10 * k, 12 * k, True, WHITE, "c"))
        cmds.append(("unclip",))

    def _big_view(self, L):
        r = L["big"]
        return MapView(r, ((X0 + X1) / 2, (Z0 + Z1) / 2), r[2] / (X1 - X0), 0.0)

    # ------------------------------------------------------------------------------------------- clicks
    def click(self, px, py):
        """A click at overlay point (px, py). Returns True if the HUD used it."""
        L = self._layout
        if not L:
            return False
        if "big" in L:
            qx, qy, qr = L["big_close"]
            if math.hypot(px - qx, py - qy) <= qr + 4:
                self.big_open = False
                return True
            if "big_clear" in L and _in(L["big_clear"], px, py):
                self.worker.clear_waypoint()
                return True
            if _in(L["big"], px, py):
                view = self._big_view(L)
                for key, dd in DESTINATIONS.items():
                    p = view.to_screen(np.array(dd["pos"])[[0, 2]])[0]
                    if math.hypot(px - p[0], py - p[1]) <= 12 * L["k"]:
                        self.worker.set_dest(key)
                        return True
                wx, wz = view.to_world(np.array([px, py], float))[0]
                if not self.worker.set_waypoint(wx, wz, radius=max(3.0, 4.0 / view.k)):
                    self.flash = ("Can't drive there", time.time() + 1.5)
                return True
            return _in(L.get("region", (0, 0, 0, 0)), px, py)
        for key in ("zoom_in", "zoom_out"):
            if key in L:
                bx, by, br = L[key]
                if math.hypot(px - bx, py - by) <= br + 4:
                    z = self.settings["map_zoom"] + (-1 if key == "zoom_in" else 1)
                    self.settings["map_zoom"] = max(0, min(len(ZOOMS) - 1, z))
                    return True
        if "map" in L and _in(L["map"], px, py):
            self.big_open = True
            return True
        if "gps" in L and _in(L["gps"], px, py):
            self.big_open = True
            return True
        return False


def _in(r, px, py):
    x, y, w, h = r
    return x <= px <= x + w and y <= py <= y + h
