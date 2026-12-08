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
from . import minimap, worldmap
from .world import DESTINATIONS, ENTRANCE, WAYPOINT

CORNERS = ("br", "bl", "tr", "tl")
OPACITIES = ((1.0, "Solid"), (0.75, "75%"), (0.55, "55%"), (0.35, "35%"))
ZOOMS = (100.0, 200.0, 400.0, None)      # minimap width in studs; None = the whole maze, north up

PANEL = (0.09, 0.10, 0.12, 0.82)
PANEL_EDGE = (1, 1, 1, 0.16)
MAP_BG = {"world": (0.02, 0.57, 0.67, 1.0)}      # the wiki map's sea
LABEL_CATS = ("Maze", "Shops", "Regions")        # destinations named on the big map at any zoom
# the rest are named once zoomed in this far (zoom 1 = the whole map)
LABEL_ZOOM = {"Caves": 2.0, "Landforms": 2.0, "Structures": 2.0, "Oddities": 3.5, "People": 3.5}
BIG_ZOOM_MAX = {"world": 16.0, "map": 6.0}
MAZE_OUTLINE = (1.0, 0.85, 0.35, 0.95)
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


class MapFrame:
    """A map picture: image key (worker.images) and the world area it covers; pixel (u, v) shows world point
    (x0 + u / scale, z0 + v / scale)."""

    def __init__(self, key, mod):
        self.key = key
        self.x0, self.x1, self.z0, self.z1, self.scale = mod.X0, mod.X1, mod.Z0, mod.Z1, mod.SCALE
        self.center = ((self.x0 + self.x1) / 2, (self.z0 + self.z1) / 2)
        self.w, self.h = self.x1 - self.x0, self.z1 - self.z0


MAZE = MapFrame("map", minimap)          # inside the cave
WORLD = MapFrame("world", worldmap)      # the rest of Lumberland (the wiki's map)


class MapView:
    """world (x, z) <-> screen, for a map drawn in rect (x, y, w, h)."""

    def __init__(self, rect, center_xz, px_per_stud, angle, anchor=(0.5, 0.5), frame=MAZE):
        self.frame = frame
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
        # world = (x0, z0) + uv / scale ; screen = R (world - c) k + o
        f = self.frame
        A = self.R * (self.k / f.scale)
        t = self.o + self.R @ (np.array([f.x0, f.z0]) - self.c) * self.k
        return (A[0, 0], A[1, 0], A[0, 1], A[1, 1], t[0], t[1])

    def visible_image_rect(self, pad=4):
        x, y, w, h = self.rect
        corners = self.to_world(np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]], float))
        f = self.frame
        uv = (corners - [f.x0, f.z0]) * f.scale
        u0, v0 = np.floor(uv.min(0)) - pad
        u1, v1 = np.ceil(uv.max(0)) + pad
        W, H = f.w * f.scale, f.h * f.scale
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
    elif kind == "ferry":                                       # a boat
        hull = np.array([[-0.36, 0.05], [0.36, 0.05], [0.24, 0.26], [-0.24, 0.26]]) * s + [cx, cy]
        out.append(("poly", hull, col, None, 0))
        out.append(("poly", np.array([[-0.16, -0.02], [0.16, -0.02], [0.16, -0.24], [-0.16, -0.24]]) * s + [cx, cy],
                    col, None, 0))
        out.append(("line", np.array([[-0.4, 0.36], [-0.2, 0.32], [0.0, 0.36], [0.2, 0.32], [0.4, 0.36]]) * s + [cx, cy],
                    col, w * 0.7))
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
        self._big_open = False
        self.big_frame = None        # the big map's picture (MAZE / WORLD), chosen when it opens
        self.big_zoom = 1.0          # 1 = the whole picture fits
        self.big_center = None       # world (x, z) at the middle of the big map
        self._press = None           # (x, y, centre at press, dragging)
        self.flash = None            # (text, until)
        self.hover = None
        self._layout = {}

    # ------------------------------------------------------------------------------------------- big map state
    @property
    def big_open(self):
        return self._big_open

    @big_open.setter
    def big_open(self, on):
        if on and not self._big_open:
            self.show_big(self.frame())
        self._big_open = bool(on)

    def show_big(self, fr):
        """Show the big map on picture fr (MAZE / WORLD), whole picture in view."""
        self.big_frame = fr
        self.big_zoom = 1.0
        self.big_center = np.array(fr.center, float)

    def _big_fr(self):
        fr = self.big_frame or self.frame()
        if fr is WORLD and WORLD.key not in self.worker.images:
            fr = MAZE
        return fr

    def _clamp_big(self, _fit=None):
        """Keep the picture filling the view: zoom >= 1, centre no further out than the picture's edge allows."""
        fr = self._big_fr()
        self.big_zoom = float(min(BIG_ZOOM_MAX.get(fr.key, 8.0), max(1.0, self.big_zoom)))
        half = fr.w / 2 / self.big_zoom
        half_z = fr.h / 2 / self.big_zoom
        c = np.array(self.big_center if self.big_center is not None else fr.center, float)
        c[0] = min(max(c[0], fr.x0 + half), fr.x1 - half)
        c[1] = min(max(c[1], fr.z0 + half_z), fr.z1 - half_z)
        self.big_center = c

    # ------------------------------------------------------------------------------------------- layout
    def layout(self, W, H, st):
        s = self.settings
        k = min(1.5, max(0.8, W / 1280.0))
        M = 14 * k
        PW = min(300 * k, W * 0.32)
        L = {"k": k}
        have_map = self.worker.map_ready()
        if self.big_open and have_map:
            fr = self._big_fr()
            bw = min(W * 0.86, (H * 0.86 - 44 * k) * fr.w / fr.h)
            bh = bw * fr.h / fr.w
            bx, by = (W - bw) / 2, (H - bh - 44 * k) / 2 + 44 * k
            L["big"] = (bx, by, bw, bh)
            L["big_bar"] = (bx, by - 44 * k, bw, 44 * k)
            L["big_close"] = (bx + bw - 22 * k, by - 22 * k, 14 * k)
            L["big_zin"] = (bx + bw - 24 * k, by + 26 * k, 15 * k)
            L["big_zout"] = (bx + bw - 24 * k, by + 62 * k, 15 * k)
            right = bx + bw - 46 * k
            if WAYPOINT in self.worker.router_targets():
                L["big_clear"] = (right - 130 * k, by - 36 * k, 130 * k, 28 * k)
                right -= 140 * k
            if fr is MAZE and WORLD.key in self.worker.images:
                L["big_world"] = (right - 120 * k, by - 36 * k, 120 * k, 28 * k)
            L["region"] = (bx - 2, by - 44 * k - 2, bw + 4, bh + 44 * k + 4)
            return L
        corner = s["hud_corner"] if s["hud_corner"] in CORNERS else "tr"
        top, left = corner[0] == "t", corner[1] == "l"
        px = M if left else W - M - PW
        # top corners: clear of Roblox's top bar (and, on the right, the start of the player list)
        y0 = max(M, H * (0.075 if left else 0.09)) if top else H - M
        y = y0
        items = []
        if s["show_minimap"] and have_map:
            items.append(("map", PW * 0.64))
        man = st.get("maneuver") if st else None
        if s["show_directions"] and man is not None and st.get("showing") and not st.get("status"):
            items.append(("gps", 62 * k))
        # the directions box sits on the screen side of the map: above it in the bottom corners, below in the top
        for key, hh in items:
            if top:
                L[key] = (px, y, PW, hh)
                y += hh + 8 * k
            else:
                L[key] = (px, y - hh, PW, hh)
                y -= hh + 8 * k
        if "map" in L:
            mx, my, mw, mh = L["map"]
            zx = mx + mw - 20 * k
            L["zoom_in"] = (zx, my + 20 * k, 13 * k)
            L["zoom_out"] = (zx, my + 50 * k, 13 * k)
        if items:
            ya, yb = (y0, y - 8 * k) if top else (y + 8 * k, y0)
            L["region"] = (px - 2, ya - 2, PW + 4, yb - ya + 4)
        return L

    def region(self, W, H, st):
        """The clickable window's rect (overlay coordinates), or None when nothing is shown."""
        self._layout = self.layout(W, H, st)
        return self._layout.get("region")

    def _opacity(self):
        try:
            return max(0.15, min(1.0, float(self.settings["hud_opacity"])))
        except (KeyError, TypeError, ValueError):
            return 0.55

    def _fill(self, col, extra=0.0):
        """A background colour at the user's HUD opacity (text and the route stay solid)."""
        return (col[0], col[1], col[2], min(1.0, self._opacity() + extra))

    # ------------------------------------------------------------------------------------------- pose
    def frame(self):
        """The maze map inside the cave, the whole-Lumberland map everywhere else (or the maze map if the other
        picture isn't loaded)."""
        if WORLD.key not in self.worker.images:
            return MAZE
        return MAZE if self.worker.in_maze() else WORLD

    def car_pose(self, st):
        """(x, z, yaw) of the car for the maps, or None."""
        return self.worker.car_pose()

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
        cmds.append(("rect", x, y, w, h, 12 * k, self._fill(PANEL), PANEL_EDGE, 1))
        box = h
        cmds.append(("rect", x + w - box, y, box, h, 12 * k, ROUTE, None, 0))
        cmds.append(("rect", x + w - box, y, 14 * k, h, 0, ROUTE, None, 0))        # square off the left edge
        cmds += turn_icon(man["kind"], x + w - box / 2, y + h / 2, h * 0.78, (1, 1, 1, 1))
        cmds.append(("text", man["text"], x + 16 * k, y + 9 * k, 19 * k, True, WHITE, "l"))
        cmds.append(("text", fmt_dist(man["dist"]), x + 16 * k, y + 35 * k, 15 * k, False, DIM, "l"))

    def _route_and_markers(self, cmds, view, st, car, k, heading_up, clamp, all_places=True):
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
            maze_place = d.get("cat", "Maze") == "Maze"
            if key != dest and not wp:
                if not all_places and not maze_place:
                    continue                               # the minimap: just where you're going (and the maze's)
                if maze_place != (view.frame is MAZE):
                    continue                               # each map shows its own places
            p, inside = place(np.array(d["pos"])[[0, 2]])
            if not inside and key != dest:
                continue                                   # off this map: only the destination sticks to the edge
            r = (7 if (key == dest) else 5 if d.get("cat", "Maze") in LABEL_CATS else 3.5) * k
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
        cmds.append(("rect", x, y, w, h, 14 * k, self._fill(PANEL), None, 0))
        cmds.append(("clip", x, y, w, h, 14 * k))
        if zoom is None or car is None:
            # the whole map, north up
            fr = self.frame()
            kpx = min(w / fr.w, h / fr.h) * 0.98
            view = MapView(r, fr.center, kpx, 0.0, frame=fr)
            heading_up = False
        else:
            cx, cz, yaw = car
            # rotate so the car's heading points up the screen: map forward f -> (0, -1)
            f = np.array([-math.sin(yaw), -math.cos(yaw)])
            ang = math.atan2(-1, 0) - math.atan2(f[1], f[0])
            view = MapView(r, (cx, cz), w / zoom, ang, anchor=(0.5, 0.68), frame=self.frame())
            heading_up = True
        if view.frame.key in MAP_BG:                    # the sea goes on past the picture's edge
            cmds.append(("rect", x, y, w, h, 14 * k, self._fill(MAP_BG[view.frame.key]), None, 0))
        cmds.append(("image", view.frame.key, view.visible_image_rect(), view.image_matrix(),
                     min(1.0, self._opacity() + 0.25)))
        self._route_and_markers(cmds, view, st, car, k, heading_up, clamp=True, all_places=False)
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
            cmds.append(("circle", bx, by, br, self._fill(BUTTON, 0.15), (1, 1, 1, 0.35 if enabled else 0.12), 1))
            cmds.append(("text", label, bx, by - 10 * k, 17 * k, True, WHITE if enabled else (1, 1, 1, 0.35), "c"))

    def _big_map(self, cmds, L, st, car):
        k = L["k"]
        x, y, w, h = L["big"]
        bx, by, bw, bh = L["big_bar"]
        view = self._big_view(L)
        cmds.append(("rect", bx - 2, by - 2, bw + 4, bh + h + 4, 14 * k, (0.06, 0.07, 0.08, 0.94), PANEL_EDGE, 1))
        title = "Maze" if view.frame is MAZE else "Lumberland"
        cmds.append(("text", title, bx + 16 * k, by + 11 * k, 17 * k, True, WHITE, "l"))
        hx = bx + (70 if view.frame is MAZE else 116) * k
        room = min([L[key][0] for key in ("big_clear", "big_world") if key in L] + [L["big_close"][0] - 20 * k]) - hx
        for hint in ("Scroll to zoom, drag to move. Click a spot for a waypoint, or a dot for a destination"
                     + ("; the maze to open it" if view.frame is WORLD else ""),
                     "Scroll: zoom \u00B7 drag: move \u00B7 click: waypoint / destination"
                     + (" / maze" if view.frame is WORLD else ""),
                     "Scroll to zoom, drag to move"):
            if len(hint) * 11 * k * 0.5 <= room:
                cmds.append(("text", hint, hx, by + 15 * k, 11 * k, False, DIM, "l"))
                break
        for key, label in (("big_clear", "Clear waypoint"), ("big_world", "\u25C2 Lumberland")):
            if key in L:
                cx, cy, cw, ch = L[key]
                cmds.append(("rect", cx, cy, cw, ch, 8 * k, BUTTON, (1, 1, 1, 0.3), 1))
                cmds.append(("text", label, cx + cw / 2, cy + 6 * k, 12 * k, True, WHITE, "c"))
        qx, qy, qr = L["big_close"]
        cmds.append(("circle", qx, qy, qr, BUTTON, (1, 1, 1, 0.3), 1))
        d = qr * 0.4
        cmds.append(("line", np.array([[qx - d, qy - d], [qx + d, qy + d]]), WHITE, 2 * k))
        cmds.append(("line", np.array([[qx - d, qy + d], [qx + d, qy - d]]), WHITE, 2 * k))
        cmds.append(("clip", x, y, w, h, 10 * k))
        if view.frame.key in MAP_BG:
            cmds.append(("rect", x, y, w, h, 10 * k, MAP_BG[view.frame.key], None, 0))
        cmds.append(("image", view.frame.key, view.visible_image_rect(), view.image_matrix(), 1.0))
        if view.frame is WORLD:                         # the maze: click it to open its own map
            r = self._maze_rect(view)
            cmds.append(("rect", r[0], r[1], r[2], r[3], 6 * k, (1.0, 0.85, 0.35, 0.10), MAZE_OUTLINE, 2 * k))
            cmds.append(("text", "Maze \u25B8", r[0] + r[2] / 2 + 1, r[1] - 17 * k, 12 * k, True, (0, 0, 0, 0.7), "c"))
            cmds.append(("text", "Maze \u25B8", r[0] + r[2] / 2, r[1] - 18 * k, 12 * k, True, MAZE_OUTLINE, "c"))
        self._route_and_markers(cmds, view, st, car, k * 1.1, False, clamp=False)
        self._labels(cmds, view, st, k)
        cmds.append(("unclip",))
        for key, label in (("big_zin", "+"), ("big_zout", "\u2212")):
            zx, zy, zr = L[key]
            on = self.big_zoom < BIG_ZOOM_MAX.get(view.frame.key, 8.0) if key == "big_zin" else self.big_zoom > 1.0
            cmds.append(("circle", zx, zy, zr, BUTTON, (1, 1, 1, 0.35 if on else 0.12), 1))
            cmds.append(("text", label, zx, zy - 11 * k, 19 * k, True, WHITE if on else (1, 1, 1, 0.35), "c"))

    def _labels(self, cmds, view, st, k):
        """Place names: the main ones always, the smaller ones as you zoom in; none on top of another."""
        dest = st.get("dest") if st else self.worker.dest
        x, y, w, h = view.rect
        size = 12 * k
        cand = []
        for key, dd in DESTINATIONS.items():
            if key == WAYPOINT:
                continue
            cat = dd.get("cat", "Maze")
            if (cat == "Maze") != (view.frame is MAZE) and key != dest:
                continue                                 # maze places on the maze map, the rest on Lumberland
            need = 1.0 if cat in LABEL_CATS else LABEL_ZOOM.get(cat, 3.5)
            if key != dest and self.big_zoom < need:
                continue
            p = view.to_screen(np.array(dd["pos"])[[0, 2]])[0]
            if not (x - 40 <= p[0] <= x + w + 40 and y - 20 <= p[1] <= y + h + 20):
                continue
            pri = 0 if key == dest else 1 if cat in LABEL_CATS else 2 if need <= 2.0 else 3
            cand.append((pri, dd["label"], p))
        boxes = []
        for pri, label, p in sorted(cand, key=lambda c: c[0]):
            tw = len(label) * size * 0.56 + 6
            b = (p[0] - tw / 2, p[1] + 9 * k, tw, size + 4)
            if pri > 0 and any(_overlap(b, o) for o in boxes):
                continue
            boxes.append(b)
            sz = size if pri <= 1 else size * 0.9
            col = WHITE if pri <= 1 else (0.93, 0.95, 1.0, 1)
            cmds.append(("text", label, p[0] + 1, p[1] + 11 * k, sz, pri <= 1, (0, 0, 0, 0.75), "c"))
            cmds.append(("text", label, p[0], p[1] + 10 * k, sz, pri <= 1, col, "c"))

    def _maze_rect(self, view):
        """Screen rect of the maze's area on the Lumberland map."""
        a = view.to_screen(np.array([[MAZE.x0, MAZE.z0], [MAZE.x1, MAZE.z1]], float))
        x0, y0 = a.min(0)
        x1, y1 = a.max(0)
        return (x0, y0, x1 - x0, y1 - y0)

    def _big_view(self, L):
        r = L["big"]
        fr = self._big_fr()
        fit = r[2] / fr.w
        self._clamp_big(fit)
        return MapView(r, self.big_center, fit * self.big_zoom, 0.0, frame=fr)

    def zoom_big(self, px, py, factor):
        """Zoom the big map by factor, keeping the world point under (px, py) where it is."""
        L = self._layout
        if "big" not in L:
            return False
        view = self._big_view(L)
        if not _in(L["big"], px, py):
            px, py = L["big"][0] + L["big"][2] / 2, L["big"][1] + L["big"][3] / 2
        wpt = view.to_world(np.array([px, py], float))[0]
        self.big_zoom *= factor
        fit = L["big"][2] / view.frame.w
        self._clamp_big(fit)
        k = fit * self.big_zoom
        self.big_center = wpt - (np.array([px, py]) - view.o) / k
        self._clamp_big(fit)
        return True

    def scroll(self, px, py, steps):
        """Mouse wheel / trackpad over the HUD: steps > 0 zooms in (one wheel notch = 1)."""
        if "big" not in self._layout:
            return False
        return self.zoom_big(px, py, 1.25 ** max(-4.0, min(4.0, steps)))

    def press(self, px, py):
        """Mouse down: on the big map it may become a drag (pan); otherwise it's a click."""
        L = self._layout
        if "big" in L and _in(L["big"], px, py) and not self._on_big_button(px, py):
            self._press = (px, py, np.array(self.big_center, float), False)
            return True
        self._press = None
        return self.click(px, py)

    def drag(self, px, py):
        pr = self._press
        if pr is None or "big" not in self._layout:
            return False
        x0, y0, c0, dragging = pr
        if not dragging and math.hypot(px - x0, py - y0) < 5:
            return True
        view = self._big_view(self._layout)
        self.big_center = c0 - np.array([px - x0, py - y0]) / view.k
        self._clamp_big(None)
        self._press = (x0, y0, c0, True)
        return True

    def release(self, px, py):
        pr, self._press = self._press, None
        if pr is None:
            return False
        if not pr[3]:
            return self.click(pr[0], pr[1])          # didn't move: a click where it was pressed
        return True

    def _on_big_button(self, px, py):
        L = self._layout
        for key in ("big_zin", "big_zout"):
            zx, zy, zr = L[key]
            if math.hypot(px - zx, py - zy) <= zr + 4:
                return True
        return False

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
            if "big_world" in L and _in(L["big_world"], px, py):
                self.show_big(WORLD)
                return True
            for key, f in (("big_zin", 1.6), ("big_zout", 1 / 1.6)):
                zx, zy, zr = L[key]
                if math.hypot(px - zx, py - zy) <= zr + 4:
                    self.zoom_big(-1, -1, f)               # the buttons zoom about the middle
                    return True
            if _in(L["big"], px, py):
                view = self._big_view(L)
                for key, dd in DESTINATIONS.items():
                    if (dd.get("cat", "Maze") == "Maze") != (view.frame is MAZE) and key != WAYPOINT:
                        continue
                    p = view.to_screen(np.array(dd["pos"])[[0, 2]])[0]
                    if math.hypot(px - p[0], py - p[1]) <= 12 * L["k"]:
                        self.worker.set_dest(key)
                        return True
                if view.frame is WORLD and _in(self._maze_rect(view), px, py):
                    self.show_big(MAZE)
                    return True
                wx, wz = view.to_world(np.array([px, py], float))[0]
                if not self.worker.set_waypoint(wx, wz, radius=max(3.0, 4.0 / view.k), maze=view.frame is MAZE):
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


def _overlap(a, b):
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def _in(r, px, py):
    x, y, w, h = r
    return x <= px <= x + w and y <= py <= y + h
