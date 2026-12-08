"""All of Lumberland seen from above, outside the maze.

The HUD's picture is the Lumber Tycoon 2 wiki's top-down map (data/worldmap.jpg, lined up with world coordinates by
tools/georef_wikimap.py). The ground grid (heights, water) for road routing comes from the exported parts
(data/world_parts.json, tools/build_world.py); build() draws those parts too, only to line the wiki map up.
"""
import json
import math

import numpy as np

from .paths import RES

X0, X1, Z0, Z1 = -2300.0, 6000.0, -3800.0, 3650.0     # area covered: x east, z south (studs)
SCALE = 0.4                                            # image pixels per stud

WATER = (190, 120, 40)          # BGR
ROAD = (150, 150, 146)


def _footprint(p):
    """Corners (x, z) of a part's box seen from above, and its top height."""
    c = p["cf"]
    pos = np.array(c[:3])
    R = np.array(c[3:]).reshape(3, 3)
    h = np.array(p["s"]) / 2
    sx = np.array([-1, 1])
    corners = np.array([[a, b, d] for a in sx for b in sx for d in sx], float) * h
    w = corners @ R.T + pos
    return w[:, [0, 2]], float(w[:, 1].max()), float(w[:, 1].min())


def load_parts(path=None):
    return json.load(open(path or RES / "data" / "world_parts.json"))


def is_water(p):
    return p["m"] == "Water" or p["top"] == "Water" or p["path"].endswith(".Water")


def is_road(p):
    return p["path"].rsplit(".", 1)[-1] == "Road"


def build(parts=None, scale=SCALE):
    """BGRA uint8: pixel (u, v) shows world point (X0 + u / scale, Z0 + v / scale)."""
    import cv2
    parts = parts if parts is not None else load_parts()
    W, H = int((X1 - X0) * scale), int((Z1 - Z0) * scale)
    img = np.zeros((H, W, 4), np.uint8)
    img[..., :3] = WATER                         # sea
    img[..., 3] = 255
    items = []
    for p in parts:
        if p.get("t", 0) > 0.85 and not is_water(p):
            continue
        if p["path"].rsplit(".", 1)[-1] in ("PosIndicator", "LineSegment"):
            continue                              # the ferry's route markers
        if min(p["s"][0], p["s"][2]) < 0.6 and max(p["s"]) < 6:
            continue                              # small trim: noise at this scale
        xz, top, bot = _footprint(p)
        if bot < -60 and not is_water(p):
            continue                              # underground (the maze cave, tunnels): not on this map
        items.append((top, p, xz))
    items.sort(key=lambda t: (not is_water(t[1]), t[0]))        # water first, then low to high
    for top, p, xz in items:
        uv = np.round((xz - [X0, Z0]) * scale * 16).astype(np.int32)       # 4 fractional bits
        hull = cv2.convexHull(uv)
        if is_water(p):
            col = WATER
        elif is_road(p):
            col = ROAD
        else:
            r, g, b = p["col"]
            col = (b * 255, g * 255, r * 255)
            k = 0.78 + 0.22 * min(max((top + 20) / 300.0, 0.0), 1.0)      # higher = lighter
            col = tuple(min(255, int(c * k)) for c in col)
        cv2.fillConvexPoly(img, hull, (*col, 255), lineType=cv2.LINE_AA, shift=4)
        if not is_water(p) and (xz.max(0) - xz.min(0)).min() * scale > 3:
            dark = tuple(int(c * 0.6) for c in col)
            cv2.polylines(img, [hull], True, (*dark, 255), 1, lineType=cv2.LINE_AA, shift=4)
    return img


def image_bytes():
    """JPEG bytes of the HUD's world map: pixel (u, v) shows world point (X0 + u / SCALE, Z0 + v / SCALE)."""
    return (RES / "data" / "worldmap.jpg").read_bytes()


# ------------------------------------------------------------------------------------------------ ground heights
GSCALE = 0.25          # ground grid cells per stud (4-stud cells)
NO_GROUND = -32768


def build_ground(parts=None):
    """Top surface height (int16 studs, NO_GROUND where there's none) and water mask on a 4-stud grid. Made with
    OpenCV at build time (tools/build_world.py), loaded by Ground at run time."""
    import cv2
    parts = parts if parts is not None else load_parts()
    W, H = int((X1 - X0) * GSCALE), int((Z1 - Z0) * GSCALE)
    top = np.full((H, W), -1e9, np.float32)
    wat = np.full((H, W), -1e9, np.float32)
    for p in parts:
        if p.get("t", 0) > 0.85 and not is_water(p):
            continue
        if not p.get("cc", True) and not is_water(p):
            continue
        if p["path"].rsplit(".", 1)[-1] in ("PosIndicator", "LineSegment"):
            continue
        xz, ytop, bot = _footprint(p)
        if bot < -60 and not is_water(p):
            continue
        uv = np.round((xz - [X0, Z0]) * GSCALE * 16).astype(np.int32)
        m = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(uv), 1, shift=4)
        sel = m > 0
        if is_water(p):
            wat[sel] = np.maximum(wat[sel], ytop)
        elif ytop < 400:                    # not the sky-high scenery
            top[sel] = np.maximum(top[sel], ytop)
    water = (wat > top) | ((top < -1e8) & (wat > -1e8))
    hh = np.where(top > -1e8, np.round(top), NO_GROUND).astype(np.int16)
    return hh, water


class Ground:
    def __init__(self, path=None):
        z = np.load(path or RES / "data" / "world_ground.npz")
        self.h = z["h"]
        shp = tuple(z["shape"])
        self.water = np.unpackbits(z["water"])[: shp[0] * shp[1]].reshape(shp).astype(bool)

    def cell(self, x, z):
        u = np.clip(((np.asarray(x) - X0) * GSCALE).astype(int), 0, self.h.shape[1] - 1)
        v = np.clip(((np.asarray(z) - Z0) * GSCALE).astype(int), 0, self.h.shape[0] - 1)
        return v, u

    def drivable_line(self, a, b, max_step=5.0):
        """True if a car can drive straight from a to b: dry ground all the way, no step up or down bigger than
        max_step between neighbouring 4-stud cells (cliffs, walls)."""
        n = max(2, int(math.hypot(b[0] - a[0], b[2] - a[2]) / 3.0) + 1)
        x = np.linspace(a[0], b[0], n)
        z = np.linspace(a[2], b[2], n)
        v, u = self.cell(x, z)
        if self.water[v, u].any():
            return False
        h = self.h[v, u].astype(float)
        if (h == NO_GROUND).any():
            return False
        return bool(np.all(np.abs(np.diff(h)) <= max_step))


def to_px(x, z, scale=SCALE):
    return (x - X0) * scale, (z - Z0) * scale


def bearing_deg(a, b):
    """Compass bearing from a to b (x east, z south; 0 = north)."""
    return math.degrees(math.atan2(b[0] - a[0], -(b[1] - a[1]))) % 360
