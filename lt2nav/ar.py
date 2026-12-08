"""Turn a route polyline + camera pose into 2D shapes (Google-Maps-Live-View style ground arrows)."""
import math
import numpy as np

from .camera import project, CANON_VFOV
from .voxel import X0, Y0, Z0, V

BLUE = (0.10, 0.55, 1.00)
WHITE = (1.0, 1.0, 1.0)
GOLD = (1.0, 0.78, 0.15)


class LineOfSight:
    """Visibility test along camera->point segments.
    Backed by a voxel occupancy grid (legacy) or a 3D ray-cast model (low RAM)."""

    def __init__(self, occ=None, model=None):
        self.occ = occ
        self.model = model
        self.shape = None if occ is None else np.array(occ.shape)

    def visible(self, cam, pts, step=1.0, margin=1.5):
        """Boolean per point: segment cam->pt free of solid geometry (ignoring the last `margin` studs)."""
        pts = np.asarray(pts, float)
        if len(pts) == 0:
            return np.ones(0, bool)
        if self.model is not None:
            d = pts - np.asarray(cam, float)
            L = np.linalg.norm(d, axis=1)
            ok = np.ones(len(L), bool)
            nz = L > 1e-6
            if not nz.any():
                return ok
            dirs = d[nz] / L[nz][:, None]
            max_d = float(np.nanmax(L[nz]))
            hit = self.model.cast(np.asarray(cam, float), dirs, max_d=max_d)
            ok[nz] = ~(np.isfinite(hit) & (hit < (L[nz] - margin)))
            return ok
        # voxel fallback
        d = pts - cam
        L = np.linalg.norm(d, axis=1)
        n = int(np.ceil(L.max() / step)) if len(L) else 0
        if n == 0:
            return np.ones(len(pts), bool)
        s = np.linspace(0, 1, n + 1)[None, :, None]
        samples = cam[None, None, :] + d[:, None, :] * s  # (N, n+1, 3)
        ok_len = (s[..., 0] * L[:, None]) < (L[:, None] - margin)
        idx = np.floor((samples - np.array([X0, Y0, Z0])) / V).astype(int)
        inb = np.all((idx >= 0) & (idx < self.shape), axis=-1)
        solid = np.zeros(inb.shape, bool)
        ii = idx[inb]
        solid[inb] = self.occ[ii[:, 0], ii[:, 1], ii[:, 2]]
        return ~np.any(solid & ok_len, axis=1)


def _frame(route):
    """Unit tangents and left normals (xz) along the polyline."""
    d = np.gradient(route[:, [0, 2]], axis=0)
    n = np.linalg.norm(d, axis=1, keepdims=True)
    tang = d / np.maximum(n, 1e-6)
    left = np.stack([tang[:, 1], -tang[:, 0]], 1)  # rotate so 'left' is on the driver's left (Roblox x/z)
    return tang, left


def build_shapes(route, R, t, W, H, los=None, ahead=140.0, width=5.0, vfov=CANON_VFOV, dest_label=None):
    """Return list of dicts: {'poly': (N,2) window px, 'fill': (r,g,b,a), 'stroke': ...} back-to-front."""
    shapes = []
    if route is None or len(route) < 2:
        return shapes
    seg = np.linalg.norm(np.diff(route, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    keep = s <= ahead
    keep[: min(len(keep), 2)] = True
    r = route[keep].copy()
    s = s[keep]
    r[:, 1] += 0.35  # just above the floor
    tang, left = _frame(r)
    L3 = np.stack([left[:, 0], np.zeros(len(r)), left[:, 1]], 1)
    lp = r + L3 * width / 2
    rp = r - L3 * width / 2
    vis = los.visible(t, r + np.array([0, 1.0, 0])) if los is not None else np.ones(len(r), bool)
    (ul, dl), (ur, dr) = project(lp, R, t, W, H, vfov), project(rp, R, t, W, H, vfov)
    near = 0.6
    # ribbon quads, far to near so near ones paint on top
    for i in range(len(r) - 2, -1, -1):
        if not (vis[i] and vis[i + 1]):
            continue
        if min(dl[i], dl[i + 1], dr[i], dr[i + 1]) < near:
            continue
        a = 0.55 * max(0.15, 1 - s[i] / ahead)
        poly = np.array([ul[i], ul[i + 1], ur[i + 1], ur[i]])
        if np.abs(poly).max() > 20 * max(W, H):
            continue
        shapes.append({"poly": poly, "fill": (*BLUE, a)})
    # chevrons every 8 studs
    for k in np.arange(4.0, s[-1], 8.0):
        i = int(np.searchsorted(s, k))
        if i >= len(r) or not vis[i]:
            continue
        c = r[i] + np.array([0, 0.05, 0])
        tg = np.array([tang[i, 0], 0, tang[i, 1]]); lf = L3[i]
        # chevron outline: outer V (tip forward) then inner V offset backwards
        th = 1.0
        pts = np.array([c - tg * 1.2 + lf * 1.8, c + tg * 1.6, c - tg * 1.2 - lf * 1.8,
                        c - tg * (1.2 + th) - lf * 1.8, c + tg * (1.6 - th), c - tg * (1.2 + th) + lf * 1.8])
        uv, d = project(pts, R, t, W, H, vfov)
        if d.min() < near:
            continue
        a = 0.9 * max(0.2, 1 - k / ahead)
        shapes.append({"poly": uv, "fill": (*WHITE, a)})
    # floating turn arrow at the next sharp turn within 45 studs
    turn = next_turn(r, tang, s, within=45.0)
    if turn is not None:
        i, ang = turn
        if vis[i]:
            shapes += turn_arrow(r[i], tang[i], ang, R, t, W, H, vfov)
    return shapes


def next_turn(r, tang, s, within=45.0, min_angle=35.0):
    h = np.degrees(np.unwrap(np.arctan2(tang[:, 1], tang[:, 0])))
    for i in range(len(r)):
        if s[i] > within:
            break
        j = np.searchsorted(s, s[i] + 12.0)
        if j >= len(r):
            break
        d = h[j] - h[i]
        if abs(d) >= min_angle and s[i] > 6:
            return i, d
    return None


def turn_arrow(p, tg, ang, R, t, W, H, vfov):
    """Screen-facing turn sign (like a road sign) floating above the turn, bending toward the new direction."""
    a = math.radians(ang)
    t2 = np.array([tg[0] * math.cos(a) - tg[1] * math.sin(a), tg[0] * math.sin(a) + tg[1] * math.cos(a)])
    c = p + np.array([0, 6.0, 0])
    after = c + np.array([t2[0], 0, t2[1]]) * 10.0
    uv, d = project(np.array([c, after]), R, t, W, H, vfov)
    if d[0] < 2.0:
        return []
    side = 1.0 if (d[1] > 0.5 and uv[1, 0] >= uv[0, 0]) or (d[1] <= 0.5 and ang > 0) else -1.0
    f = (H / 2) / math.tan(math.radians(vfov) / 2)
    sz = float(np.clip(f * 2.5 / d[0], 14, 70))  # ~2.5 studs tall, kept readable
    # "bent arrow" outline in unit coords: vertical shaft rising, then turning toward +x
    shape = np.array([[-0.18, 1.0], [-0.18, -0.15], [0.05, -0.38], [0.45, -0.38], [0.45, -0.70], [1.0, -0.20],
                      [0.45, 0.30], [0.45, -0.02], [0.18, -0.02], [0.18, 1.0]])
    shape[:, 0] *= side
    poly = uv[0] + shape * sz
    return [{"poly": poly, "fill": (*GOLD, 0.95), "stroke": (0, 0, 0, 0.7)}]


def destination_pin(pos, R, t, W, H, vfov=CANON_VFOV, los=None):
    top = np.array(pos, float) + np.array([0, 9.0, 0])
    uv, d = project(np.array([top, np.array(pos, float) + [0, 1, 0]]), R, t, W, H, vfov)
    if d[0] < 1:
        return None
    return {"top": uv[0], "base": uv[1], "dist": float(d[0])}
