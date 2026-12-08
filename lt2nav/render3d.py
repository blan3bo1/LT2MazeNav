"""A 3D model of the maze cave (the Studio parts: boxes and ramps), rendered from any camera pose by exact ray-casting.

Used to line the AR overlay up with the picture: render what the camera *should* see (depth and surface normal per
pixel), take the model's edges (wall/floor creases, wall corners, silhouettes) as 3D points, and move the camera
pose until those points project onto edges of the real frame. See lt2nav/align.py.
"""
import json
import math
import numpy as np

from .world import ROOT

SKIP_TOPS = {"Ferry", "Water"}
NPC_NAMES = ("Joel", "Slam", "Geck", "Timothy")


def _wedge_planes(h):
    # Roblox WedgePart: the slope runs from the bottom front edge (-Z) up to the top back edge (+Z)
    n = np.array([0.0, 1.0 / h[1], -1.0 / h[2]])
    return n / np.linalg.norm(n), 0.0


class MazeModel:
    """Convex parts as plane sets: a point p (part-local) is inside when n_k . p <= b_k for every plane k."""

    def __init__(self, parts_file=ROOT / "data" / "maze_parts.json", include_blockades=False, parts=None,
                 open_door=None, min_size=0.0, skip_tops=SKIP_TOPS):
        """parts: a list of exported parts instead of parts_file (e.g. the whole map, data/world_parts.json).
        open_door: with include_blockades, leave out only that day's open maze door (the others are real walls).
        min_size: skip parts whose largest dimension is below this (small trim doesn't help line anything up)."""
        parts = json.load(open(parts_file)) if parts is None else parts
        C, Rs, N, B, rad = [], [], [], [], []
        for p in parts:
            if p["top"] in skip_tops or any(n in p["path"] for n in NPC_NAMES):
                continue
            if p.get("t", 0) and p["t"] > 0.9:
                continue
            if p["path"].rsplit(".", 1)[-1] in ("PosIndicator", "LineSegment"):
                continue        # the ferry's route markers
            if min_size and max(p["s"]) < min_size:
                continue
            if ".Blockade.Blockade" in p["path"]:
                if not include_blockades:
                    continue    # the maze doors: which one is open changes daily; never draw them as walls
                if open_door is not None and p["path"].rsplit("Blockade", 1)[1] == str(open_door):
                    continue
            c = p["cf"]
            h = np.array(p["s"], float) / 2
            if np.any(h <= 0):
                continue
            n = np.concatenate([np.eye(3), -np.eye(3)])
            b = np.concatenate([h, h])
            if p["shape"] == "WedgePart":
                wn, wb = _wedge_planes(h)
                n = np.vstack([n, wn]); b = np.append(b, wb)
            else:
                n = np.vstack([n, [0, 0, 0]]); b = np.append(b, 1.0)    # unused 7th plane
            C.append(c[:3]); Rs.append(np.array(c[3:]).reshape(3, 3)); N.append(n); B.append(b)
            rad.append(float(np.linalg.norm(h)))
        # float32 halves RAM vs float64; these arrays dominate the 3D model footprint.
        self.c = np.asarray(C, dtype=np.float32)
        self.R = np.asarray(Rs, dtype=np.float32)
        self.n = np.asarray(N, dtype=np.float32)
        self.b = np.asarray(B, dtype=np.float32)
        self.rad = np.asarray(rad, dtype=np.float32)

    @staticmethod
    def rays(R, W, H, vfov):
        f = (H / 2) / math.tan(math.radians(vfov) / 2)
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        d = np.stack([(u - W / 2) / f, -(v - H / 2) / f, -np.ones_like(u)], -1).reshape(-1, 3)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return d @ R.T                                   # camera -> world

    def cast(self, t, d, max_d=120.0):
        """Depth along given world ray directions d (N,3) from t (inf = no hit within max_d)."""
        t = np.asarray(t, dtype=np.float32)
        d = np.asarray(d, dtype=np.float32)
        return self._cast(t, d, max_d, None)[0]

    def render(self, R, t, W=160, H=90, vfov=70.0, max_d=120.0):
        """Per pixel: depth along the ray (inf = nothing within max_d), world normal of the surface hit, part index."""
        d = self.rays(R, W, H, vfov)
        depth, normal, pid = self._cast(t, d, max_d, -R[:, 2])
        return depth.reshape(H, W), normal.reshape(H, W, 3), pid.reshape(H, W)

    def _cast(self, t, d, max_d, fwd):
        n = len(d)
        depth = np.full(n, np.inf)
        normal = np.zeros((n, 3))
        pid = np.full(n, -1)
        rel = self.c - t
        dist = np.linalg.norm(rel, axis=1)
        keep = dist < max_d + self.rad
        if fwd is not None:
            keep &= (rel @ fwd) > -self.rad
        # nearest parts first: their hits cut the far parts' candidate rays short
        ks = np.flatnonzero(keep)
        ks = ks[np.argsort(dist[ks] - self.rad[ks])]
        for k in ks:
            # only the rays that pass through the part's bounding sphere (and could still beat the current depth)
            rk = rel[k]
            proj = d @ rk
            cand = (dist[k] ** 2 - proj ** 2 <= self.rad[k] ** 2) & (proj > -self.rad[k]) & \
                   (proj - self.rad[k] < depth)
            if dist[k] > self.rad[k]:
                cand &= proj > 0
            idx = np.flatnonzero(cand)
            if idx.size == 0:
                continue
            Rk = self.R[k]
            o = (t - self.c[k]) @ Rk                      # ray origin, part-local
            dl = d[idx] @ Rk                              # ray directions, part-local
            nk, bk = self.n[k], self.b[k]
            num = bk - nk @ o                             # (7,)  >= 0: origin is inside that plane
            den = dl @ nk.T                               # (M, 7)
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = num[None, :] / den
            enter = den < 0
            leave = den > 0
            t_in = np.where(enter, tt, -np.inf)
            t_out = np.where(leave, tt, np.inf)
            parallel_out = (den == 0) & (num[None, :] < 0)
            tmin = t_in.max(1)
            face = t_in.argmax(1)
            tmax = t_out.min(1)
            hit = (tmin <= tmax) & (tmin > 0.05) & (tmin < depth[idx]) & ~parallel_out.any(1)
            if hit.any():
                hi = idx[hit]
                depth[hi] = tmin[hit]
                normal[hi] = nk[face[hit]] @ Rk.T
                pid[hi] = k
        depth[depth > max_d] = np.inf
        return depth, normal, pid


def model_edges(depth, normal, max_d=70.0, crease_deg=30.0, jump=0.15):
    """Pixels on model edges: surface creases (normals differ, e.g. wall meets floor) and depth discontinuities
    (silhouettes, marked on the nearer side). Returns bool (H, W)."""
    H, W = depth.shape
    e = np.zeros((H, W), bool)
    near = depth < max_d
    cos_t = math.cos(math.radians(crease_deg))
    for dy, dx in ((0, 1), (1, 0)):
        a = (slice(0, H - dy), slice(0, W - dx))
        b = (slice(dy, H), slice(dx, W))
        da, db = depth[a], depth[b]
        both = near[a] & near[b]
        crease = both & ((normal[a] * normal[b]).sum(-1) < cos_t)
        with np.errstate(invalid="ignore"):
            dj = (np.abs(da - db) / np.minimum(da, db) > jump) & (near[a] | near[b])
        e[a] |= crease | (dj & (da <= db))
        e[b] |= crease | (dj & (db < da))
    return e


def backproject(R, t, depth, mask, vfov=70.0):
    """3D world points of the masked pixels of a depth image."""
    H, W = depth.shape
    d = MazeModel.rays(R, W, H, vfov).reshape(H, W, 3)
    return t + d[mask] * depth[mask][:, None]
