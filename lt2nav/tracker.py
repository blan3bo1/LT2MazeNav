"""Temporal pose filter: discrete Bayes filter over position cells + smoothed orientation."""
import math
import time
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .cells import load_cells, CELL
from .camera import R_from_yaw_pitch


class PoseTracker:
    def __init__(self, router, sigma=CELL * 1.0, alpha=0.6):
        self.key, self.centers = load_cells()
        K = len(self.centers)
        self.alpha = alpha
        # floor height per cell (median of nav nodes inside it) -> used for camera y and level-aware transitions
        xyz = router.xyz
        tree = cKDTree(self.centers)
        lvl_nodes = (xyz[:, 1] > -90).astype(int)
        floor = np.full(K, np.nan)
        d, idx = tree.query(xyz[:, [0, 2]], k=4)
        for j in range(4):
            ok = (self.key[idx[:, j], 2] == lvl_nodes) & (d[:, j] < CELL)
            cells, ys = idx[ok, j], xyz[ok, 1]
            order = np.argsort(cells)
            cells, ys = cells[order], ys[order]
            u, start = np.unique(cells, return_index=True)
            med = np.array([np.median(a) for a in np.split(ys, start[1:])]) if len(u) else []
            fill = np.isnan(floor[u])
            floor[u[fill]] = np.asarray(med)[fill]
        lv = self.key[:, 2]
        floor[np.isnan(floor) & (lv == 0)] = -170.0
        floor[np.isnan(floor) & (lv == 1)] = -17.0
        self.floor = floor
        # transition: gaussian over neighbours within 3 cells, only between cells with similar floor height
        pairs = tree.query_pairs(CELL * 3.01, output_type="ndarray")
        i, j = pairs[:, 0], pairs[:, 1]
        ok = np.abs(floor[i] - floor[j]) < 24
        i, j = i[ok], j[ok]
        dist = np.linalg.norm(self.centers[i] - self.centers[j], axis=1)
        w = np.exp(-dist ** 2 / (2 * sigma ** 2))
        T = sparse.coo_matrix((np.concatenate([w, w, np.ones(K)]), (np.concatenate([i, j, np.arange(K)]), np.concatenate([j, i, np.arange(K)]))), shape=(K, K)).tocsr()
        T = sparse.diags(1.0 / np.asarray(T.sum(1)).ravel()) @ T
        self.T = T.T.tocsr()  # belief_new = T^T belief
        self.reset()

    def reset(self):
        K = len(self.centers)
        self.belief = np.full(K, 1.0 / K)
        self.yaw = None; self.pitch = None; self.height = None; self.pos = None
        self.inside = 0.0
        self.t_last = None
        self.confidence = 0.0
        self.n = 0

    def update(self, cell_prob, yaw, pitch, height, inside_prob, t=None):
        t = time.time() if t is None else t
        dt = 0.1 if self.t_last is None else min(2.0, max(0.02, t - self.t_last))
        self.t_last = t
        self.inside = 0.7 * self.inside + 0.3 * inside_prob if self.n else inside_prob
        self.n += 1
        # predict: diffuse ~ one step per 0.1 s (car speeds up to ~45 studs/s)
        b = self.belief
        for _ in range(max(1, int(round(dt / 0.1)))):
            b = self.T @ b
        b = b + 1e-5 / len(b)
        # correct
        like = np.power(np.clip(cell_prob, 1e-9, 1), self.alpha) + 1e-4 / len(b)
        b = b * like
        b /= b.sum()
        self.belief = b
        i = int(np.argmax(b))
        d = np.linalg.norm(self.centers - self.centers[i], axis=1)
        nb = (d < CELL * 2.1) & (self.key[:, 2] == self.key[i, 2])
        w = b * nb
        xz = (self.centers * w[:, None]).sum(0) / w.sum()
        self.confidence = float(b[d < CELL * 3].sum())
        # orientation: circular EMA, but follow big jumps (user swinging the camera) immediately
        if self.yaw is None or abs(_wrap(yaw - self.yaw)) > math.radians(40):
            self.yaw = yaw
        else:
            self.yaw = _wrap(self.yaw + 0.55 * _wrap(yaw - self.yaw))
        self.pitch = pitch if self.pitch is None else self.pitch + 0.5 * (pitch - self.pitch)
        self.height = height if self.height is None else self.height + 0.4 * (height - self.height)
        y = self.floor[i] + self.height
        new = np.array([xz[0], y, xz[1]])
        if self.pos is None or np.linalg.norm(new - self.pos) > 30:
            self.pos = new
        else:
            self.pos = self.pos + 0.5 * (new - self.pos)
        return self.pose()

    def pose(self):
        if self.pos is None:
            return None
        return R_from_yaw_pitch(self.yaw, self.pitch), self.pos.copy()

    def floor_at(self, x, z, level=None):
        d = np.linalg.norm(self.centers - np.array([x, z]), axis=1)
        if level is not None:
            d = np.where(self.key[:, 2] == level, d, np.inf)
        return float(self.floor[int(np.argmin(d))])


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
