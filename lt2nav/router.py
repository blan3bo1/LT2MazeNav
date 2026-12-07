"""Route planning: shortest car route from any point to a destination for each maze door state."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from .world import navgraph, parts, DESTINATIONS, DOOR_PERIOD, CACHE
from .voxel import is_blockade, blockade_id, V


class Router:
    def __init__(self, min_clear=3.0):
        self.g = g = navgraph("all")
        self.min_clear = min_clear
        self.base = g.matrix(min_clear=min_clear)
        P = g.coords.astype(float)
        from .voxel import world
        self.xyz = np.stack(world(P[:, 0], P[:, 1], P[:, 2]), 1)
        self.xyz[:, 1] -= V / 2
        # nodes covered by each blockade (inflated so the car can't squeeze past)
        self.block_nodes = {}
        for p in parts():
            if not is_blockade(p):
                continue
            c = p["cf"]; pos = np.array(c[:3]); R = np.array(c[3:]).reshape(3, 3); s = np.array(p["s"])
            l = (self.xyz - pos) @ R
            inside = (np.abs(l[:, 0]) <= s[0] / 2 + 4) & (np.abs(l[:, 1]) <= s[1] / 2 + 6) & (np.abs(l[:, 2]) <= s[2] / 2 + 4)
            self.block_nodes[blockade_id(p)] = np.flatnonzero(inside)
        self.targets = {k: g.nearest(*d["pos"]) for k, d in DESTINATIONS.items()}
        self._pred = {}
        self._dist = {}
        self._len = {}

    def matrix_for(self, open_door):
        blocked = np.concatenate([v for k, v in self.block_nodes.items() if k != open_door] or [np.zeros(0, int)])
        keep = np.ones(self.base.shape[0], bool); keep[blocked] = False
        D = sparse.diags(keep.astype(float))
        return (D @ self.base @ D).tocsr()

    def field(self, open_door, dest):
        key = (int(open_door), dest)
        if key not in self._pred:
            f = CACHE / f"route_{open_door}_{dest}_{self.min_clear}.npz"
            if f.exists():
                z = np.load(f); self._dist[key], self._pred[key] = z["dist"], z["pred"]
            else:
                d, pred = dijkstra(self.matrix_for(open_door), directed=False, indices=self.targets[dest], return_predecessors=True)
                self._dist[key], self._pred[key] = d.astype(np.float32), pred.astype(np.int32)
                CACHE.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(f, dist=self._dist[key], pred=self._pred[key])
        return self._dist[key], self._pred[key]

    def precompute(self):
        for door in range(DOOR_PERIOD):
            for dest in DESTINATIONS:
                self.field(door, dest)

    def nearest_node(self, pos, max_dist=40.0, dist_field=None):
        """Nearest reachable node to a world position (prefers nodes with a finite route)."""
        if not hasattr(self, "_tree"):
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self.xyz * np.array([1, 2.0, 1]))
        q = np.asarray(pos, float) * np.array([1, 2.0, 1])
        for k in (16, 256, 4096):
            d, idx = self._tree.query(q, k=k, distance_upper_bound=max_dist)
            ok = np.isfinite(d)
            if dist_field is not None:
                ok &= np.isfinite(dist_field[np.minimum(idx, len(self.xyz) - 1)])
            if ok.any():
                return int(idx[np.argmax(ok)])
            if not np.isfinite(d).all():      # ran out of nodes within max_dist
                return None
        return None

    def route(self, pos, open_door, dest, max_len=None):
        """Polyline (N,3) from pos to the destination, or None if unreachable today."""
        dist, pred = self.field(open_door, dest)
        n = self.nearest_node(np.asarray(pos, float), dist_field=dist)
        if n is None or not np.isfinite(dist[n]):
            return None
        out = [n]
        L = 0.0
        while pred[out[-1]] >= 0:
            nxt = pred[out[-1]]
            L += np.linalg.norm(self.xyz[nxt] - self.xyz[out[-1]])
            out.append(nxt)
            if max_len and L > max_len:
                break
        return smooth(self.xyz[out])

    def length_field(self, open_door, dest):
        """Driving distance in studs along the route tree (dist is a clearance-weighted cost, not a length)."""
        key = (int(open_door), dest)
        if key not in self._len:
            dist, pred = self.field(open_door, dest)
            L = np.full(len(dist), np.inf, np.float32)
            order = np.argsort(dist)
            order = order[np.isfinite(dist[order])]
            L[order[0]] = 0.0
            for n in order[1:]:
                p = pred[n]
                if p >= 0:
                    L[n] = L[p] + np.linalg.norm(self.xyz[n] - self.xyz[p])
            self._len[key] = L
        return self._len[key]

    def remaining(self, pos, open_door, dest):
        dist, _ = self.field(open_door, dest)
        n = self.nearest_node(np.asarray(pos, float), dist_field=dist)
        return None if n is None else float(self.length_field(open_door, dest)[n])


def smooth(poly, step=3.0, win=7):
    """Resample a polyline every `step` studs and smooth it (keeps endpoints)."""
    if len(poly) < 3:
        return poly
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s[-1], step)
    res = np.stack([np.interp(t, s, poly[:, k]) for k in range(3)], 1)
    if len(res) > win:
        k = np.ones(win) / win
        pad = np.concatenate([np.repeat(res[:1], win // 2, 0), res, np.repeat(res[-1:], win // 2, 0)])
        res = np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(3)], 1)
    res[0] = poly[0]
    return np.vstack([res, poly[-1:]])
