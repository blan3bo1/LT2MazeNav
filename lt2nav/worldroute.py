"""Routes across all of Lumberland: the road network (the map's "Road" parts, the bridge deck and the ferry), joined
up with the maze router for destinations inside the cave.

The roads are strips (and ramps) in the exported map: each becomes a centre line sampled every few studs along its
top surface; strips that touch or overlap are joined where their samples meet. The ferry is one edge between its
docks (costed as its crossing time). A route starts and ends with a straight off-road leg to the nearest suitable
road point, so any spot on the map can be reached.
"""
import math

import numpy as np

from .paths import RES

STEP = 8.0             # studs between centre-line samples
JOIN = 26.0            # samples of different strips this close (horizontally) are connected (junctions, overlaps)
JOIN_DY = 8.0
OFFROAD = 1.6          # an off-road stud costs this much more than a road stud (prefer the roads)
FERRY_COST = 2500.0    # studs-equivalent of taking the ferry (ticket, wait, crossing)
SAMPLE_OUT = 4.0       # spacing of the returned route polyline (the AR arrows are built from it)


def _rot(p):
    c = p["cf"]
    return np.array(c[:3], float), np.array(c[3:], float).reshape(3, 3), np.array(p["s"], float) / 2


def road_lines(parts):
    """Centre lines (list of (N, 3) arrays) of the road strips, ramps and the bridge deck."""
    lines = []
    for p in parts:
        name = p["path"].rsplit(".", 1)[-1]
        bridge = p["top"] == "Bridge" and min(p["s"][0], p["s"][2]) >= 40 and max(p["s"][0], p["s"][2]) >= 60 \
            and p["s"][1] <= 4
        if name != "Road" and not bridge:
            continue
        c, R, h = _rot(p)
        if p["shape"] == "WedgePart":
            # slope from the bottom front edge (-Z) up to the top back edge (+Z)
            n = max(2, int(2 * h[2] / STEP) + 1)
            z = np.linspace(-h[2], h[2], n)
            loc = np.stack([np.zeros(n), h[1] * z / h[2], z], 1)
        else:
            ax = 0 if h[0] >= h[2] else 2
            n = max(2, int(2 * h[ax] / STEP) + 1)
            s = np.linspace(-h[ax], h[ax], n)
            loc = np.zeros((n, 3))
            loc[:, ax] = s
            loc[:, 1] = h[1]
        lines.append(loc @ R.T + c)
    return lines


LINK = 160.0           # road points of different strips this far apart are linked off-road if the ground between allows


class RoadGraph:
    """The road network. Built from the exported map by tools/build_world.py and saved (data/world_roads.npz);
    RoadGraph() loads that, RoadGraph.build(parts, meta, ground) makes it."""

    def __init__(self, path=None, ground=None):
        z = np.load(path or RES / "data" / "world_roads.npz")
        self._setup(z["P"], z["seg"], z["r"], z["c"], z["w"], z["ferry_path"] if "ferry_path" in z else None,
                    tuple(z["ferry_ab"]) if "ferry_ab" in z else None)
        self.ground = ground

    def _setup(self, P, seg, r, c, w, ferry_path, ferry_ab):
        from scipy import sparse
        from scipy.spatial import cKDTree
        n = len(P)
        self.P, self.seg = np.asarray(P, float), np.asarray(seg)
        self.edges = (np.asarray(r), np.asarray(c), np.asarray(w, float))
        r, c, w = self.edges
        self.A = sparse.coo_matrix((np.concatenate([w, w]), (np.concatenate([r, c]), np.concatenate([c, r]))),
                                   shape=(n, n)).tocsr()
        self.tree = cKDTree(self.P[:, [0, 2]])
        self.deg = np.diff((self.A > 0).astype(int).tocsr().indptr)
        # road junctions: points where the road leaves in three or more separate directions (road points 16-30 studs
        # away, grouped by bearing)
        road = self.seg >= 0
        rt = cKDTree(self.P[road][:, [0, 2]])
        RP = self.P[road][:, [0, 2]]
        ways = np.zeros(n, int)
        for i in np.flatnonzero(road):
            q = self.P[i, [0, 2]]
            nb = RP[rt.query_ball_point(q, 30.0)] - q
            d = np.hypot(nb[:, 0], nb[:, 1])
            nb = nb[d >= 16.0]
            if len(nb) == 0:
                continue
            a = np.sort(np.degrees(np.arctan2(nb[:, 0], -nb[:, 1])) % 360)
            gaps = np.diff(np.concatenate([a, [a[0] + 360]]))
            ways[i] = max(1, int((gaps > 40.0).sum()))
        self.road_deg = ways
        self.ferry = None if ferry_ab is None else {"a": int(ferry_ab[0]), "b": int(ferry_ab[1]),
                                                     "path": np.asarray(ferry_path, float)}

    def save(self, path):
        r, c, w = self.edges
        extra = {} if self.ferry is None else {"ferry_ab": np.array([self.ferry["a"], self.ferry["b"]]),
                                               "ferry_path": self.ferry["path"]}
        np.savez_compressed(path, P=self.P, seg=self.seg, r=r, c=c, w=w, **extra)

    @classmethod
    def build(cls, parts, meta, ground):
        from scipy.spatial import cKDTree
        lines = road_lines(parts)
        pts, seg, r, c, w = [], [], [], [], []
        for k, L in enumerate(lines):
            base = len(pts)
            pts.extend(L)
            seg.extend([k] * len(L))
            for i in range(len(L) - 1):
                r.append(base + i); c.append(base + i + 1); w.append(float(np.linalg.norm(L[i + 1] - L[i])))
        P = np.array(pts)
        seg = np.array(seg)
        tree = cKDTree(P[:, [0, 2]])
        for i, j in tree.query_pairs(JOIN):
            if seg[i] != seg[j] and abs(P[i, 1] - P[j, 1]) <= JOIN_DY:
                r.append(i); c.append(j); w.append(float(np.linalg.norm(P[i] - P[j])) * 1.05)
        # off-road links between strips that don't touch (the bridge's raised middle, the mountain ramps): the closest
        # few point pairs per pair of strips, where the ground between is drivable
        best = {}
        for i, j in tree.query_pairs(LINK):
            if seg[i] == seg[j]:
                continue
            d = float(np.linalg.norm(P[i] - P[j]))
            key = (min(seg[i], seg[j]), max(seg[i], seg[j]))
            best.setdefault(key, []).append((d, i, j))
        for key, lst in best.items():
            lst.sort()
            added = 0
            for d, i, j in lst[:12]:
                if d <= JOIN:
                    break                       # already joined directly
                if ground.drivable_line(P[i], P[j]):
                    r.append(i); c.append(j); w.append(d * OFFROAD)
                    added += 1
                    if added >= 2:
                        break
        # the ferry: its two docks, joined to the nearest road points off-road, and to each other
        trip = meta.get("ferry", {}).get("TripOver") or []
        if len(trip) >= 2:
            fp = np.array([q["p"] for q in trip], float)
            a, b = fp[0].copy(), fp[-1].copy()
            path = cls._order(fp, a)
            ia, ib = len(P), len(P) + 1
            P = np.vstack([P, a, b])
            seg = np.append(seg, [-1, -1])
            for dock in (ia, ib):
                d = np.hypot(*(P[:ia, [0, 2]] - P[dock, [0, 2]]).T)
                for j in np.argsort(d)[:3]:
                    r.append(dock); c.append(int(j)); w.append(float(d[j]) * OFFROAD)
            r.append(ia); c.append(ib); w.append(FERRY_COST)
            ferry_path, ferry_ab = path, (ia, ib)
        else:
            ferry_path = ferry_ab = None
        g = cls.__new__(cls)
        g._setup(P, seg, r, c, w, ferry_path, ferry_ab)
        g.ground = ground
        return g

    @staticmethod
    def _order(fp, start):
        """The ferry's route markers in order along the crossing (nearest-neighbour chain from one dock)."""
        left = list(range(len(fp)))
        cur = int(np.argmin(np.linalg.norm(fp - start, axis=1)))
        out = [cur]
        left.remove(cur)
        while left:
            d = [np.linalg.norm(fp[j] - fp[cur]) for j in left]
            cur = left[int(np.argmin(d))]
            out.append(cur)
            left.remove(cur)
        return fp[out]

    def _ends(self, p, k=12, max_d=600.0):
        d, i = self.tree.query(np.asarray(p, float)[[0, 2]], k=k)
        keep = np.isfinite(d) & (d <= max_d)
        if self.ground is not None:
            ok = keep.copy()
            for n in np.flatnonzero(keep):
                ok[n] = d[n] < 12 or self.ground.drivable_line(np.asarray(p, float), self.P[i[n]], max_step=8.0)
            if ok.any():
                keep = ok
        if not keep.any():
            d, i = self.tree.query(np.asarray(p, float)[[0, 2]], k=1)
            return np.atleast_1d(i), np.atleast_1d(d)
        return i[keep], d[keep]

    def route(self, a, b):
        """Polyline (N, 3) from a to b over the roads (with off-road legs at the ends), and the indices of the route
        points where the ferry leg starts / ends (or None)."""
        from scipy.sparse.csgraph import dijkstra
        a, b = np.asarray(a, float), np.asarray(b, float)
        direct = math.hypot(*(b - a)[[0, 2]])
        ia, da = self._ends(a)
        ib, db = self._ends(b)
        D, pred = dijkstra(self.A, directed=False, indices=ia, return_predecessors=True)
        tot = da[:, None] * OFFROAD + D[:, ib] + db[None, :] * OFFROAD
        k, j = np.unravel_index(int(np.argmin(tot)), tot.shape)
        if direct * OFFROAD <= tot[k, j] and (self.ground is None or self.ground.drivable_line(a, b, max_step=8.0)):
            return self._resample(np.array([a, b]))[0], None          # closer straight across than via the roads
        node, path = ib[j], []
        while node >= 0 and node != ia[k]:
            path.append(node)
            node = pred[k, node]
        path.append(ia[k])
        path = path[::-1]
        pts, ferry = [a, self.P[path[0]]], None
        for n0, n1 in zip(path[:-1], path[1:]):
            if self.ferry and {n0, n1} == {self.ferry["a"], self.ferry["b"]}:
                fp = self.ferry["path"] if n0 == self.ferry["a"] else self.ferry["path"][::-1]
                ferry = (len(pts), len(pts) + len(fp))
                pts.extend(fp)
            pts.append(self.P[n1])
        pts.append(b)
        poly = np.array(pts)
        out, fi = self._resample(poly, ferry)
        return out, fi

    @staticmethod
    def _resample(poly, ferry=None):
        seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        if s[-1] < 1e-6:
            return poly[:1].repeat(2, 0), None
        ss = np.arange(0, s[-1], SAMPLE_OUT)
        ss = np.append(ss, s[-1])
        out = np.stack([np.interp(ss, s, poly[:, k]) for k in range(3)], 1)
        fi = None
        if ferry is not None:
            a, b = ferry
            fi = (int(np.searchsorted(ss, s[a])), int(np.searchsorted(ss, s[min(b, len(s) - 1)])))
        return out, fi

    def junction_near(self, p, r=30.0):
        """A road junction (three or more ways) within r studs of p."""
        idx = self.tree.query_ball_point(np.asarray(p, float)[[0, 2]], r)
        return any(self.road_deg[i] >= 3 for i in idx)

    def near_road(self, p, r=12.0):
        """A road point within r studs of p."""
        idx = self.tree.query_ball_point(np.asarray(p, float)[[0, 2]], r)
        return any(self.seg[i] >= 0 for i in idx)


# ------------------------------------------------------------------------------------------------ maze + roads
MAZE_BOX = (2900.0, 5460.0, -60.0, 1300.0)     # the maze router's area (x0, x1, z0, z1)
CAVE_Y = -30.0                                  # below this, inside that box, is the cave


def in_cave(p):
    x0, x1, z0, z1 = MAZE_BOX
    return x0 <= p[0] <= x1 and z0 <= p[2] <= z1 and p[1] < CAVE_Y


class Planner:
    """route(pos, door, dest) like the maze Router's, for any start and destination on the map."""

    def __init__(self, maze_router, roads, destinations, entrance):
        self.maze = maze_router
        self.roads = roads
        self.dests = destinations
        self.entrance = np.asarray(entrance, float)
        self.ferry_at = None              # (i0, i1) route indices of the ferry leg of the last route, if any
        self.targets = maze_router.targets

    def route(self, pos, door, dest, max_len=None):
        pos = np.asarray(pos, float)
        d = self.dests.get(dest)
        if d is None:
            return None
        goal = np.asarray(d["pos"], float)
        self.ferry_at = None
        a_cave, b_cave = in_cave(pos), in_cave(goal)
        if a_cave and b_cave:
            return self.maze.route(pos, door, dest, max_len=max_len)
        if a_cave:
            r1 = self.maze.route(pos, door, "entrance", max_len=max_len)
            if r1 is None:
                return None
            r2, fi = self.roads.route(self.entrance, goal)
            if fi is not None:
                self.ferry_at = (fi[0] + len(r1) - 1, fi[1] + len(r1) - 1)
            return np.vstack([r1, r2[1:]])
        if b_cave:
            r1, fi = self.roads.route(pos, self.entrance)
            r2 = self.maze.route(self.entrance, door, dest)
            if r2 is None:
                return None
            self.ferry_at = fi
            return np.vstack([r1, r2[1:]])
        r, fi = self.roads.route(pos, goal)
        self.ferry_at = fi
        return r
