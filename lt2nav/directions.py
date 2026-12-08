"""Turn-by-turn directions ("Turn right · 60 studs") from the route the engine plans.

A turn is announced where the route's heading changes by more than STRAIGHT_DEG AND the player has a choice
there: a junction (three or more ways out within a few car lengths) or an open cave room. Bends in a corridor
with only one way on aren't announced, like a sat-nav doesn't announce every curve in the road.

Ways out are counted on the drivable navigation graph (not by straight-line distance, so a parallel corridor
behind a wall doesn't count): the nodes JUNCTION_R1..R2 studs away along the floor, grouped into connected runs.
"""
import math

import numpy as np

STRAIGHT_DEG = 35.0      # heading changes smaller than this (through a bend) count as "continue"
WINDOW = 14.0            # studs over which a turn's heading change is measured
MIN_AHEAD = 3.0          # manoeuvres closer than this are treated as already under way
JUNCTION_R1, JUNCTION_R2 = 11.0, 15.0


def _headings(xz):
    d = np.diff(xz, axis=0)
    return np.arctan2(d[:, 0], -d[:, 1])        # 0 = north (-z), clockwise positive (east = +90°)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def classify(deg):
    """Signed heading change (deg, + = right) -> (kind, text)."""
    a = abs(deg)
    side = "right" if deg > 0 else "left"
    if a < STRAIGHT_DEG:
        return "straight", "Continue straight"
    if a < 60:
        return f"slight_{side}", f"Keep {side}"
    if a < 135:
        return side, f"Turn {side}"
    if a < 165:
        return f"sharp_{side}", f"Sharp {side}"
    return f"uturn_{side}", "Turn around"


class Directions:
    def __init__(self, router, roads=None):
        self.router = router
        self.roads = roads             # outside the cave: the road graph (worldroute.RoadGraph)
        self._ways = {}
        self._A = None

    # -------------------------------------------------------------------------------- junctions
    def _length_matrix(self):
        if self._A is None:
            from scipy import sparse
            g, mc = self.router.g, self.router.min_clear
            r, c, d = g.edges
            keep = np.minimum(g.clearance[r], g.clearance[c]) >= mc
            r, c, d = r[keep], c[keep], d[keep]
            n = len(g.coords)
            self._A = sparse.coo_matrix((np.concatenate([d, d]), (np.concatenate([r, c]), np.concatenate([c, r]))),
                                        shape=(n, n)).tocsr()
        return self._A

    def ways_out(self, node):
        """Number of separate ways out of the area around a graph node (0 = open room, i.e. one ring all round)."""
        if node in self._ways:
            return self._ways[node]
        from scipy.sparse.csgraph import connected_components, dijkstra
        A = self._length_matrix()
        d = dijkstra(A, directed=False, indices=node, limit=JUNCTION_R2)
        ring = np.flatnonzero((d >= JUNCTION_R1) & (d <= JUNCTION_R2))
        if len(ring) == 0:
            n = 1
        else:
            k, lab = connected_components(A[ring][:, ring], directed=False)
            sizes = np.bincount(lab)
            k = int((sizes >= 3).sum())             # ignore single-voxel specks
            # one run that goes all the way round = an open room
            xz = self.router.xyz[ring][:, [0, 2]] - self.router.xyz[node, [0, 2]]
            ang = np.arctan2(xz[:, 0], -xz[:, 1])
            cover = len(np.unique(((ang + math.pi) / (2 * math.pi) * 24).astype(int) % 24)) / 24
            n = 0 if (k <= 1 and cover > 0.8) else k
        if len(self._ways) > 20000:
            self._ways.clear()
        self._ways[node] = n
        return n

    def is_choice(self, p, turn_deg):
        """Worth announcing: a junction, or a clear turn (60°+) in an open room. Outside the cave: a road junction,
        or a clear turn off the road (across open ground)."""
        from .worldroute import in_cave
        p = np.asarray(p, float)
        if self.roads is not None and not in_cave(p):
            if self.roads.junction_near(p, 25.0):
                return True
            return abs(turn_deg) >= 60 and not self.roads.near_road(p, 12.0)
        node = self.router.nearest_node(p, max_dist=8.0)
        if node is None:
            return True
        w = self.ways_out(node)
        return w >= 3 or (w == 0 and abs(turn_deg) >= 60)

    # -------------------------------------------------------------------------------- manoeuvres
    def next_maneuver(self, route, remaining=None, dest_label="destination", ferry=None):
        """{"kind", "text", "dist"} for the route ahead (dist = studs to the manoeuvre), or None. ferry: (i0, i1)
        route indices of a ferry crossing ahead."""
        if route is None or len(route) < 3:
            return None
        p = np.asarray(route, float)
        seg = np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(remaining) if remaining is not None else float(s[-1])
        arrive = {"kind": "arrive", "text": f"Arrive at {dest_label}", "dist": total}
        if s[-1] < 1.0:
            return arrive
        if ferry is not None:
            i0, i1 = ferry
            if i0 <= 0:
                return {"kind": "ferry", "text": "Ride the ferry across", "dist": float(s[min(i1, len(s) - 1)])}
            fer = {"kind": "ferry", "text": "Take the ferry", "dist": float(s[min(i0, len(s) - 1)])}
            m = self.next_maneuver(p[:i0 + 1], None, "the ferry dock")
            return fer if m is None or m["kind"] == "arrive" else m
        h = _headings(p[:, [0, 2]])
        n = len(h)
        i = 0
        while i < n:
            if s[i] < MIN_AHEAD:
                i += 1
                continue
            j = min(int(np.searchsorted(s, s[i] + WINDOW)), n - 1)
            if j <= i:
                break
            if abs(math.degrees(_wrap(h[j] - h[i - 1]))) >= STRAIGHT_DEG:
                # apex = where the heading changes fastest; the turn = heading before the bend vs after it
                k = i + int(np.argmax(np.abs(_wrap(np.diff(h[i - 1:j + 1])))))
                a = h[max(int(np.searchsorted(s, s[k] - WINDOW)), 0)]
                b = h[min(int(np.searchsorted(s, s[k] + WINDOW)), n - 1)]
                turn = math.degrees(_wrap(b - a))
                kind, text = classify(turn)
                if kind != "straight" and self.is_choice(p[k], turn):
                    if s[k] > total - 8:
                        return arrive
                    return {"kind": kind, "text": text, "dist": float(s[k])}
                i = j                                   # past this bend
                continue
            i += 1
        return arrive


def fmt_dist(studs):
    """'60 studs', rounded the way a sat-nav does: to 5 below 100, to 10 below 500, to 50 above."""
    if studs is None:
        return ""
    v = max(0.0, float(studs))
    step = 5 if v < 100 else 10 if v < 500 else 50
    return f"{int(round(v / step) * step)} studs"
