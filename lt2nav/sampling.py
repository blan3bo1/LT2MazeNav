"""Generate camera/vehicle pose samples for rendering the training set in Studio."""
import json
import math
import numpy as np
from scipy.sparse.csgraph import dijkstra, connected_components

from .world import navgraph, ENTRANCE, DESTINATIONS, ROOT


def coverage_nodes(min_clear=6.0):
    """Nodes a car can reach from the entrance when every door is open."""
    g = navgraph("all")
    M = g.matrix(min_clear=3.0)
    s = g.nearest(*ENTRANCE)
    d = dijkstra(M, indices=s, limit=20000)
    ok = np.isfinite(d) & (g.clearance >= min_clear)
    return g, np.flatnonzero(ok)


def route_dirs(g, nodes):
    """For each node, unit xz direction toward each destination along the shortest path (all doors open)."""
    M = g.matrix(min_clear=3.0)
    out = {}
    for k, dst in DESTINATIONS.items():
        t = g.nearest(*dst["pos"])
        _, pred = dijkstra(M, indices=t, return_predecessors=True)
        nxt = pred[nodes]
        # look ahead ~10 nodes for a smoother direction
        cur = nxt.copy()
        for _ in range(10):
            ok = cur >= 0
            cur[ok] = np.where(pred[cur[ok]] >= 0, pred[cur[ok]], cur[ok])
        d = np.zeros((len(nodes), 2))
        ok = cur >= 0
        p0 = g.coords[nodes[ok]][:, [0, 2]]
        p1 = g.coords[cur[ok]][:, [0, 2]]
        v = (p1 - p0).astype(float)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        v = np.where(n > 0, v / np.maximum(n, 1e-6), 0)
        d[ok] = v
        out[k] = d
    return out


def make_samples(n, seed=0, neg_frac=0.06, surface_frac=0.10, surface_radius=200.0):
    rng = np.random.default_rng(seed)
    g, nodes = coverage_nodes()
    P = np.array([g.pos(i) for i in nodes])
    surf = P[:, 1] > -60
    near = np.hypot(P[:, 0] - ENTRANCE[0], P[:, 2] - ENTRANCE[2]) < surface_radius
    keep = ~surf | near                       # only the approach to the entrance on the surface
    nodes, P, surf = nodes[keep], P[keep], surf[keep]
    w = np.where(surf, surface_frac / max(surf.sum(), 1), (1 - surface_frac) / max((~surf).sum(), 1))
    w /= w.sum()
    dirs = route_dirs(g, nodes)
    keys = list(dirs)
    samples = []
    for i in range(n):
        if rng.random() < neg_frac:
            # elsewhere on the map: Studio picks ground by raycast
            samples.append({"id": i, "kind": "neg", "x": float(rng.uniform(-1200, 5200)), "z": float(rng.uniform(-2500, 2500)),
                            "yaw": float(rng.uniform(-math.pi, math.pi)), "cam": cam_params(rng)})
            continue
        j = rng.choice(len(nodes), p=w)
        nid = nodes[j]
        p = g.pos(nid) + np.array([rng.uniform(-1, 1), 0, rng.uniform(-1, 1)])
        r = rng.random()
        if r < 0.65:
            k = keys[rng.integers(len(keys))]
            v = dirs[k][j]
            if np.allclose(v, 0):
                yaw = rng.uniform(-math.pi, math.pi)
            else:
                # Roblox: forward = -Z (LookVector). yaw = atan2(-dx, -dz)
                yaw = math.atan2(-v[0], -v[1]) + rng.normal(0, 0.25)
                if rng.random() < 0.15:  # driving the wrong way / backtracking
                    yaw += math.pi
        else:
            yaw = rng.uniform(-math.pi, math.pi)
        samples.append({"id": i, "kind": "pos", "x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
                        "yaw": float(yaw), "cam": cam_params(rng)})
    return samples


def cam_params(rng):
    first = rng.random() < 0.08
    if rng.random() < 0.7:
        orbit = rng.normal(0, 0.25)
    else:
        orbit = rng.uniform(-math.pi, math.pi)
    return {
        "first": bool(first),
        "orbit": float(orbit),                     # camera yaw relative to the car's heading (0 = behind)
        "pitch": float(rng.uniform(-0.70, -0.05)),  # radians, negative = looking down
        "dist": float(rng.uniform(9, 30)),
        "focus_h": float(rng.uniform(3.5, 6.5)),   # focus height above floor (head of driver)
        "vehicle": ["Pickup1", "UtilityTruck", "UtilityTruck2", "ATV", "Pickup1", "Pickup1"][rng.integers(6)],
        "clock": float(rng.uniform(0, 24)),
        "lamps": bool(rng.random() < 0.93),
    }


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    out = ROOT / "data" / f"samples_{seed}.json"
    s = make_samples(n, seed)
    json.dump(s, open(out, "w"))
    print("wrote", len(s), "samples to", out)
