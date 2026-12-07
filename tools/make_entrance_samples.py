"""Extra training samples along the drive up to the maze entrance (slope, junction, entrance ramp).

The main sample set weights everything above y=-60 as "surface" (10% of samples spread over a 200-stud disc), so
the upper entrance ramp got only a handful of renders; live, the network lost track there and flipped its heading.

    .venv/bin/python tools/make_entrance_samples.py 3000   ->  data/samples_entr.json
"""
import json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.router import Router  # noqa: E402
from lt2nav.sampling import coverage_nodes, cam_params  # noqa: E402
from lt2nav.world import ROOT  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
rng = np.random.default_rng(77)
r = Router()
route = None
for door in range(8):
    route = r.route([4760, -125, 700], door, "entrance")
    if route is not None:
        break
route = np.asarray(route)
g, nodes = coverage_nodes(min_clear=3.0)
P = np.array([g.pos(i) for i in nodes])
# distance of every node to the route polyline (xz, with a height check against the nearest route point)
d = np.full(len(P), np.inf); dirs = np.zeros((len(P), 2))
for a, b in zip(route[:-1], route[1:]):
    ab = (b - a)[[0, 2]]; L2 = max(float(ab @ ab), 1e-9)
    t = np.clip(((P[:, [0, 2]] - a[[0, 2]]) @ ab) / L2, 0, 1)
    foot = a[[0, 2]] + t[:, None] * ab
    dd = np.linalg.norm(P[:, [0, 2]] - foot, axis=1)
    hy = a[1] + t * (b[1] - a[1])
    ok = (dd < d) & (np.abs(P[:, 1] - hy) < 8)
    d[ok] = dd[ok]; dirs[ok] = ab / math.sqrt(L2)
keep = d < 18
P, dirs = P[keep], dirs[keep]
print(len(P), "nodes near the entrance route;", len(route), "route points")
out = []
for i in range(n):
    j = rng.integers(len(P))
    p = P[j] + np.array([rng.uniform(-1, 1), 0, rng.uniform(-1, 1)])
    v = dirs[j]
    u = rng.random()
    if u < 0.45:
        yaw = math.atan2(-v[0], -v[1]) + rng.normal(0, 0.3)          # driving out
    elif u < 0.75:
        yaw = math.atan2(v[0], v[1]) + rng.normal(0, 0.3)            # driving in
    else:
        yaw = rng.uniform(-math.pi, math.pi)
    out.append({"id": 2_000_000 + i, "kind": "pos", "x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
                "yaw": float(yaw), "cam": cam_params(rng)})
f = ROOT / "data" / "samples_entr.json"
json.dump(out, open(f, "w"))
print("wrote", len(out), "to", f)
