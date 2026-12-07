"""Make continuous test drives through the maze (for evaluating the tracker on frame sequences).

Each drive starts at a random maze point and follows the route toward a destination, one frame every
STEP studs, camera behind the car like the default Roblox vehicle camera.
  python tools/make_drives.py 20 out=data/drives.json
Sample ids are drive*1000 + frame.
"""
import json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.router import Router  # noqa: E402
from lt2nav.sampling import coverage_nodes  # noqa: E402
from lt2nav.world import DESTINATIONS, ROOT  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
STEP = 4.0       # studs between frames (~7 fps at ~28 studs/s)
FRAMES = 120     # ~480 studs per drive
rng = np.random.default_rng(123)
router = Router()
g, nodes = coverage_nodes(min_clear=6.0)
P = np.array([g.pos(i) for i in nodes])
nodes = nodes[P[:, 1] < -70]  # start underground
vehicles = ["Pickup1", "UtilityTruck", "UtilityTruck2", "ATV"]
samples, meta = [], []
d = 0
while d < N:
    start = g.pos(nodes[rng.integers(len(nodes))])
    door = int(rng.choice([0, 1, 2, 3, 4, 6, 7]))
    dest = list(DESTINATIONS)[rng.integers(2)]
    route = router.route(start, door, dest)
    if route is None:
        continue
    seg = np.linalg.norm(np.diff(route, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < STEP * FRAMES * 0.6:
        continue
    ts = np.arange(0, min(s[-1], STEP * FRAMES), STEP)
    pts = np.stack([np.interp(ts, s, route[:, k]) for k in range(3)], 1)
    ahead = np.stack([np.interp(np.minimum(ts + 8, s[-1]), s, route[:, k]) for k in range(3)], 1)
    v = ahead - pts
    yaw_car = np.arctan2(-v[:, 0], -v[:, 2])
    # the Roblox follow camera lags the car's heading a little
    yaw_cam = np.copy(yaw_car)
    for i in range(1, len(yaw_cam)):
        dy = math.atan2(math.sin(yaw_car[i] - yaw_cam[i - 1]), math.cos(yaw_car[i] - yaw_cam[i - 1]))
        yaw_cam[i] = yaw_cam[i - 1] + 0.5 * dy
    veh = vehicles[d % 4]
    pitch, dist, fh = rng.uniform(-0.45, -0.15), rng.uniform(12, 22), rng.uniform(4.0, 6.0)
    for i, (p, yc, yk) in enumerate(zip(pts, yaw_cam, yaw_car)):
        orbit = math.atan2(math.sin(yc - yk), math.cos(yc - yk)) + rng.normal(0, 0.03)
        samples.append({"id": d * 1000 + i, "kind": "pos", "x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
                        "yaw": float(yk), "cam": {"first": False, "orbit": float(orbit), "pitch": float(pitch + rng.normal(0, 0.01)),
                                                  "dist": float(dist), "focus_h": float(fh), "vehicle": veh, "clock": 0.0, "lamps": True}})
    meta.append({"drive": d, "door": door, "dest": dest, "frames": len(pts), "vehicle": veh})
    d += 1
out = ROOT / "data" / "drives.json"
json.dump(samples, open(out, "w"))
json.dump(meta, open(ROOT / "data" / "drives_meta.json", "w"), indent=1)
print(len(samples), "frames in", N, "drives ->", out)
