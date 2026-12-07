"""Draw the AR route on rendered training frames using their ground-truth camera pose.

Checks projection, routing and line-of-sight independently of the pose model.
  python tools/demo_gt.py --renders data/renders_v3 --dest fineart --door 0 --n 12
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.camera import cf_to_Rt, CANON_VFOV  # noqa: E402
from lt2nav.router import Router  # noqa: E402
from lt2nav.ar import build_shapes, LineOfSight  # noqa: E402
from lt2nav.world import occupancy, DESTINATIONS  # noqa: E402
from lt2nav.engine import draw_cv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--renders", default="data/renders_v3")
ap.add_argument("--dest", default="fineart")
ap.add_argument("--door", type=int, default=0)
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="out/demo_gt.jpg")
a = ap.parse_args()

rows = [json.loads(l) for l in open(Path(a.renders) / "labels.jsonl")]
rows = [r for r in rows if r.get("cave") and not r.get("first")]
rng = np.random.default_rng(a.seed)
rows = [rows[i] for i in rng.choice(len(rows), min(a.n, len(rows)), replace=False)]
router = Router()
los = LineOfSight(occupancy(a.door))
tiles = []
SC = 2  # draw at 960x540
for r in rows:
    img = cv2.imread(str(Path(a.renders) / f"{r['id']:06d}.jpg"))
    img = cv2.resize(img, None, fx=SC, fy=SC, interpolation=cv2.INTER_CUBIC)
    # brighten for viewing only
    img = cv2.convertScaleAbs(img, alpha=2.2, beta=10)
    R, t = cf_to_Rt(r["cam"])
    car = np.array(r["car"][:3], float)
    route = router.route(car, a.door, a.dest, max_len=400)
    H, W = img.shape[:2]
    st = {"shapes": build_shapes(route, R, t, W, H, los=los, vfov=CANON_VFOV) if route is not None else [],
          "pin": None, "status": "" if route is not None else "no route",
          "dest_label": DESTINATIONS[a.dest]["label"], "door": a.door,
          "remaining": router.remaining(car, a.door, a.dest) if route is not None else None}
    tiles.append(cv2.resize(draw_cv(img, st), (480, 270), interpolation=cv2.INTER_AREA))
while len(tiles) % 3:
    tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(a.out, grid)
print("wrote", a.out)
