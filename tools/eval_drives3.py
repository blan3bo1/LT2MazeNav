"""Compare trackers on the rendered test drives: accuracy, jumps ("teleports") and guidance stability.

  python tools/eval_drives3.py --tracker graph [--beta 0.035 --alpha 0.6 --kappa 3 --iso 0.2]
Uses the prediction cache written by eval_drives2.py (data/drives/_pred2_<model>.npz).
"""
import argparse, json, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.camera import cf_to_Rt, yaw_pitch_from_R  # noqa: E402
from lt2nav.router import Router  # noqa: E402
from lt2nav.gate import GuidanceGate, route_direction  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/bev.pt")
ap.add_argument("--tracker", default="graph")
ap.add_argument("--beta", type=float, default=0.035)
ap.add_argument("--alpha", type=float, default=0.6)
ap.add_argument("--kappa", type=float, default=3.0)
ap.add_argument("--iso", type=float, default=0.2)
ap.add_argument("--eps", type=float, default=1e-4)
ap.add_argument("--conf", type=float, default=0.5)
ap.add_argument("--drives", type=int, default=20)
ap.add_argument("--dt", type=float, default=4.0 / 28.0)
a = ap.parse_args()

root = Path("data/drives")
rows = sorted([json.loads(l) for l in open(root / "labels.jsonl")], key=lambda r: r["id"])
z = dict(np.load(root / f"_pred2_{Path(a.model).stem}.npz"))
meta = {m_["drive"]: m_ for m_ in json.load(open("data/drives_meta.json"))}
router = Router()
gate = GuidanceGate(router)
if a.tracker == "graph":
    from lt2nav.graphtrack import GraphTracker
    tr = GraphTracker(beta=a.beta, cell_alpha=a.alpha, kappa=a.kappa, iso=a.iso, eps=a.eps)
else:
    from lt2nav.bevmatch import GridTracker, LayoutMatcher
    tr = GridTracker(LayoutMatcher(), beta=a.beta, cell_alpha=a.alpha, eps=0.002)

info = np.load(root / "_informative.npy")
drives = defaultdict(list)
for i, r in enumerate(rows):
    drives[r["id"] // 1000].append(i)

err, jumps, relocs, shown, gerr, gdelta, fits, tt = [], 0, 0, [], [], [], [], []
lines = []
for d in sorted(drives)[: a.drives]:
    mt = meta[d]
    if a.tracker == "graph":
        tr.set_blocked(np.concatenate([v for k, v in router.block_nodes.items() if k != mt["door"]]))
    tr.reset(); gate.reset()
    prev, prev_g, e = None, None, []
    for k, i in enumerate(drives[d]):
        r = rows[i]; R, t = cf_to_Rt(r["cam"]); gy, _ = yaw_pitch_from_R(R)
        t0 = time.time()
        if a.tracker == "graph":
            tr.update(z["cell"][i], z["yaw"][i], z["pitch"][i], z["height"][i], z["inside"][i], z["bev"][i], k * a.dt, informative=bool(info[i]))
        else:
            tr.update(z["cell"][i], z["yaw"][i], z["pitch"][i], z["height"][i], z["inside"][i], z["bev"][i], k * a.dt)
        tt.append(time.time() - t0)
        if hasattr(tr, "fit"):
            fits.append(tr.fit)
        rel = getattr(tr, "relocalized", False)
        relocs += rel
        if info[i]:
            e.append(math.hypot(tr.pos[0] - t[0], tr.pos[2] - t[2]))
        if prev is not None and k > 3 and not rel and np.linalg.norm((tr.pos - prev)[[0, 2]]) > max(2.5 * 45 * a.dt, 20):
            jumps += 1
        prev = tr.pos.copy()
        ok = tr.confidence >= a.conf and k >= 3 and gate.check(tr, mt["door"], mt["dest"])[0]
        g_true = route_direction(router, t, gy, r["car"][1], mt["door"], mt["dest"]) if info[i] else None
        g_est = route_direction(router, tr.pos, tr.yaw, tr.floor, mt["door"], mt["dest"]) if ok else None
        if g_true is not None:
            shown.append(ok)
            if ok:
                gerr.append(180.0 if g_est is None else math.degrees(math.acos(float(np.clip(g_true @ g_est, -1, 1)))))
        if ok and g_est is not None and prev_g is not None:
            gdelta.append(math.degrees(math.acos(float(np.clip(prev_g @ g_est, -1, 1)))))
        prev_g = g_est if ok else None
    e = np.array(e); err += list(e)
    lines.append(f"{d:3d} median {np.median(e):5.0f}  <24 {np.mean(e < 24):4.0%}   trace " + " ".join(f"{v:.0f}" for v in e[::10]))
print("\n".join(lines))
err, gerr, gdelta = np.array(err), np.array(gerr), np.array(gdelta)
print(f"[{a.tracker}] position median {np.median(err):.0f} studs, <24: {np.mean(err < 24):.0%}, <12: {np.mean(err < 12):.0%}")
print(f"  impossible jumps: {jumps}  relocalizations: {relocs}  update {np.mean(tt)*1000:.0f} ms")
print(f"  arrows shown {np.mean(shown):.0%}; correct(<30) {np.mean(gerr < 30):.0%}; badly wrong(>60) {np.mean(gerr > 60):.1%}")
print(f"  guidance jitter frame-to-frame: median {np.median(gdelta):.1f} deg, p90 {np.percentile(gdelta, 90):.1f}, >30deg {np.mean(gdelta > 30):.1%}")
if fits:
    f = np.array(fits); print("  fit percentiles 1/5/25/50:", np.percentile(f, [1, 5, 25, 50]).round(4))
