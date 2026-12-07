"""Does model-based alignment pull a perturbed camera pose back to the truth? Uses the rendered test drives.

  python tools/eval_align.py [--n 150] [--pos 3] [--yaw 4]

Reports route-registration error (px in 960x540, route-like points 8-60 studs ahead on the floor) before and after
alignment, for random pose errors of the size the tracker makes.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.camera import cf_to_Rt, yaw_pitch_from_R, R_from_yaw_pitch, project, CANON_VFOV  # noqa
from lt2nav.align import Aligner  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--pos", type=float, default=3.0)
ap.add_argument("--yaw", type=float, default=4.0)
ap.add_argument("--pitch", type=float, default=2.0)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--free", default="11111", help="which of yaw,pitch,x,y,z to optimise")
ap.add_argument("--nosearch", action="store_true")
a = ap.parse_args()
rows = sorted([json.loads(l) for l in open("data/drives/labels.jsonl")], key=lambda r: r["id"])
info = np.load("data/drives/_informative.npy")
rng = np.random.default_rng(a.seed)
idx = rng.choice(np.flatnonzero(info), a.n, replace=False)
al = Aligner()
W, H = 960, 540


def reg(yaw, pitch, cam, Rg, tg, car):
    # floor points ahead of the car along the true camera heading, 8-60 studs: what the route arrows sit on
    gy, _ = yaw_pitch_from_R(Rg)
    fwd = np.array([-math.sin(gy), 0, -math.cos(gy)]); right = np.array([math.cos(gy), 0, -math.sin(gy)])
    pts = np.array([np.array(car) + fwd * s + right * l for s in (8, 15, 25, 40, 60) for l in (-3, 0, 3)])
    ue, de = project(pts, R_from_yaw_pitch(yaw, pitch), cam, W, H, CANON_VFOV)
    ug, dg = project(pts, Rg, tg, W, H, CANON_VFOV)
    ok = (de > 1) & (dg > 1)
    return float(np.median(np.linalg.norm(ue[ok] - ug[ok], axis=1))) if ok.any() else np.nan


before, after, times, inl = [], [], [], []
comp = {"before": [], "after": []}
def comps(yaw, pitch, cam, gy, gp, tg):
    fwd = np.array([-math.sin(gy), 0, -math.cos(gy)]); right = np.array([math.cos(gy), 0, -math.sin(gy)])
    d = cam - tg
    return [abs(math.degrees((yaw - gy + math.pi) % (2 * math.pi) - math.pi)), abs(d @ right), abs(d @ fwd), abs(d[1]),
            abs(math.degrees(pitch - gp))]
for i in idx:
    r = rows[i]
    img = cv2.imread(f"data/drives/{r['id']:06d}.jpg")
    Rg, tg = cf_to_Rt(r["cam"]); gy, gp = yaw_pitch_from_R(Rg)
    car = [r["car"][0], r["car"][1] - 1.5, r["car"][2]]
    y0 = gy + math.radians(rng.normal(0, a.yaw)); p0 = gp + math.radians(rng.normal(0, a.pitch))
    c0 = tg + np.array([rng.normal(0, a.pos), rng.normal(0, a.pos / 3), rng.normal(0, a.pos)])
    t0 = time.time()
    y1, p1, c1, inf = al.align(img, y0, p0, c0, free=[c == "1" for c in a.free], search=not a.nosearch)
    times.append(time.time() - t0)
    before.append(reg(y0, p0, c0, Rg, tg, car)); after.append(reg(y1, p1, c1, Rg, tg, car))
    inl.append(inf.get("inliers", np.nan))
    comp["before"].append(comps(y0, p0, c0, gy, gp, tg)); comp["after"].append(comps(y1, p1, c1, gy, gp, tg))
b, f = np.array(before), np.array(after)
print(f"n={len(b)} perturb pos {a.pos} yaw {a.yaw} pitch {a.pitch}")
print(f"registration before: median {np.nanmedian(b):.0f}px p75 {np.nanpercentile(b, 75):.0f} p90 {np.nanpercentile(b, 90):.0f}")
print(f"registration after : median {np.nanmedian(f):.0f}px p75 {np.nanpercentile(f, 75):.0f} p90 {np.nanpercentile(f, 90):.0f}")
print(f"improved {np.mean(f < b):.0%}, worse by >10px {np.mean(f > b + 10):.0%}, time {np.median(times) * 1000:.0f} ms")
for k in ("before", "after"):
    m = np.median(np.array(comp[k]), 0)
    print(f"{k:6s} median |err|: yaw {m[0]:.1f} deg  lateral {m[1]:.2f}  along {m[2]:.2f}  height {m[3]:.2f}  pitch {m[4]:.1f} deg")
