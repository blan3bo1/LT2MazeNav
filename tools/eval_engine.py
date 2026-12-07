"""What the player sees: run the whole NavEngine over the rendered test drives (cached network outputs) and measure
how well the drawn route sits in the world.

  python tools/eval_engine.py [--raw]       (--raw: no pose smoothing and no route anchoring, for comparison)

registration  pixel distance (960x540 view) between where route points 8-60 studs ahead are drawn and where a
              perfect camera pose would draw the same world points
jitter        frame-to-frame change of that offset for a point 25 studs ahead (what reads as "arrows moving")
correct       drawn route's direction over the next 30 studs within 30 deg of the true route direction
"""
import argparse, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.camera import cf_to_Rt, yaw_pitch_from_R, project, CANON_VFOV  # noqa: E402
from lt2nav.engine import NavEngine  # noqa: E402
from lt2nav.gate import route_direction  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/bev.pt")
ap.add_argument("--raw", action="store_true")
ap.add_argument("--novo", action="store_true", help="draw with the smoothed tracker pose (no visual odometry)")
ap.add_argument("--nobevref", action="store_true")
ap.add_argument("--nomotion", action="store_true", help="one-euro pose smoothing instead of the motion filter")
ap.add_argument("--mf", action="append", default=[], help="MotionFilter attribute, e.g. --mf sd_yaw=0.05")
ap.add_argument("--trk", action="append", default=[], help="GraphTracker attribute, e.g. --trk kappa=6")
ap.add_argument("--ref", action="append", default=[], help="BevRefiner attribute, e.g. --ref sd_pos=2")
ap.add_argument("--align", default="", help="model-based alignment of the drawn pose; free params e.g. 11111")
ap.add_argument("--oracle", default="", help="comma list of yaw,pitch,pos,height to take from ground truth")
ap.add_argument("--set", action="append", default=[], help="VisualOdometry attribute, e.g. --set tau_pos=1.5")
ap.add_argument("--cut", type=float, default=1.0, help="multiply every smoother min_cutoff (less smoothing > 1)")
ap.add_argument("--drives", type=int, default=20)
ap.add_argument("--dt", type=float, default=4.0 / 28.0)
a = ap.parse_args()

root = Path("data/drives")
rows = sorted([json.loads(l) for l in open(root / "labels.jsonl")], key=lambda r: r["id"])
z = dict(np.load(root / f"_pred2_{Path(a.model).stem}.npz"))
meta = {m_["drive"]: m_ for m_ in json.load(open("data/drives_meta.json"))}
W, H = 960, 540
dummy = np.zeros((H, W, 3), np.uint8)
eng = NavEngine(a.model, device="cpu", use_vo=not a.novo and not a.align, use_align=bool(a.align), use_bevref=not a.nobevref,
                use_motion=not a.nomotion)
for kv in a.trk:
    k_, v_ = kv.split("=")
    setattr(eng.tracker, k_, type(getattr(eng.tracker, k_))(float(v_)))
for kv in a.ref:
    k_, v_ = kv.split("=")
    setattr(eng.refiner, k_, float(v_))
if a.align:
    eng.align_free = tuple(c == "1" for c in a.align)
for kv in a.set:
    k_, v_ = kv.split("=")
    setattr(eng.vo, k_, float(v_))
cur = {}
info = np.load(root / "_informative.npy")
eng.frame_informative = lambda canon: bool(info[cur["i"]])
eng.evidence_weight = lambda canon, t: 1.0      # drive frames are 0.14 s apart and never identical
eng.infer = lambda canon: (z["cell"][cur["i"]], float(z["yaw"][cur["i"]]), float(z["pitch"][cur["i"]]),
                           float(z["height"][cur["i"]]), float(z["inside"][cur["i"]]), z["bev"][cur["i"]])
for kv in a.mf:
    k_, v_ = kv.split("=")
    setattr(eng.smoother, k_, float(v_))
for f in (eng.smoother.yaw, eng.smoother.pitch, eng.smoother.height, eng.smoother.x, eng.smoother.z, eng.smoother.floor):
    if hasattr(f, "min_cutoff"):
        f.min_cutoff *= a.cut
if a.raw:
    for f in (eng.smoother.yaw, eng.smoother.pitch, eng.smoother.height, eng.smoother.x, eng.smoother.z, eng.smoother.floor):
        f.min_cutoff = 1e6
    eng.anchor.off_route = -1.0          # re-plan every frame

drives = defaultdict(list)
for i, r in enumerate(rows):
    drives[r["id"] // 1000].append(i)

reg, jit, correct, shown, replans, relocs, jumps = [], [], [], [], 0, 0, 0
poserr, yawerr = [], []
along, lat, herr = [], [], []
for d in sorted(drives)[: a.drives]:
    mt = meta[d]
    eng.door_override = mt["door"]
    eng.set_destination(mt["dest"])
    eng.reset_tracking()
    eng.anchor.replans = 0
    prev_off, prev_drawn = None, None
    for k, i in enumerate(drives[d]):
        cur["i"] = i
        r = rows[i]; Rg, tg = cf_to_Rt(r["cam"]); gy, _ = yaw_pitch_from_R(Rg)
        frame = dummy if (eng.vo is None and eng.aligner is None) else cv2.imread(f"data/drives/{r['id']:06d}.jpg")
        st = eng.step(frame, t=k * a.dt)
        relocs += bool(getattr(eng.tracker, "relocalized", False))
        g_true = route_direction(eng.router, tg, gy, r["car"][1], mt["door"], mt["dest"]) if info[i] else None
        if g_true is None:
            prev_off = None
            continue
        shown.append(st["render"] is not None)
        if st["render"] is None:
            prev_off, prev_drawn = None, None
            continue
        route = st["route"]
        seg = np.linalg.norm(np.diff(route, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
        j30 = min(int(np.searchsorted(s, 30.0)), len(route) - 1)
        v = (route[j30] - route[0])[[0, 2]]
        v = v / max(np.linalg.norm(v), 1e-6)
        correct.append(math.degrees(math.acos(float(np.clip(v @ g_true, -1, 1)))) < 30)
        p = dict(eng.draw_predict(k * a.dt))
        orc = a.oracle.split(",")
        gyw, gpt = yaw_pitch_from_R(Rg)
        if "yaw" in orc: p["yaw"] = gyw
        if "pitch" in orc: p["pitch"] = gpt
        if "pos" in orc: p["x"], p["z"] = tg[0], tg[2]
        if "height" in orc: p["height"] = tg[1] - p["floor"]
        from lt2nav.camera import R_from_yaw_pitch
        Re = R_from_yaw_pitch(p["yaw"], p["pitch"]); te = np.array([p["x"], p["floor"] + p["height"], p["z"]])
        sel = (s >= 8) & (s <= 60)
        if sel.sum() >= 2:
            pts = route[sel] + [0, 0.35, 0]
            ue, de = project(pts, Re, te, W, H, CANON_VFOV)
            ug, dg = project(pts, Rg, tg, W, H, CANON_VFOV)
            ok = (de > 1) & (dg > 1)
            if ok.any():
                reg.append(float(np.median(np.linalg.norm(ue[ok] - ug[ok], axis=1))))
                poserr.append(float(np.linalg.norm((te - tg)[[0, 2]])))
                fw_ = np.array([-math.sin(gy), -math.cos(gy)]); rt_ = np.array([math.cos(gy), -math.sin(gy)])
                dv_ = (te - tg)[[0, 2]]
                along.append(float(dv_ @ fw_)); lat.append(float(dv_ @ rt_)); herr.append(float(te[1] - tg[1]))
                yawerr.append(abs(math.degrees((p["yaw"] - gy + math.pi) % (2 * math.pi) - math.pi)))
        j25 = min(int(np.searchsorted(s, 25.0)), len(route) - 1)
        q = route[j25:j25 + 1] + [0, 0.35, 0]
        ue, de = project(q, Re, te, W, H, CANON_VFOV); ug, dg = project(q, Rg, tg, W, H, CANON_VFOV)
        off = (ue - ug)[0] if de[0] > 1 and dg[0] > 1 else None
        if off is not None and prev_off is not None:
            jit.append(float(np.linalg.norm(off - prev_off)))
        prev_off = off
        if prev_drawn is not None and np.linalg.norm((te - prev_drawn[0])[[0, 2]]) > 1.5 * 70 * a.dt * (k - prev_drawn[1]):
            jumps += 1
        prev_drawn = (te, k)
    replans += eng.anchor.replans
reg, jit = np.array(reg), np.array(jit)
print(f"[{'raw' if a.raw else 'stabilized cut x%g' % a.cut}{' +VO' if eng.vo is not None else ''}{' +align ' + a.align if a.align else ''}{'' if a.nobevref else ' +bevref ' + str(a.ref)} {a.trk} {a.set} oracle={a.oracle}] arrows shown {np.mean(shown):.0%} of frames, route correct {np.mean(correct):.1%}")
print(f"  registration error median {np.median(reg):.0f}px  p75 {np.percentile(reg, 75):.0f}px  p90 {np.percentile(reg, 90):.0f}px")
print(f"  jitter (25 studs ahead) median {np.median(jit):.1f}px  p90 {np.percentile(jit, 90):.1f}px  >40px {np.mean(jit > 40):.1%}")
print(f"  drawn-pose jumps {jumps}, relocalizations {relocs}, route re-plans {replans}")
pe, ye, rg = np.array(poserr), np.array(yawerr), np.array(reg[: len(poserr)])
print(f"  drawn camera error: position median {np.median(pe):.1f} studs (p90 {np.percentile(pe, 90):.1f}), yaw median {np.median(ye):.1f} deg (p90 {np.percentile(ye, 90):.1f})")
big = rg > 100
print(f"  frames with registration >100px: {big.mean():.1%}; of those, position error >8 studs: {np.mean(pe[big] > 8):.0%}, yaw error >10 deg: {np.mean(ye[big] > 10):.0%}")
al, la, he = np.array(along), np.array(lat), np.array(herr)
print(f"  along-track error mean {al.mean():+.1f} median {np.median(al):+.1f} (|.| median {np.median(np.abs(al)):.1f}); lateral mean {la.mean():+.1f} (|.| median {np.median(np.abs(la)):.1f}); height mean {he.mean():+.1f} (|.| median {np.median(np.abs(he)):.1f})")
