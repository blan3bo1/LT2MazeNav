"""Evaluate the layout-matching GridTracker on the continuous test drives (data/drives).

  python tools/eval_drives2.py --model models/bev.pt [--beta 0.15] [--alpha 0.3] [--recompute]
Reports error over all frames, and error/coverage for frames where the tracker is confident.
"""
import argparse, json, math, sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.camera import cf_to_Rt, yaw_pitch_from_R  # noqa: E402
from lt2nav.model import PoseNet, preprocess_bgr, yaw_from_bins  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/bev.pt")
ap.add_argument("--device", default="cpu")
ap.add_argument("--recompute", action="store_true")
ap.add_argument("--beta", type=float, default=0.035)
ap.add_argument("--alpha", type=float, default=0.6)
ap.add_argument("--conf", type=float, default=0.5)
ap.add_argument("--eps", type=float, default=0.002)
ap.add_argument("--drives", type=int, default=20)
ap.add_argument("--dt", type=float, default=4.0 / 28.0)
a = ap.parse_args()

root = Path("data/drives")
rows = sorted([json.loads(l) for l in open(root / "labels.jsonl")], key=lambda r: r["id"])
cache = root / f"_pred2_{Path(a.model).stem}.npz"
if cache.exists() and not a.recompute:
    z = dict(np.load(cache))
else:
    torch.set_num_threads(6)
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    m = PoseNet(ck["n_cells"], pretrained=False, arch=ck["arch"]); m.load_state_dict(ck["model"]); m.eval().to(a.device)
    out = defaultdict(list)
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            x = torch.cat([preprocess_bgr(cv2.imread(str(root / f"{r['id']:06d}.jpg"))) for r in rows[i:i + 32]]).to(a.device)
            o = m(x)
            out["cell"].append(F.softmax(o["cell"], -1).cpu().numpy().astype(np.float32))
            out["yaw"].append(np.array([yaw_from_bins(p) for p in F.softmax(o["yaw"], -1).cpu().numpy()]))
            out["pitch"].append(o["pitch"].cpu().numpy()); out["height"].append(o["height"].cpu().numpy() * 10)
            out["inside"].append(torch.sigmoid(o["inside"]).cpu().numpy()); out["bev"].append(o["bev"].cpu().numpy())
            print(f"\r{min(i + 32, len(rows))}/{len(rows)}", end="", flush=True)
    print()
    z = {k: np.concatenate(v) for k, v in out.items()}
    np.savez_compressed(cache, **z)

from lt2nav.bev import FloorMap  # noqa: E402
from lt2nav.bevmatch import LayoutMatcher, GridTracker  # noqa: E402
from lt2nav.router import Router  # noqa: E402
from lt2nav.gate import GuidanceGate  # noqa: E402
fm = FloorMap()
router = Router()
gate = GuidanceGate(router)
shown_ok, shown_n = [], []
meta = {m_["drive"]: m_ for m_ in json.load(open("data/drives_meta.json"))}


def guide_dir(cam_pos, yaw, floor_y, door, dest, ahead=30.0):
    """Direction (xz unit) of the route over the next `ahead` studs, starting 12 studs in front of the camera."""
    f = np.array([-math.sin(yaw), 0, -math.cos(yaw)])
    st = np.array(cam_pos, float) + f * 12.0
    st[1] = floor_y
    rt = router.route(st, door, dest, max_len=ahead + 10)
    if rt is None or len(rt) < 2:
        return None
    seg = np.linalg.norm(np.diff(rt, axis=0), axis=1); s_ = np.concatenate([[0], np.cumsum(seg)])
    j = min(int(np.searchsorted(s_, ahead)), len(rt) - 1)
    v = (rt[j] - rt[0])[[0, 2]]
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None
tr = GridTracker(LayoutMatcher(), beta=a.beta, cell_alpha=a.alpha, eps=a.eps)
drives = defaultdict(list)
for i, r in enumerate(rows):
    drives[r["id"] // 1000].append(i)

bev_acc, allerr, conf_err, conf_flag, yaw_err, gerr, gconf, gcons = [], [], [], [], [], [], [], []
lines = []
for d in sorted(drives)[: a.drives]:
    tr.reset(); gate.reset(); e = []; c = []
    for k, i in enumerate(drives[d]):
        r = rows[i]; R, t = cf_to_Rt(r["cam"]); gy, _ = yaw_pitch_from_R(R)
        lab = fm.local_label(t[0], t[2], gy, r["car"][1])
        bev_acc.append(((z["bev"][i] > 0) == (lab > 0)).mean())
        tr.update(z["cell"][i], z["yaw"][i], z["pitch"][i], z["height"][i], z["inside"][i], z["bev"][i], k * a.dt)
        err = math.hypot(tr.pos[0] - t[0], tr.pos[2] - t[2])
        e.append(err); c.append(tr.confidence >= a.conf)
        if k % 2 == 0:
            mt = meta[d]
            g_true = guide_dir(t, gy, r["car"][1], mt["door"], mt["dest"])
            g_est = guide_dir(tr.pos, tr.yaw, tr.floor, mt["door"], mt["dest"])
            agree = 0.0; tot = 0.0
            for (mx, mz, mf, w) in tr.modes():
                g = guide_dir(np.array([mx, mf + tr.height, mz]), tr.yaw, mf, mt["door"], mt["dest"])
                tot += w
                if g is not None and g_est is not None and g @ g_est > math.cos(math.radians(30)):
                    agree += w
            cons = agree / max(tot, 1e-9)
            ok_show = c[-1] and k >= 3 and gate.check(tr, mt["door"], mt["dest"])[0]
            if g_true is not None:
                ang = 180.0 if g_est is None else math.degrees(math.acos(float(np.clip(g_true @ g_est, -1, 1))))
                gerr.append(ang); gconf.append(c[-1]); gcons.append(cons); shown_n.append(ok_show)
        yaw_err.append(abs(math.degrees(math.atan2(math.sin(tr.yaw - gy), math.cos(tr.yaw - gy)))))
    e, c = np.array(e), np.array(c)
    allerr += list(e); conf_flag += list(c); conf_err += list(e[c])
    lines.append(f"{d:3d}  all-median {np.median(e):6.0f}  <24 {np.mean(e < 24):4.0%}  confident {c.mean():4.0%}"
                 f"  conf-median {np.median(e[c]) if c.any() else float('nan'):5.0f}  conf<24 {np.mean(e[c] < 24) if c.any() else float('nan'):4.0%}"
                 f"   trace " + " ".join(f"{v:.0f}{'*' if cc else ''}" for v, cc in zip(e[::10], c[::10])))
print("\n".join(lines))
allerr, conf_flag, conf_err = np.array(allerr), np.array(conf_flag), np.array(conf_err)
print(f"layout accuracy {np.mean(bev_acc):.1%}; heading median {np.median(yaw_err):.1f} deg")
print(f"ALL frames: median {np.median(allerr):.0f} studs, <24: {np.mean(allerr < 24):.0%}")
gerr, gconf = np.array(gerr), np.array(gconf, bool)
print(f"GUIDANCE (route direction over next 30 studs vs truth): all frames <30deg {np.mean(gerr < 30):.0%}, "
      f"confident frames <30deg {np.mean(gerr[gconf] < 30):.0%} (median {np.median(gerr[gconf]):.0f} deg)")
gcons = np.array(gcons); shown_n = np.array(shown_n, bool)
print(f"ENGINE GATE (confidence + consensus + jump hold): arrows shown on {shown_n.mean():.0%} of frames; "
      f"correct (<30deg) {np.mean(gerr[shown_n] < 30):.0%}; badly wrong (>60deg) {np.mean(gerr[shown_n] > 60):.1%}")
for th in (0.6, 0.75, 0.9):
    sel = gcons >= th
    print(f"  consensus>={th}: shown on {sel.mean():.0%} of frames, correct (<30deg) {np.mean(gerr[sel] < 30):.0%}, median {np.median(gerr[sel]):.0f} deg")
print(f"CONFIDENT (>= {a.conf}): {conf_flag.mean():.0%} of frames, median {np.median(conf_err) if len(conf_err) else float('nan'):.0f}, "
      f"<24: {np.mean(conf_err < 24) if len(conf_err) else float('nan'):.0%}")
