"""Evaluate single-frame predictions + the PoseTracker on continuous test drives (data/drives).

  python tools/eval_drives.py [--model models/posenet.pt] [--device cpu] [--recompute]
Model outputs are cached in data/drives/_pred_<model>.npz so tracker settings can be iterated quickly.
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
from lt2nav.cells import load_cells  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/posenet.pt")
ap.add_argument("--device", default="cpu")
ap.add_argument("--recompute", action="store_true")
ap.add_argument("--dt", type=float, default=4.0 / 28.0, help="seconds between frames (4 studs at 28 studs/s)")
a = ap.parse_args()

root = Path("data/drives")
rows = [json.loads(l) for l in open(root / "labels.jsonl")]
rows.sort(key=lambda r: r["id"])
key, C = load_cells()
cache = root / f"_pred_{Path(a.model).stem}.npz"
if cache.exists() and not a.recompute:
    z = np.load(cache)
    cellp, yaw, pitch, height, inside = z["cell"], z["yaw"], z["pitch"], z["height"], z["inside"]
else:
    torch.set_num_threads(8)
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    m = PoseNet(ck["n_cells"], pretrained=False, arch=ck["arch"]); m.load_state_dict(ck["model"]); m.eval().to(a.device)
    cellp, yaw, pitch, height, inside = [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            x = torch.cat([preprocess_bgr(cv2.imread(str(root / f"{r['id']:06d}.jpg"))) for r in rows[i:i + 32]]).to(a.device)
            o = m(x)
            cellp.append(F.softmax(o["cell"], -1).cpu().numpy().astype(np.float32))
            for yb in F.softmax(o["yaw"], -1).cpu().numpy():
                yaw.append(yaw_from_bins(yb))
            pitch += o["pitch"].cpu().tolist(); height += (o["height"] * 10).cpu().tolist()
            inside += torch.sigmoid(o["inside"]).cpu().tolist()
            print(f"\r{i + 32}/{len(rows)}", end="", flush=True)
    print()
    cellp = np.concatenate(cellp); yaw, pitch, height, inside = map(np.array, (yaw, pitch, height, inside))
    np.savez_compressed(cache, cell=cellp, yaw=yaw, pitch=pitch, height=height, inside=inside)

from lt2nav.router import Router  # noqa: E402
from lt2nav.tracker import PoseTracker  # noqa: E402
router = Router()
tracker = PoseTracker(router)

drives = defaultdict(list)
for i, r in enumerate(rows):
    drives[r["id"] // 1000].append(i)

def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi

single_err, trk_err, yaw_err, lock_frames, final = [], [], [], [], []
per_drive = []
for d, idx in sorted(drives.items()):
    tracker.reset()
    errs = []
    for k, i in enumerate(idx):
        r = rows[i]
        R, t = cf_to_Rt(r["cam"]); gy, _ = yaw_pitch_from_R(R)
        tracker.update(cellp[i], yaw[i], pitch[i], height[i], inside[i], t=k * a.dt)
        e_s = np.linalg.norm(C[cellp[i].argmax()] - t[[0, 2]])
        e_t = np.linalg.norm(tracker.pos[[0, 2]] - t[[0, 2]])
        single_err.append(e_s); errs.append(e_t)
        yaw_err.append(abs(math.degrees(wrap(tracker.yaw - gy))))
    errs = np.array(errs)
    trk_err += list(errs)
    # lock = first frame after which error stays < 24 studs for the rest of the drive (allowing 5% blips)
    ok = errs < 24
    lock = next((k for k in range(len(ok)) if ok[k:].mean() > 0.95), None)
    lock_frames.append(lock)
    per_drive.append((d, len(idx), lock, float(np.median(errs[len(errs) // 2:])), float(ok.mean())))

print(f"single-frame argmax error: median {np.median(single_err):.0f} studs, <24: {np.mean(np.array(single_err) < 24):.0%}")
te = np.array(trk_err)
print(f"tracker error: median {np.median(te):.0f} studs, <24: {np.mean(te < 24):.0%}; heading error median {np.median(yaw_err):.1f} deg")
print("drive  frames  lock@frame(~studs)  2nd-half median err  frac<24")
for d, n, lock, med, fr in per_drive:
    print(f"{d:5d} {n:7d}  {str(lock) + (f' ({lock * 4} studs)' if lock is not None else ''):18s}  {med:8.0f}            {fr:.0%}")
locked = [l for l in lock_frames if l is not None]
print(f"locked in {len(locked)}/{len(lock_frames)} drives; median lock after {np.median(locked) * 4 if locked else float('nan'):.0f} studs of driving")
