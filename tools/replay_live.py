"""Replay a recorded live session (overlay --debug with LT2_SAVE_EVERY=1) through the NavEngine.

  python tools/replay_live.py logs/run2 [--from N --to M] [--verbose]

Frames are logs/<run>/frames/<capture time in ms>.jpg. Reports position jumps (the tracker teleporting), how often
arrows were shown, and "no route" frames, the symptoms seen in game. The network outputs are cached per run.
"""
import argparse, glob, json, math, os, sys
from pathlib import Path
import numpy as np, cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.engine import NavEngine, to_canonical  # noqa: E402
from lt2nav.imgops import resize_area  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--dest", default=None)
ap.add_argument("--model", default="models/bev.pt")
ap.add_argument("--door", type=int, default=5)
ap.add_argument("--from", dest="i0", type=int, default=0)
ap.add_argument("--to", dest="i1", type=int, default=10 ** 9)
ap.add_argument("--verbose", action="store_true")
ap.add_argument("--nokeys", action="store_true")
ap.add_argument("--mf", action="append", default=[], help="MotionFilter attribute, e.g. --mf gain=1.0")
ap.add_argument("--still", type=float, default=None, help="override the engine's unchanged-picture threshold")
ap.add_argument("--set", action="append", default=[], help="tracker attribute override, e.g. --set eps=1e-5")
a = ap.parse_args()

run = Path(a.run)
files = sorted(glob.glob(str(run / "frames" / "*.jpg")) + glob.glob(str(run / "frames" / "*.png")), key=lambda f: int(Path(f).stem))
ts = np.array([int(Path(f).stem) / 1000.0 for f in files])
eng = NavEngine(Path(a.model), device="cpu", door_override=a.door)
cache = run / f"_net_{Path(a.model).name.replace('.', '_')}.npz"   # cached network outputs, per model file
if cache.exists():
    z = dict(np.load(cache))
else:
    outs = {k: [] for k in ("cell", "yaw", "pitch", "height", "inside", "bev", "info", "canon_small")}
    for f in files:
        c = to_canonical(cv2.imread(f))
        cell, yaw, pitch, h, ins, bev = eng.infer(c)
        for k, v in zip(("cell", "yaw", "pitch", "height", "inside", "bev"), (cell, yaw, pitch, h, ins, bev)):
            outs[k].append(v)
        outs["info"].append(eng.frame_informative(c))
        outs["canon_small"].append(resize_area(c, 128, 72))
    z = {k: np.array(v) for k, v in outs.items()}
    np.savez_compressed(cache, **z)
    print("cached", len(files), "frames")

dest = a.dest
if dest is None:
    log = [json.loads(l) for l in open(run / "live_debug.jsonl")]
    dest = "entrance" if any(x.get("rem") and x["rem"] > 1500 for x in log) else "fineart"
eng.set_destination(dest)
eng.reset_tracking()
for kv in a.mf:
    k, v = kv.split("=")
    setattr(eng.smoother, k, float(v))
for kv in a.set:
    k, v = kv.split("=")
    setattr(eng.tracker, k, type(getattr(eng.tracker, k))(float(v)))

cur = {}
eng.infer = lambda canon: (z["cell"][cur["i"]], float(z["yaw"][cur["i"]]), float(z["pitch"][cur["i"]]),
                           float(z["height"][cur["i"]]), float(z["inside"][cur["i"]]), z["bev"][cur["i"]])
eng.frame_informative = lambda canon: bool(z["info"][cur["i"]])
dummy = np.zeros((540, 960, 3), np.uint8)
_ew = eng.evidence_weight
_kw = {} if a.still is None else {"still": a.still}
eng.evidence_weight = lambda canon, t: _ew(cv2.resize(z["canon_small"][cur["i"]], (960, 540)), t, **_kw)

_lg = [json.loads(l) for l in open(run / "live_debug.jsonl")]
_lt = np.array([r["t"] for r in _lg])
_has_keys = any("keys" in r for r in _lg)
def keys_at(t):
    if not _has_keys or a.nokeys:
        return None
    r = _lg[int(np.argmin(np.abs(_lt - t)))]
    k = r.get("keys")
    return None if k is None else {"thr": k[0], "steer": k[1], "dt": 0.08, "t": t}
rows, jumps, shown, noroute, prev = [], 0, 0, 0, None
coast_n = 0
for i in range(max(0, a.i0), min(len(files), a.i1)):
    cur["i"] = i
    st = eng.step(dummy, t=ts[i], keys=keys_at(ts[i]))
    coast_n += bool(st.get("coasting"))
    if a.verbose and st.get("coasting"):
        print("   coasting", i, np.round([eng.smoother.x.x, eng.smoother.z.x]), "tracker", None if eng.tracker.pos is None else np.round(eng.tracker.pos[[0, 2]]))
    tr = eng.tracker
    p = None if tr.pos is None else tr.pos.copy()
    if p is not None and prev is not None and math.dist(p[[0, 2]], prev[1][[0, 2]]) > max(40, 1.5 * 70 * (ts[i] - prev[0])):
        jumps += 1
        print(f"  jump at {i} t={ts[i] - ts[0]:.1f}s {np.round(prev[1][[0, 2]])} -> {np.round(p[[0, 2]])} conf {tr.confidence:.2f}")
    if p is not None:
        prev = (ts[i], p)
    shown += bool(st.get("showing"))
    noroute += st.get("why") == "no route from estimate"
    if a.verbose:
        print(i, round(ts[i] - ts[0], 2), None if p is None else np.round(p[[0, 2]]).tolist(), round(tr.confidence, 3),
              st.get("showing"), st.get("why"), round(float(z["yaw"][i]), 2), round(float(tr.yaw or 0), 2))
n = min(len(files), a.i1) - max(0, a.i0)
print(f"{run.name}: {n} frames  shown {shown / n:.0%}  jumps {jumps}  relocks {getattr(eng, 'relocks', 0)}  no-route {noroute}  coasting {coast_n}")
