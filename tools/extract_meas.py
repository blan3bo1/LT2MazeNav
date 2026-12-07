"""Replay a live run and save, per frame, the pose measurement the drawing filter sees plus the logged keys:
  python tools/extract_meas.py logs/run5   ->  logs/run5/_meas.npz
Columns: t, x, z, yaw (refined), pitch, height, floor, ok (guidance would be trusted), thr, steer, conf, reloc."""
import glob, json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.engine import NavEngine, to_canonical  # noqa: E402

run = Path(sys.argv[1])
files = sorted(glob.glob(str(run / "frames" / "*.jpg")), key=lambda f: int(Path(f).stem))
ts = np.array([int(Path(f).stem) / 1000.0 for f in files])
log = [json.loads(l) for l in open(run / "live_debug.jsonl")]
lt = np.array([r["t"] for r in log])
MODEL = Path(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--model=")), "models/bev_v2.pt"))
sys.argv = [a for a in sys.argv if not a.startswith("--model=")]
eng = NavEngine(MODEL, device="mps", door_override=5)
cache = run / f"_net_{MODEL.stem}.npz"
if cache.exists():
    z = dict(np.load(cache))
else:
    outs = {k: [] for k in ("cell", "yaw", "pitch", "height", "inside", "bev", "info", "canon_small")}
    for f in files:
        c = to_canonical(cv2.imread(f))
        r = eng.infer(c)
        for k, v in zip(("cell", "yaw", "pitch", "height", "inside", "bev"), r):
            outs[k].append(v)
        outs["info"].append(eng.frame_informative(c))
        outs["canon_small"].append(cv2.resize(c, (128, 72), interpolation=cv2.INTER_AREA))
    z = {k: np.array(v) for k, v in outs.items()}
    np.savez_compressed(cache, **z)
dest = next((r.get("dest") for r in log if r.get("dest")), None) or (sys.argv[2] if len(sys.argv) > 2 else "cavern")
eng.set_destination(dest); eng.reset_tracking()
cur = {}
eng.infer = lambda canon: (z["cell"][cur["i"]], float(z["yaw"][cur["i"]]), float(z["pitch"][cur["i"]]),
                           float(z["height"][cur["i"]]), float(z["inside"][cur["i"]]), z["bev"][cur["i"]])
eng.frame_informative = lambda canon: bool(z["info"][cur["i"]])
_ew = eng.evidence_weight
eng.evidence_weight = lambda canon, t: _ew(cv2.resize(z["canon_small"][cur["i"]], (960, 540)), t)
cap = {}
_sm = eng.smoother.update
def grab(yaw, pitch, height, x, z_, floor, t, **kw):
    cap.update(yaw=yaw, pitch=pitch, height=height, x=x, z=z_, floor=floor)
    return _sm(yaw, pitch, height, x, z_, floor, t, **kw)
eng.smoother.update = grab
dummy = np.zeros((540, 960, 3), np.uint8)
rows = []
for i in range(len(files)):
    cur["i"] = i; cap.clear()
    j = int(np.argmin(np.abs(lt - ts[i])))
    k = log[j].get("keys") or [0.0, 0.0, 0.0]
    st = eng.step(dummy, t=ts[i], keys=None if not log[j].get("keys") else {"thr": k[0], "steer": k[1], "dt": 0.08, "t": ts[i]})
    tr = eng.tracker
    if cap:
        rows.append([ts[i], cap["x"], cap["z"], cap["yaw"], cap["pitch"], cap["height"], cap["floor"],
                     float(bool(st.get("showing"))), k[0], k[1], tr.confidence, float(bool(getattr(tr, "relocalized", False)))])
    else:
        rows.append([ts[i]] + [np.nan] * 6 + [0.0, k[0], k[1], tr.confidence, 0.0])
M = np.array(rows, float)
np.savez(run / "_meas.npz", M=M)
print(run, len(M), "frames;", int(np.nansum(M[:, 7])), "shown")
