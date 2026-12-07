"""Network outputs on the rendered test drives (data/drives) for one model, through the app's own inference path.

  python tools/cache_drive_preds.py models/bev_v2.f16.onnx     -> data/drives/_pred2_bev_v2.npz
"""
import json, sys, time
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.engine import NavEngine, to_canonical  # noqa: E402

model = Path(sys.argv[1] if len(sys.argv) > 1 else "models/bev_v2.f16.onnx")
root = Path("data/drives")
rows = sorted([json.loads(l) for l in open(root / "labels.jsonl")], key=lambda r: r["id"])
eng = NavEngine(model, device="cpu")
out = {k: [] for k in ("cell", "yaw", "pitch", "height", "inside", "bev")}
t0 = time.time()
for n, r in enumerate(rows):
    c = to_canonical(cv2.imread(str(root / f"{r['id']:06d}.jpg")))
    for k, v in zip(out, eng.infer(c)):
        out[k].append(v)
    if n % 200 == 0:
        print(f"{n}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
stem = model.name.split(".")[0]
np.savez_compressed(root / f"_pred2_{stem}.npz", **{k: np.stack(v) for k, v in out.items()})
print("done", time.time() - t0)
