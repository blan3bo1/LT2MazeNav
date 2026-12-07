"""Run the full NavEngine (model + tracker + router + AR) over a rendered test drive and save a contact sheet.

  python tools/demo_drive.py --drive 15 --model models/bev.pt [--every 10]
"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.engine import NavEngine, draw_cv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--drive", type=int, default=15)
ap.add_argument("--model", default="models/bev.pt")
ap.add_argument("--every", type=int, default=10)
ap.add_argument("--device", default="cpu")
a = ap.parse_args()
meta = {m["drive"]: m for m in json.load(open("data/drives_meta.json"))}[a.drive]
rows = sorted([json.loads(l) for l in open("data/drives/labels.jsonl")], key=lambda r: r["id"])
rows = [r for r in rows if r["id"] // 1000 == a.drive]
eng = NavEngine(a.model, dest=meta["dest"], door_override=meta["door"], device=a.device)
eng.gate.reset()
tiles = []
for k, r in enumerate(rows):
    img = cv2.imread(f"data/drives/{r['id']:06d}.jpg")
    big = cv2.resize(img, (960, 540), interpolation=cv2.INTER_CUBIC)
    st = eng.step(big, t=k * 4 / 28)
    if k % a.every == 0:
        out = draw_cv(cv2.convertScaleAbs(big, alpha=1.8, beta=8), st)
        cv2.putText(out, f"frame {k}  conf {eng.tracker.confidence:.2f}", (14, 525), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(out, (480, 270), interpolation=cv2.INTER_AREA))
while len(tiles) % 3:
    tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
Path("out").mkdir(exist_ok=True)
cv2.imwrite(f"out/demo_drive{a.drive}.jpg", sheet)
print("wrote", f"out/demo_drive{a.drive}.jpg", meta)
