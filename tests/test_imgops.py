"""lt2nav.imgops vs OpenCV on recorded game frames:  .venv/bin/python tests/test_imgops.py"""
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav import imgops  # noqa: E402

files = sorted(glob.glob("logs/run*/frames/*.jpg"))[::41][:150]
assert files, "needs recorded frames in logs/run*/frames"
worst = {}
def note(k, a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    w = worst.setdefault(k, [0, 0, 0])
    w[0] = max(w[0], int(d.max())); w[1] += int((d > 0).sum()); w[2] += d.size
for f in files:
    im = cv2.imread(f)
    for (W, H) in ((480, 270), (384, 216), (64, 36), (1600, 900)):
        if W <= im.shape[1]:
            note(f"area {im.shape[1]}x{im.shape[0]}->{W}x{H}", imgops.resize_area(im, W, H), cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
    c = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)
    note("area 480x270->384x216", imgops.resize_area(c, 384, 216), cv2.resize(c, (384, 216), interpolation=cv2.INTER_AREA))
    note("gray", imgops.bgr2gray(im), cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    small = cv2.resize(im, (300, 170), interpolation=cv2.INTER_AREA)
    note("enlarge 300x170->480x270", imgops.resize_area(small, 480, 270), cv2.resize(small, (480, 270), interpolation=cv2.INTER_AREA))
    note("pad", imgops.pad_lr(im, 7, 9), cv2.copyMakeBorder(im, 0, 0, 7, 9, cv2.BORDER_CONSTANT, value=0))
png = imgops.png_bytes(c)
assert np.array_equal(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), c), "PNG round trip"
m = (np.random.default_rng(0).random((50, 60, 4)) * 255).astype(np.uint8)
assert np.array_equal(imgops.dilate2(m), cv2.dilate(m, np.ones((2, 2), np.uint8))), "dilate"
print(f"{len(files)} frames;  max abs difference in 0-255 levels, share of values that differ:")
for k, (mx, nd, n) in worst.items():
    print(f"  {k:32s} max {mx}   differ {100 * nd / n:.4f}%")
print("PNG round trip and 2x2 dilate: identical")
