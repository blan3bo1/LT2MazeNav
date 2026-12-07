"""Training dataset of Studio renders + camera pose labels, with game-domain augmentation."""
import json, math, random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .camera import cf_to_Rt, yaw_pitch_from_R
from .cells import load_cells, level_of, YAW_BINS
from .model import IN_W, IN_H, MEAN, STD
from .bev import FloorMap, GRID

SIGMA_POS = 12.0
SIGMA_YAW = math.radians(6)


def read_labels(root):
    rows = []
    for d in ([root] if isinstance(root, (str, Path)) else root):
        d = Path(d)
        f = d / "labels.jsonl"
        if not f.exists():
            continue
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            r["_img"] = str(d / f"{r['id']:06d}.jpg")
            if Path(r["_img"]).exists():
                rows.append(r)
    return rows


def pose_of(r):
    R, t = cf_to_Rt(r["cam"])
    yaw, pitch = yaw_pitch_from_R(R)
    return t, yaw, pitch


class RenderSet(Dataset):
    def __init__(self, rows, train=True):
        self.rows = rows
        self.train = train
        self.key, self.centers = load_cells()
        self.lvl = self.key[:, 2]
        self.yaw_centers = (np.arange(YAW_BINS) + 0.5) * 2 * math.pi / YAW_BINS - math.pi
        self.floormap = FloorMap()

    def __len__(self):
        return len(self.rows)

    def targets(self, r):
        pos = r["kind"] != "neg"
        t, yaw, pitch = pose_of(r)
        cell = np.zeros(len(self.centers), np.float32)
        yawt = np.zeros(YAW_BINS, np.float32)
        height = 0.0
        bev = np.zeros((GRID, GRID), np.float32)
        if pos:
            bev = self.floormap.local_label(t[0], t[2], yaw, r["car"][1]).astype(np.float32)
            lv = int(level_of(r["car"][1]))
            d2 = ((self.centers - t[[0, 2]]) ** 2).sum(1)
            w = np.exp(-d2 / (2 * SIGMA_POS ** 2)) * (self.lvl == lv)
            if w.sum() < 1e-6:
                w = (self.lvl == lv) * np.exp(-(d2 - d2[self.lvl == lv].min()) / (2 * SIGMA_POS ** 2))
            cell = (w / w.sum()).astype(np.float32)
            dy = np.angle(np.exp(1j * (self.yaw_centers - yaw)))
            yw = np.exp(-dy ** 2 / (2 * SIGMA_YAW ** 2))
            yawt = (yw / yw.sum()).astype(np.float32)
            height = (t[1] - r["car"][1]) / 10.0
        return {
            "cell": torch.from_numpy(cell), "yaw": torch.from_numpy(yawt),
            "pitch": torch.tensor(pitch, dtype=torch.float32), "height": torch.tensor(height, dtype=torch.float32),
            "inside": torch.tensor(1.0 if pos else 0.0), "pos": torch.tensor(t, dtype=torch.float32),
            "yaw_rad": torch.tensor(yaw, dtype=torch.float32), "bev": torch.from_numpy(bev),
        }

    def __getitem__(self, i):
        r = self.rows[i]
        im = cv2.imread(r["_img"])
        if self.train:
            im = augment(im)
        im = cv2.resize(im, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0
        x = (x - MEAN[0]) / STD[0]
        return x, self.targets(r)


def augment(im):
    h, w = im.shape[:2]
    f = im.astype(np.float32) / 255.0
    # exposure / gamma / per-channel gain: the live client renders a bit differently from Studio
    f = f * random.uniform(0.55, 1.7)
    f = np.clip(f, 0, 1) ** random.uniform(0.7, 1.4)
    f = f * np.array([random.uniform(0.88, 1.12) for _ in range(3)], np.float32)
    if random.random() < 0.3:  # contrast
        m = f.mean()
        f = (f - m) * random.uniform(0.7, 1.3) + m
    f = np.clip(f, 0, 1)
    if random.random() < 0.5:
        f = f + np.random.normal(0, random.uniform(0.005, 0.03), f.shape).astype(np.float32)
    im = (np.clip(f, 0, 1) * 255).astype(np.uint8)
    if random.random() < 0.3:
        k = random.choice([3, 5])
        im = cv2.GaussianBlur(im, (k, k), 0)
    if random.random() < 0.3:  # resolution loss
        s = random.uniform(0.35, 0.8)
        im = cv2.resize(cv2.resize(im, (int(w * s), int(h * s))), (w, h))
    # HUD clutter: top bar (Roblox/LT2 banners), corner widgets, money text, chat
    if random.random() < 0.6:
        bh = int(h * random.uniform(0.03, 0.07))
        col = [random.randint(0, 255) for _ in range(3)]
        im[: bh] = col
        if random.random() < 0.5:
            cv2.putText(im, random.choice(["NOTICE", "Menu", "$12,345"]), (random.randint(0, w // 2), bh - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, bh / 30, (255, 255, 255), 1)
    for _ in range(random.randint(0, 3)):
        rw, rh = random.randint(w // 30, w // 6), random.randint(h // 30, h // 8)
        x0 = random.choice([random.randint(0, w // 6), random.randint(w * 5 // 6 - rw, w - rw)])
        y0 = random.choice([random.randint(0, h // 6), random.randint(h * 5 // 6 - rh, h - rh)])
        im[y0:y0 + rh, x0:x0 + rw] = [random.randint(0, 255) for _ in range(3)]
    if random.random() < 0.4:
        q = random.randint(35, 90)
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return im
