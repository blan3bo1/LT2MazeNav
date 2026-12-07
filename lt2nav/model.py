"""Camera-pose network: ResNet backbone -> position-cell logits, yaw-bin logits, pitch, height, in-maze."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .cells import YAW_BINS
from .bev import GRID

IN_W, IN_H = 384, 216
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class PoseNet(nn.Module):
    def __init__(self, n_cells, pretrained=True, arch="resnet34"):
        super().__init__()
        ctor = getattr(torchvision.models, arch)
        w = "DEFAULT" if pretrained else None
        bb = ctor(weights=w)
        feat = bb.fc.in_features
        bb.fc = nn.Identity()
        self.backbone = bb
        self.neck = nn.Sequential(nn.Linear(feat, 1024), nn.ReLU(inplace=True), nn.Dropout(0.2))
        self.cell = nn.Linear(1024, n_cells)
        self.yaw = nn.Linear(1024, YAW_BINS)
        self.reg = nn.Linear(1024, 3)  # pitch (rad), camera height above floor (studs/10), in-maze logit
        # spatial branch: keeps the layer4 feature map layout (global pooling throws away where walls are)
        fh, fw = math.ceil(IN_H / 32), math.ceil(IN_W / 32)
        self.squeeze = nn.Sequential(nn.Conv2d(feat, 32, 1), nn.ReLU(inplace=True))
        self.sneck = nn.Sequential(nn.Linear(32 * fh * fw, 1024), nn.ReLU(inplace=True), nn.Dropout(0.2))
        self.bev = nn.Linear(1024, GRID * GRID)  # top-down drivable-floor logits around the camera (see bev.py)
        self.cell_s = nn.Linear(1024, n_cells)  # spatial contribution to the position-cell logits
        nn.init.zeros_(self.cell_s.weight); nn.init.zeros_(self.cell_s.bias)

    def features(self, x):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        return b.layer4(b.layer3(b.layer2(b.layer1(x))))

    def forward(self, x):
        fmap = self.features(x)
        h = self.neck(torch.flatten(F.adaptive_avg_pool2d(fmap, 1), 1))
        sp = self.sneck(torch.flatten(self.squeeze(fmap), 1))
        r = self.reg(h)
        return {"cell": self.cell(h) + self.cell_s(sp), "yaw": self.yaw(h), "pitch": r[:, 0], "height": r[:, 1],
                "inside": r[:, 2], "bev": self.bev(sp).view(-1, GRID, GRID)}


def preprocess_bgr(img_bgr):
    """uint8 BGR canonical image (any size, 16:9) -> normalized tensor (1,3,IN_H,IN_W)."""
    import cv2
    im = cv2.resize(img_bgr, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return (t - MEAN) / STD


def soft_argmax_local(prob, centers, k=12):
    """Probability over cells -> position estimate using the top cell and its neighbourhood."""
    i = int(np.argmax(prob))
    d = np.linalg.norm(centers - centers[i], axis=1)
    nb = np.argsort(d)[:k]
    w = prob[nb] / max(prob[nb].sum(), 1e-9)
    return (centers[nb] * w[:, None]).sum(0), i


def yaw_from_bins(prob):
    """Circular local soft-argmax over yaw bins -> radians."""
    n = len(prob)
    i = int(np.argmax(prob))
    idx = (np.arange(-3, 4) + i) % n
    ang = (idx + 0.5) * 2 * math.pi / n - math.pi
    w = prob[idx]
    return math.atan2((np.sin(ang) * w).sum(), (np.cos(ang) * w).sum())
