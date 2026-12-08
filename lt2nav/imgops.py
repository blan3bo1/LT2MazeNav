"""The few image operations the app needs, in numpy (so the packaged apps don't carry OpenCV, ~65-160 MB).

resize_area and bgr2gray reproduce OpenCV's INTER_AREA resize and BGR2GRAY conversion (the network was trained on
images made with those); tests/test_imgops.py compares them with OpenCV pixel by pixel. The drawing helpers are
for the minimap only.
"""
import struct
import zlib
from functools import lru_cache

import numpy as np


# ---------------------------------------------------------------------------------------------------- resize
@lru_cache(maxsize=64)
def _area_weights(n_in, n_out):
    """Sparse (n_out, n_in) matrix: output pixel i averages the input pixels its footprint covers, by overlap."""
    from scipy.sparse import csr_matrix
    scale = n_in / n_out
    rows, cols, vals = [], [], []
    for i in range(n_out):
        a, b = i * scale, (i + 1) * scale
        for j in range(int(np.floor(a)), min(int(np.ceil(b)), n_in)):
            rows.append(i); cols.append(j); vals.append(min(b, j + 1) - max(a, j))
    W = csr_matrix((vals, (rows, cols)), shape=(n_out, n_in), dtype=np.float64)
    return csr_matrix(W.multiply(1.0 / np.asarray(W.sum(1))))


@lru_cache(maxsize=64)
def _enlarge_weights(n_in, n_out):
    """INTER_AREA when enlarging: OpenCV's own 2-tap rule (cv::resize, the INTER_AREA branch of the linear path)."""
    from scipy.sparse import csr_matrix
    scale, inv = n_in / n_out, n_out / n_in
    rows, cols, vals = [], [], []
    for i in range(n_out):
        j = int(np.floor(i * scale))
        f = (i + 1) - (j + 1) * inv
        f = 0.0 if f <= 0 else f - np.floor(f)
        if j >= n_in - 1:
            j, f = n_in - 1, 0.0
        for jj, wt in ((j, 1 - f), (min(j + 1, n_in - 1), f)):
            rows.append(i); cols.append(jj); vals.append(wt)
    return csr_matrix((vals, (rows, cols)), shape=(n_out, n_in), dtype=np.float64)


def resize_area(img, w, h):
    """Like cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA) for uint8 images (2D or HxWxC)."""
    H, W = img.shape[:2]
    if (W, H) == (w, h):
        return img.copy()
    if W == 0 or H == 0:                       # empty crop (e.g. cut off at the screen edge): blank result
        return np.zeros((h, w) + img.shape[2:], img.dtype)
    wy = _area_weights(H, h) if h <= H else _enlarge_weights(H, h)
    wx = _area_weights(W, w) if w <= W else _enlarge_weights(W, w)
    C = 1 if img.ndim == 2 else img.shape[2]
    x = img.reshape(H, W * C).astype(np.float64)
    x = wy @ x                                                   # rows:    (h, W*C)
    x = x.reshape(h, W, C).transpose(1, 0, 2).reshape(W, h * C)
    x = wx @ x                                                   # columns: (w, h*C)
    out = x.reshape(w, h, C).transpose(1, 0, 2)
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out[..., 0] if img.ndim == 2 else np.ascontiguousarray(out)


def bgr2gray(img):
    """Like cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) (same fixed-point weights and rounding)."""
    b, g, r = (img[..., k].astype(np.uint32) for k in range(3))
    return ((b * 1868 + g * 9617 + r * 4899 + (1 << 13)) >> 14).astype(np.uint8)


def pad_lr(img, left, right):
    """Black columns left and right (cv2.copyMakeBorder with BORDER_CONSTANT 0)."""
    widths = [(0, 0), (left, right)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(img, widths, mode="constant")


# ---------------------------------------------------------------------------------------------------- PNG
def png_bytes(img):
    """PNG file bytes for a uint8 BGR / BGRA / gray image."""
    img = np.ascontiguousarray(img)
    if img.ndim == 2:
        ctype, px = 0, img
    elif img.shape[2] == 3:
        ctype, px = 2, img[..., ::-1]
    else:
        ctype, px = 6, img[..., [2, 1, 0, 3]]
    h, w = px.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), np.ascontiguousarray(px).reshape(h, -1)], 1).tobytes()

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


# ---------------------------------------------------------------------------------------------------- drawing
def _blend(img, x0, y0, alpha, color):
    """Alpha-blend a solid colour into img[y0:, x0:] with coverage `alpha` (float, 0-1)."""
    h, w = alpha.shape
    reg = img[y0:y0 + h, x0:x0 + w].astype(np.float32)
    a = alpha[..., None]
    reg = reg * (1 - a) + np.asarray(color, np.float32) * a
    img[y0:y0 + h, x0:x0 + w] = np.clip(np.rint(reg), 0, 255).astype(np.uint8)


def _box(img, x0, y0, x1, y1):
    H, W = img.shape[:2]
    x0, y0 = max(int(np.floor(x0)), 0), max(int(np.floor(y0)), 0)
    x1, y1 = min(int(np.ceil(x1)) + 1, W), min(int(np.ceil(y1)) + 1, H)
    if x1 <= x0 or y1 <= y0:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    return x0, y0, xs, ys


def fill_circle(img, center, radius, color):
    """Anti-aliased filled disc."""
    cx, cy = center
    b = _box(img, cx - radius - 1, cy - radius - 1, cx + radius + 1, cy + radius + 1)
    if b is None:
        return
    x0, y0, xs, ys = b
    d = np.hypot(xs - cx, ys - cy)
    _blend(img, x0, y0, np.clip(radius + 0.5 - d, 0, 1), color)


def polyline(img, pts, color, thickness=2):
    """Anti-aliased open polyline with round joins."""
    pts = np.asarray(pts, np.float32)
    if len(pts) < 2:
        return
    r = thickness / 2.0
    b = _box(img, pts[:, 0].min() - r - 1, pts[:, 1].min() - r - 1, pts[:, 0].max() + r + 1, pts[:, 1].max() + r + 1)
    if b is None:
        return
    x0, y0, xs, ys = b
    d = np.full(xs.shape, np.inf, np.float32)
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = np.clip(((xs - ax) * dx + (ys - ay) * dy) / L2, 0, 1) if L2 > 0 else 0.0
        d = np.minimum(d, np.hypot(xs - (ax + t * dx), ys - (ay + t * dy)))
    _blend(img, x0, y0, np.clip(r + 0.5 - d, 0, 1), color)


def fill_triangle(img, tri, color):
    """Anti-aliased filled triangle."""
    tri = np.asarray(tri, np.float32)
    b = _box(img, tri[:, 0].min() - 1, tri[:, 1].min() - 1, tri[:, 0].max() + 1, tri[:, 1].max() + 1)
    if b is None:
        return
    x0, y0, xs, ys = b
    area = (tri[1, 0] - tri[0, 0]) * (tri[2, 1] - tri[0, 1]) - (tri[2, 0] - tri[0, 0]) * (tri[1, 1] - tri[0, 1])
    sgn = 1.0 if area >= 0 else -1.0
    inside = np.full(xs.shape, np.inf, np.float32)
    for k in range(3):
        (ax, ay), (bx, by) = tri[k], tri[(k + 1) % 3]
        nx, ny = (by - ay) * sgn, -(bx - ax) * sgn
        n = max(float(np.hypot(nx, ny)), 1e-6)
        inside = np.minimum(inside, -((xs - ax) * nx + (ys - ay) * ny) / n)   # signed distance to each edge, >0 in
    _blend(img, x0, y0, np.clip(inside + 0.5, 0, 1), color)


def dilate2(img):
    """cv2.dilate with a 2x2 kernel (default anchor): max over each pixel and its left / upper neighbours."""
    out = img.copy()
    out[1:] = np.maximum(out[1:], img[:-1])
    out[:, 1:] = np.maximum(out[:, 1:], out[:, :-1].copy())
    return out
