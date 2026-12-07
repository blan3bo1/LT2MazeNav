"""Voxelize the maze-cave geometry exported from Studio (data/maze_parts.json)."""
import json, numpy as np
from pathlib import Path

from .paths import RES as ROOT
X0, X1, Y0, Y1, Z0, Z1 = 2900, 5460, -262, 62, -60, 1300
V = 2.0  # voxel size in studs
SKIP_TOPS = {"Ferry", "Water"}
NPC_NAMES = ("Joel", "Slam", "Geck", "Timothy")

def load_parts(path=ROOT / "data/maze_parts.json"):
    return json.load(open(path))

def is_blockade(p):
    return ".Blockade.Blockade" in p["path"]

def blockade_id(p):
    return int(p["path"].rsplit("Blockade", 1)[1])

def grid_shape():
    return (int((X1 - X0) / V), int((Y1 - Y0) / V), int((Z1 - Z0) / V))

def voxelize(parts, include=lambda p: True):
    nx, ny, nz = grid_shape()
    occ = np.zeros((nx, ny, nz), bool)
    xs = X0 + (np.arange(nx) + 0.5) * V
    ys = Y0 + (np.arange(ny) + 0.5) * V
    zs = Z0 + (np.arange(nz) + 0.5) * V
    for p in parts:
        if p["top"] in SKIP_TOPS or not p["cc"] or not include(p):
            continue
        if any(n in p["path"] for n in NPC_NAMES):
            continue
        c = p["cf"]; pos = np.array(c[:3]); R = np.array(c[3:]).reshape(3, 3); s = np.array(p["s"])
        r = np.abs(R) @ s / 2 + V / 2
        lo = np.floor(np.array([pos[0] - r[0] - X0, pos[1] - r[1] - Y0, pos[2] - r[2] - Z0]) / V).astype(int)
        hi = np.ceil(np.array([pos[0] + r[0] - X0, pos[1] + r[1] - Y0, pos[2] + r[2] - Z0]) / V).astype(int)
        lo = np.maximum(lo, 0); hi = np.minimum(hi, [nx, ny, nz])
        if np.any(lo >= hi):
            continue
        gx, gy, gz = np.meshgrid(xs[lo[0]:hi[0]], ys[lo[1]:hi[1]], zs[lo[2]:hi[2]], indexing="ij")
        d = np.stack([gx - pos[0], gy - pos[1], gz - pos[2]], -1)
        l = d @ R
        h = s / 2 + 1e-3
        inside = (np.abs(l[..., 0]) <= h[0]) & (np.abs(l[..., 1]) <= h[1]) & (np.abs(l[..., 2]) <= h[2])
        if p["c"] == "WedgePart":  # Roblox wedge: slope rises toward +Z local
            inside &= (l[..., 1] + s[1] / 2) / s[1] <= (l[..., 2] + s[2] / 2) / s[2] + V / max(s[1], 1e-3)
        occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= inside
    return occ

def world(ix, iy, iz):
    return X0 + (ix + 0.5) * V, Y0 + (iy + 0.5) * V, Z0 + (iz + 0.5) * V

def index(x, y, z):
    return int((x - X0) / V), int((y - Y0) / V), int((z - Z0) / V)
