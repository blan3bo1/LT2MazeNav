"""Roblox camera conventions and projection.

Roblox CFrame: rotation columns are RightVector (+X), UpVector (+Y), BackVector (+Z); LookVector = -Z.
Camera.FieldOfView is the *vertical* FOV in degrees (default 70).
The canonical model image is the game's view at 16:9 with vertical FOV 70.
"""
import math
import numpy as np

CANON_W, CANON_H = 480, 270
CANON_VFOV = 70.0
CANON_ASPECT = CANON_W / CANON_H


def studio_fov_for_viewport(vw, vh, vfov=CANON_VFOV):
    """Vertical FOV to set in Studio so a centred 16:9 crop of a (vw x vh) viewport matches the canonical view."""
    if vw / vh >= 16 / 9:
        return vfov
    t = math.tan(math.radians(vfov) / 2) * (16 / 9) / (vw / vh)
    return math.degrees(2 * math.atan(t))


def cf_to_Rt(cf):
    """12-number Roblox CFrame components -> (R 3x3, t 3)."""
    c = np.asarray(cf, float)
    return c[3:].reshape(3, 3), c[:3]


def yaw_pitch_from_R(R):
    look = -R[:, 2]
    yaw = math.atan2(-look[0], -look[2])  # 0 = facing -Z
    pitch = math.asin(max(-1.0, min(1.0, look[1])))
    return yaw, pitch


def R_from_yaw_pitch(yaw, pitch, roll=0.0):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    R = Ry @ Rx
    if roll:
        cr, sr = math.cos(roll), math.sin(roll)
        R = R @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return R


def project(points, R, t, W, H, vfov=CANON_VFOV):
    """World points (N,3) -> pixel (N,2) and depth (N,). Depth <= 0 means behind camera."""
    p = (np.asarray(points, float) - t) @ R  # camera-space coords
    depth = -p[:, 2]
    f = (H / 2) / math.tan(math.radians(vfov) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = W / 2 + f * p[:, 0] / depth
        v = H / 2 - f * p[:, 1] / depth
    return np.stack([u, v], 1), depth
