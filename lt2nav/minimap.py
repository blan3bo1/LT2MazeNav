"""Small top-down map of the maze (route, car, destination) for the HUD corner."""
import math
import numpy as np

from .imgops import dilate2, fill_circle, fill_triangle, polyline

from .world import DESTINATIONS, ENTRANCE

X0, X1, Z0, Z1 = 2900.0, 5460.0, -60.0, 1300.0


class MiniMap:
    def __init__(self, router, scale=0.12, level_split=-90.0):
        self.s = scale
        self.W = int((X1 - X0) * scale)
        self.H = int((Z1 - Z0) * scale)
        base = np.zeros((self.H, self.W, 4), np.uint8)
        xyz = router.xyz
        for lvl, col in ((xyz[:, 1] > level_split, (90, 90, 90, 170)), (xyz[:, 1] <= level_split, (150, 140, 120, 255))):
            u, v = self.uv(xyz[lvl])
            ok = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
            base[v[ok], u[ok]] = col
        base = dilate2(base)
        bg = np.zeros_like(base); bg[..., 3] = 150
        a = base[..., 3:4] / 255.0
        self.base = (base * a + bg * (1 - a)).astype(np.uint8)
        self.base[..., 3] = np.maximum(base[..., 3], 150)

    def uv(self, p):
        p = np.atleast_2d(p)
        return ((p[:, 0] - X0) * self.s).astype(int), ((p[:, 2] - Z0) * self.s).astype(int)

    def render(self, route=None, cam=None, yaw=None, dest=None):
        """BGRA image. Map north = -Z (up), east = +X (right)."""
        img = self.base.copy()
        if route is not None and len(route) > 1:
            u, v = self.uv(route)
            polyline(img, np.stack([u, v], 1), (255, 140, 25, 255), 2)
        if dest is not None:
            u, v = self.uv(np.array(DESTINATIONS[dest]["pos"]))
            fill_circle(img, (int(u[0]), int(v[0])), 5, (40, 200, 255, 255))
        u, v = self.uv(np.array(ENTRANCE))
        fill_circle(img, (int(u[0]), int(v[0])), 3, (120, 255, 120, 255))
        if cam is not None:
            u, v = self.uv(cam)
            c = np.array([u[0], v[0]], float)
            if yaw is not None:
                f = np.array([-math.sin(yaw), -math.cos(yaw)])  # look dir in (x, z)
                l = np.array([-f[1], f[0]])
                tri = np.array([c + f * 8, c - f * 4 + l * 5, c - f * 4 - l * 5]).astype(np.int32)
                fill_triangle(img, tri, (255, 255, 255, 255))
            else:
                fill_circle(img, tuple(c.astype(int)), 4, (255, 255, 255, 255))
        return img
