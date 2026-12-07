"""Line the camera pose up with the picture using the maze's 3D model (model-based tracking, like AR on phones).

The tracker gives a pose good to a few studs / degrees. Here we:
  1. ray-cast the maze model from that pose and take its edges (wall/floor creases, corners) as 3D points,
  2. find edges in the actual frame (Canny), and a distance transform of them,
  3. adjust yaw, pitch, x, y, z (Levenberg-Marquardt) so the model edges project onto image edges, with a prior
     that keeps the pose near the tracker's where the picture says nothing (e.g. along a straight corridor).
The result moves the drawn arrows onto the real floor to within a few pixels when walls/corners are visible.
"""
import math
import numpy as np
import cv2

from .camera import R_from_yaw_pitch, yaw_pitch_from_R, CANON_VFOV
from .render3d import MazeModel, model_edges, backproject


def car_mask(W, H):
    """The player's car and character sit in the lower middle of a third-person view: ignore edges there."""
    m = np.zeros((H, W), bool)
    x0, x1 = int(0.30 * W), int(0.70 * W)
    m[int(0.42 * H):, x0:x1] = True
    m[: int(0.09 * H), :] = True           # top bar / banner band (blacked out live)
    return m


def project_pts(P, yaw, pitch, cam, W, H, vfov=CANON_VFOV):
    R = R_from_yaw_pitch(yaw, pitch)
    p = (P - cam) @ R
    z = -p[:, 2]
    f = (H / 2) / math.tan(math.radians(vfov) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = W / 2 + f * p[:, 0] / z
        v = H / 2 - f * p[:, 1] / z
    return u, v, z


class Aligner:
    def __init__(self, model=None, W=240, H=135, max_pts=500, trunc=12.0, lit_level=22, canny=(25, 70), min_chain=8,
                 render_scale=1.0, max_d=90.0):
        self.m = model or MazeModel()
        self.W, self.H = W, H
        self.max_pts, self.trunc = max_pts, trunc
        self.mask = car_mask(W, H)
        self.lit_level, self.canny, self.min_chain = lit_level, canny, min_chain
        self.render_scale, self.max_d = render_scale, max_d
        self.lit = None
        self.nbins = 6
        self.oriented = True
        self.rng = np.random.default_rng(0)

    def image_dt(self, canon_bgr):
        """Distance (px, truncated) from each pixel to the nearest image edge, at the alignment resolution."""
        g = cv2.cvtColor(cv2.resize(canon_bgr, (self.W, self.H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        # where the headlights actually light something: model edges elsewhere can't be seen, so don't use them
        lit = cv2.dilate((cv2.GaussianBlur(g, (0, 0), 3) > self.lit_level).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        g = cv2.GaussianBlur(g, (0, 0), 1.2)
        # dark headlit scenes: normalise contrast so creases in dim areas count too
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
        e = cv2.Canny(g, self.canny[0], self.canny[1]) > 0
        e &= ~self.mask
        # drop short squiggles (rock texture): keep connected edge chains of some length
        n, lab, stats, _ = cv2.connectedComponentsWithStats(e.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]) >= self.min_chain
        e = keep[lab]
        dt = cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 3)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        ang = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0          # edge direction (perpendicular to gradient)
        self._odt = []
        for k in range(self.nbins):
            c = k * 180.0 / self.nbins
            dd = np.abs((ang - c + 90.0) % 180.0 - 90.0)
            ek = e & (dd <= 180.0 / self.nbins)                         # bins overlap by half on each side
            self._odt.append(cv2.distanceTransform((~ek).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32))
        self.lit, self._edges = lit, e
        return np.minimum(dt, self.trunc).astype(np.float32), e

    def model_points(self, yaw, pitch, cam, max_d=None):
        max_d = max_d or self.max_d
        R = R_from_yaw_pitch(yaw, pitch)
        W, H = int(self.W * self.render_scale), int(self.H * self.render_scale)
        depth, nrm, _ = self.m.render(R, cam, W, H, max_d=max_d + 30)
        e = model_edges(depth, nrm, max_d=max_d)
        bad = self.mask if self.lit is None else (self.mask | ~self.lit)
        e &= ~cv2.resize(bad.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        P = backproject(R, cam, np.where(np.isfinite(depth), depth, 0), e)
        ef = cv2.GaussianBlur(e.astype(np.float32), (0, 0), 1.5)
        ix = cv2.Sobel(ef, cv2.CV_32F, 1, 0, ksize=3); iy = cv2.Sobel(ef, cv2.CV_32F, 0, 1, ksize=3)
        jxx = cv2.GaussianBlur(ix * ix, (0, 0), 1.5); jyy = cv2.GaussianBlur(iy * iy, (0, 0), 1.5)
        jxy = cv2.GaussianBlur(ix * iy, (0, 0), 1.5)
        th = 0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy))          # dominant gradient direction
        ang = (th[e] + 90.0) % 180.0                                    # edge direction
        b = np.round(ang / (180.0 / self.nbins)).astype(int) % self.nbins
        if len(P) > self.max_pts:
            k = self.rng.choice(len(P), self.max_pts, replace=False)
            P, b = P[k], b[k]
        self._pbin = b
        return P

    def cost_vec(self, x, P, dt, trunc=None):
        trunc = trunc or self.trunc
        yaw, pitch, cx, cy, cz = x
        u, v, z = project_pts(P, yaw, pitch, np.array([cx, cy, cz]), self.W, self.H)
        ok = (z > 1) & (u >= 0) & (u < self.W - 1) & (v >= 0) & (v < self.H - 1)
        r = np.full(len(P), trunc, np.float32)
        if ok.any():
            if self.oriented and len(getattr(self, "_pbin", [])) == len(P):
                for k in range(self.nbins):
                    sel = ok & (self._pbin == k)
                    if sel.any():
                        r[sel] = cv2.remap(self._odt[k], u[sel].astype(np.float32)[:, None],
                                           v[sel].astype(np.float32)[:, None], cv2.INTER_LINEAR)[:, 0]
            else:
                r[ok] = cv2.remap(dt, u[ok].astype(np.float32)[:, None], v[ok].astype(np.float32)[:, None],
                                  cv2.INTER_LINEAR)[:, 0]
        return np.minimum(r, trunc)

    def _lm(self, x, x0, sd, P, dt, trunc, steps, iters, sig=3.0, free=None):
        def total(x, r):
            return float((r ** 2).sum() / sig ** 2 + (((x - x0) / sd) ** 2).sum())
        r = self.cost_vec(x, P, dt, trunc)
        c = total(x, r)
        lam = 1e-2
        JtJ = np.diag(1 / sd ** 2)
        for _ in range(iters):
            J = np.zeros((len(P), 5), np.float32)
            for k in range(5):
                if free is not None and not free[k]:
                    continue
                dx = np.zeros(5); dx[k] = steps[k]
                J[:, k] = (self.cost_vec(x + dx, P, dt, trunc) - self.cost_vec(x - dx, P, dt, trunc)) / (2 * steps[k])
            JtJ = J.T @ J / sig ** 2 + np.diag(1 / sd ** 2)
            if free is not None:
                JtJ += np.diag(np.where(free, 0.0, 1e12))
            g = J.T @ r / sig ** 2 + (x - x0) / sd ** 2
            improved = False
            for _ in range(4):
                delta = -np.linalg.solve(JtJ + lam * np.diag(np.diag(JtJ)), g)
                xn = x + delta
                rn = self.cost_vec(xn, P, dt, trunc)
                cn = total(xn, rn)
                if cn < c:
                    x, r, c, lam, improved = xn, rn, cn, lam * 0.3, True
                    break
                lam *= 4
            if not improved or np.all(np.abs(delta) < steps * 0.2):
                break
        return x, r, JtJ

    def align(self, canon_bgr, yaw, pitch, cam, prior_sd=(math.radians(10), math.radians(5), 5.0, 2.0, 5.0),
              search=True, dt_img=None, free=(True, True, True, True, True)):
        """Refined (yaw, pitch, cam) and a quality dict. prior_sd: how far each parameter may plausibly be off."""
        dt = self.image_dt(canon_bgr)[0] if dt_img is None else dt_img
        if dt_img is None:
            dt = cv2.distanceTransform((~self._edges).astype(np.uint8), cv2.DIST_L2, 3)
        P = self.model_points(yaw, pitch, cam)       # after image_dt: uses its lit mask
        x0 = np.array([yaw, pitch, *cam], float)
        info = {"n": len(P), "ok": False}
        if len(P) < 30:
            return yaw, pitch, cam, info
        sd = np.array(prior_sd, float)
        x = x0.copy()
        if search:
            # coarse search over the two errors that move the picture most: heading and sideways offset
            right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
            best, bx = None, x
            for dyaw in np.radians(np.arange(-8, 8.1, 1.0)):
                for lat in np.arange(-4, 4.1, 1.0):
                    xc = x0.copy(); xc[0] += dyaw; xc[2:] += right * lat
                    c = float(self.cost_vec(xc, P, dt, 20.0).sum()) / 9.0 + (dyaw / sd[0]) ** 2 + (lat / sd[2]) ** 2
                    if best is None or c < best:
                        best, bx = c, xc
            x = bx
        fr = np.array(free, bool)
        x, r, _ = self._lm(x, x0, sd, P, dt, 20.0, np.array([math.radians(1), math.radians(1), 0.5, 0.5, 0.5]), 6, free=fr)
        x, r, JtJ = self._lm(x, x0, sd, P, dt, 6.0, np.array([math.radians(0.3), math.radians(0.3), 0.15, 0.15, 0.15]), 8, free=fr)
        inl = float(np.mean(r < 2.5))
        info.update(ok=True, inliers=inl, n=len(P), H=JtJ, resid=float(np.mean(r)))
        return float(x[0]), float(x[1]), x[2:].copy(), info
