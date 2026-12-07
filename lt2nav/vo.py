"""Visual odometry against the maze model: how the camera moved since the last frame, from the picture itself.

Phone AR feels glued to the world because the camera's frame-to-frame motion is measured from the image (and IMU),
not re-estimated from scratch each frame. Here:
  * corners on lit surfaces are tracked from the previous frame to this one (pyramidal Lucas-Kanade, checked
    forwards and backwards),
  * their 3D positions come from ray-casting the maze model from the previous camera pose,
  * PnP + RANSAC gives this frame's camera pose.
The result is fused with the tracker's absolute pose by a complementary filter: the image decides how the view
moves from frame to frame (so arrows move exactly with the scene), the tracker slowly pulls out drift.
"""
import math
import numpy as np
import cv2

from .camera import R_from_yaw_pitch, yaw_pitch_from_R, CANON_VFOV
from .render3d import MazeModel
from .align import car_mask

_FLIP = np.diag([1.0, -1.0, -1.0])      # Roblox camera axes (x right, y up, z back) <-> OpenCV (x right, y down, z fwd)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class VisualOdometry:
    def __init__(self, model=None, W=480, H=270, vfov=CANON_VFOV, tau_pos=0.8, tau_yaw=0.8, tau_pitch=0.5,
                 max_corners=400, min_inliers=10, lit_level=10, quality=0.005, gamma=0.5, min_ratio=0.35, tight=2.5):
        self.m = model or MazeModel()
        self.W, self.H = W, H
        f = (H / 2) / math.tan(math.radians(vfov) / 2)
        self.K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], float)
        self.Kinv = np.linalg.inv(self.K)
        self.mask = (~car_mask(W, H)).astype(np.uint8) * 255
        self.tau_pos, self.tau_yaw, self.tau_pitch = tau_pos, tau_yaw, tau_pitch
        self.max_corners, self.min_inliers = max_corners, min_inliers
        self.lit_level, self.quality, self.min_ratio, self.tight = lit_level, quality, min_ratio, tight
        self._lut = (255.0 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)   # lifts dark texture
        self.reset()

    def reset(self):
        self.prev = None          # previous grey frame
        self.pose = None          # fused pose: (yaw, pitch, cam xyz)
        self.prev_abs = None
        self.vel = None
        self.t = None
        self.stats = {"ok": False, "inliers": 0}

    # ------------------------------------------------------------------ geometry helpers
    def _world_points(self, pts, yaw, pitch, cam):
        R = R_from_yaw_pitch(yaw, pitch)
        uv1 = np.c_[pts, np.ones(len(pts))]
        dc = (self.Kinv @ uv1.T).T                     # OpenCV camera rays
        dr = dc @ _FLIP                                 # Roblox camera rays (x right, y up, z back)
        dw = dr @ R.T
        dw /= np.linalg.norm(dw, axis=1, keepdims=True)
        depth = self.m.cast(cam, dw, max_d=150.0)
        return cam + dw * depth[:, None], np.isfinite(depth)

    def _pnp(self, X, x2, yaw, pitch, cam):
        R = R_from_yaw_pitch(yaw, pitch)
        Rcv = _FLIP @ R.T
        rvec, _ = cv2.Rodrigues(Rcv)
        tvec = -Rcv @ cam
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X.astype(np.float64), x2.astype(np.float64), self.K, None,
                                                 rvec=rvec.copy(), tvec=tvec.reshape(3, 1).copy(),
                                                 useExtrinsicGuess=True, iterationsCount=60, reprojectionError=2.0,
                                                 confidence=0.99, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inl is None or len(inl) < self.min_inliers:
            return None, 0 if inl is None else len(inl)
        Rcv, _ = cv2.Rodrigues(rvec)
        Rn = Rcv.T @ _FLIP
        c = (-Rcv.T @ tvec).ravel()
        y, p = yaw_pitch_from_R(Rn)
        return (y, p, c), len(inl)

    def _project(self, X, yaw, pitch, cam):
        f, cx, cy = self.K[0, 0], self.K[0, 2], self.K[1, 2]
        q = (X - cam) @ R_from_yaw_pitch(yaw, pitch)
        z = -q[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.c_[cx + f * q[:, 0] / z, cy - f * q[:, 1] / z], z

    def _fit(self, X, x2, yaw, pitch, cam, iters=8, huber=2.0, prior_pos=3.0, prior_ang=math.radians(8)):
        """(yaw, pitch, cam) that best project world points X onto pixels x2 (robust Gauss-Newton over yaw, pitch and
        the camera's x/z; height held). Weak priors keep it near the prediction where the points say little."""
        x0 = np.array([yaw, pitch, cam[0], cam[2]], float)
        sd = np.array([prior_ang, prior_ang, prior_pos, prior_pos])
        def resid(x):
            u, z = self._project(X, x[0], x[1], np.array([x[2], cam[1], x[3]]))
            return (u - x2).ravel(), z
        x = x0.copy()
        for _ in range(iters):
            r, z = resid(x)
            r = np.nan_to_num(r, nan=50.0, posinf=50.0, neginf=-50.0)
            J = np.empty((len(r), 4))
            for k, e in enumerate((1e-4, 1e-4, 1e-3, 1e-3)):
                dx = np.zeros(4); dx[k] = e
                J[:, k] = (np.nan_to_num(resid(x + dx)[0], nan=50.0, posinf=50.0, neginf=-50.0) - r) / e
            a = np.abs(r)
            w = np.where(a < huber, 1.0, huber / np.maximum(a, 1e-9))
            JtW = J.T * w
            A = JtW @ J + np.diag(1 / sd ** 2)
            g = JtW @ r + (x - x0) / sd ** 2
            delta = -np.linalg.solve(A, g)
            x += delta
            if np.abs(delta).max() < 1e-4:
                break
        r, z = resid(x)
        res = np.linalg.norm(np.nan_to_num(r.reshape(-1, 2), nan=1e3), axis=1)
        inl = (res < 2.5) & (z > 0.5)
        return (float(x[0]), float(x[1]), np.array([x[2], cam[1], x[3]])), int(inl.sum()), float(np.median(res))

    # ------------------------------------------------------------------ main
    def update(self, canon_bgr, yaw, pitch, cam, t, reset=False):
        """canon_bgr: canonical frame; (yaw, pitch, cam) the tracker's (smoothed) absolute pose. Returns the fused
        pose (yaw, pitch, cam)."""
        g = cv2.cvtColor(canon_bgr, cv2.COLOR_BGR2GRAY)
        if g.shape != (self.H, self.W):
            g = cv2.resize(g, (self.W, self.H), interpolation=cv2.INTER_AREA)
        cam = np.asarray(cam, float)
        geq = self._lut[g]
        stale = self.t is not None and t - self.t > 0.6          # a gap: the last picture is too old to track from
        dt = 0.1 if self.t is None else float(np.clip(t - self.t, 0.01, 1.0))
        self.t = t
        if reset or stale or self.pose is None or self.prev is None:
            self.pose = (yaw, pitch, cam.copy())
            self.prev, self.prev_eq, self.prev_abs = g, geq, (yaw, pitch, cam.copy())
            self.stats = {"ok": False, "inliers": 0}
            return self.pose
        py, pp, pc = self.pose
        new = None
        inl = 0
        self.trans_ok = True
        ay_, ap_, ac_ = self.prev_abs
        # predict this frame's pose with the camera's own recent motion (constant velocity)
        vel_c, vel_y = self.vel if self.vel is not None else (np.zeros(3), 0.0)
        cam_new = pc + vel_c * dt
        cam_new[1] = pc[1] + (cam[1] - ac_[1])              # height: follow the tracker
        y0, p0_ = _wrap(py + vel_y * dt), pp
        # corners where there is light and texture, away from the car
        lit = (cv2.GaussianBlur(self.prev, (0, 0), 3) > self.lit_level).astype(np.uint8) * self.mask
        p0 = cv2.goodFeaturesToTrack(self.prev_eq, self.max_corners, self.quality, 5, mask=lit, blockSize=7)
        self.dbg = {"corners": 0 if p0 is None else len(p0)}
        if p0 is not None and len(p0) >= self.min_inliers:
            a0 = p0[:, 0].astype(np.float64)
            X, hit = self._world_points(a0, py, pp, pc)
            far = ~hit
            if far.any():                                   # nothing within range: a direction, put it far away
                R0 = R_from_yaw_pitch(py, pp)
                dr = ((self.Kinv @ np.c_[a0[far], np.ones(far.sum())].T).T @ _FLIP) @ R0.T
                X[far] = pc + dr / np.linalg.norm(dr, axis=1, keepdims=True) * 500.0
            # where the model says each corner lands after the predicted motion: start the flow search there
            pred, zz = self._project(X, y0, p0_, cam_new)
            okp = (zz > 0.5) & np.all(np.isfinite(pred), axis=1)
            init = np.where(okp[:, None], pred, a0).astype(np.float32)[:, None, :]
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_eq, geq, p0, init.copy(), winSize=(21, 21), maxLevel=2,
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(geq, self.prev_eq, p1, p0.copy(), winSize=(21, 21), maxLevel=2,
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            good = (st1[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm((pb - p0)[:, 0], axis=1) < 1.0) & okp
            self.dbg = {"corners": len(p0), "good": int(good.sum())}
            if good.sum() >= self.min_inliers:
                sol, inl, med = self._fit(X[good], p1[good, 0].astype(np.float64), y0, p0_, cam_new)
                self.dbg.update(inl=inl, med=med)
                if inl >= self.min_inliers and inl >= self.min_ratio * good.sum():
                    if med < self.tight:
                        new = sol                               # tight fit: trust its translation as well
                    else:                                       # loose fit: rotation only, translation from tracker
                        new = (sol[0], sol[1], pc + (cam - ac_))
                        self.trans_ok = False
                else:
                    inl = 0
        ay, ap, ac = self.prev_abs
        if new is None:
            # no visual fix: move with the tracker's own frame-to-frame change
            new = (_wrap(py + _wrap(yaw - ay)), pp + (pitch - ap), pc + (cam - ac))
        else:
            # sanity: a car can't jump; reject absurd PnP solutions
            if np.linalg.norm(new[2] - pc) > 80 * dt + 2 or abs(_wrap(new[0] - py)) > math.radians(120) * dt + 0.05:
                new = (_wrap(py + _wrap(yaw - ay)), pp + (pitch - ap), pc + (cam - ac))
                inl = 0
        # complementary filter: drift correction toward the absolute estimate
        kp = 1 - math.exp(-dt / self.tau_pos)
        ky = 1 - math.exp(-dt / self.tau_yaw)
        kq = 1 - math.exp(-dt / self.tau_pitch)
        fy = _wrap(new[0] + ky * _wrap(yaw - new[0]))
        fp = new[1] + kq * (pitch - new[1])
        fc = new[2] + kp * (cam - new[2])
        if inl > 0:
            v_c = (np.asarray(new[2]) - pc) / dt
            v_y = _wrap(new[0] - py) / dt
        else:
            v_c = (cam - ac) / dt
            v_y = _wrap(yaw - ay) / dt
        if self.vel is None:
            self.vel = (v_c, v_y)
        else:
            self.vel = (0.5 * self.vel[0] + 0.5 * v_c, 0.5 * self.vel[1] + 0.5 * v_y)
        self.pose = (fy, fp, fc)
        self.prev, self.prev_eq, self.prev_abs = g, geq, (yaw, pitch, cam.copy())
        self.stats = {"ok": inl > 0, "inliers": inl, "trans": inl > 0 and self.trans_ok}
        return self.pose
