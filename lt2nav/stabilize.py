"""Make the AR guidance stay put in the world.

- OneEuro filters smooth the camera pose: heavy smoothing when it is nearly still (kills jitter), light when it
  moves fast (keeps up with camera turns). Their velocity estimates let the overlay extrapolate the pose between
  network updates, so the ribbon is redrawn at display rate instead of jumping 5 times a second.
- RouteAnchor keeps ONE world-space route polyline. Each frame the car is projected onto it and the part already
  driven is trimmed; it is only re-planned when the car leaves it. The ribbon is therefore a fixed object in the
  maze, and only the camera moves relative to it.
- ShowHysteresis turns the per-frame "is guidance trustworthy" decision into a steady on/off with fade.
"""
import math
from pathlib import Path
import collections
import os
import numpy as np

from .paths import RES


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class OneEuro:
    """1-euro filter (Casiez et al. 2012) for a scalar or angle. min_cutoff in Hz, beta per unit/s."""

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0, angle=False):
        self.min_cutoff, self.beta, self.d_cutoff, self.angle = min_cutoff, beta, d_cutoff, angle
        self.reset()

    def reset(self):
        self.x = None
        self.dx = 0.0
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.t, self.dx = float(x), t, 0.0
            return self.x
        dt = max(1e-3, t - self.t)
        self.t = t
        diff = _wrap(x - self.x) if self.angle else x - self.x
        dx = diff / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = self.dx + a_d * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = self.x + a * diff
        if self.angle:
            self.x = _wrap(self.x)
        return self.x

    def predict(self, t, max_ahead=0.25):
        """Value extrapolated to time t with the filtered velocity (bounded)."""
        if self.x is None:
            return None
        h = float(np.clip(t - self.t, 0.0, max_ahead))
        v = self.x + self.dx * h
        return _wrap(v) if self.angle else v


class PoseSmoother:
    def __init__(self):
        # light smoothing: at 5-10 updates/s heavier filtering adds more lag error than it removes noise
        # (tools/eval_engine.py --cut sweep: registration error fell steadily as smoothing was reduced)
        self.yaw = OneEuro(min_cutoff=4.0, beta=0.6, d_cutoff=1.0, angle=True)
        self.pitch = OneEuro(min_cutoff=2.0, beta=0.3)
        self.height = OneEuro(min_cutoff=1.0, beta=0.05)
        self.x = OneEuro(min_cutoff=5.0, beta=0.04)
        self.z = OneEuro(min_cutoff=5.0, beta=0.04)
        self.floor = OneEuro(min_cutoff=3.0, beta=0.05)

    def reset(self):
        for f in (self.yaw, self.pitch, self.height, self.x, self.z, self.floor):
            f.reset()

    def update(self, yaw, pitch, height, x, z, floor, t):
        return dict(yaw=self.yaw(yaw, t), pitch=self.pitch(pitch, t), height=self.height(height, t),
                    x=self.x(x, t), z=self.z(z, t), floor=self.floor(floor, t), t=t)

    NAMES = ("yaw", "pitch", "height", "x", "z", "floor")

    def snapshot(self):
        """Frozen copy of the filter states (safe to use from another thread)."""
        if self.yaw.x is None:
            return None
        return {k: (getattr(self, k).x, getattr(self, k).dx, getattr(self, k).t) for k in self.NAMES}

    @staticmethod
    def predict_snapshot(snap, t, max_ahead=0.25):
        """Pose extrapolated to time t; height and floor are held (they change slowly and noisily)."""
        if snap is None:
            return None
        out = {"t": t}
        for k, (x, dx, t0) in snap.items():
            if k in ("height", "floor"):
                out[k] = x
                continue
            v = x + dx * float(np.clip(t - t0, 0.0, max_ahead))
            out[k] = _wrap(v) if k == "yaw" else v
        return out

    def predict(self, t, max_ahead=0.25):
        return self.predict_snapshot(self.snapshot(), t, max_ahead)


def _project_on(poly, p, lo, hi):
    """Closest point to p on poly[lo:hi] segments: (segment index, foot point, distance)."""
    a = poly[lo:hi - 1]
    b = poly[lo + 1:hi]
    ab = b - a
    w = np.array([1.0, 2.0, 1.0])            # height mismatches count double (stacked levels)
    t = np.clip(((p - a) * ab * w).sum(1) / np.maximum((ab * ab * w).sum(1), 1e-9), 0, 1)
    foot = a + ab * t[:, None]
    d = np.sqrt((((foot - p) ** 2) * w).sum(1))
    k = int(np.argmin(d))
    return lo + k, foot[k], float(d[k])


class RouteAnchor:
    def __init__(self, router, off_route=12.0, window=16, back=5):
        # window: how far (in ~3-stud route points) the car may advance along the route per update. Kept short so
        # a route that doubles back past itself can't snap onto its later leg through the wall in between.
        self.router, self.off_route, self.window, self.back = router, off_route, window, back
        self.reset()

    def reset(self):
        self.full = None
        self.key = None
        self.idx = 0
        self.replans = 0

    def update(self, car, door, dest, ahead=400.0):
        """World-space route from the car's projection onto the anchored route; None if no route today."""
        key = (door, dest)
        car = np.asarray(car, float)
        if self.full is not None and key == self.key and len(self.full) >= 2:
            lo = max(0, self.idx - self.back)
            hi = min(len(self.full), self.idx + self.window)
            if hi - lo >= 2:
                j, foot, d = _project_on(self.full, car, lo, hi)
                if d <= self.off_route:
                    self.idx = j
                    return self._ahead(foot, j, ahead)
        r = self.router.route(car, door, dest)
        self.key = key
        self.idx = 0
        if r is None or len(r) < 2:
            self.full = None
            return None
        self.full = r
        self.replans += 1
        j, foot, _ = _project_on(self.full, car, 0, min(len(r), 3 * self.window))
        self.idx = j
        return self._ahead(foot, j, ahead)

    def _ahead(self, foot, j, ahead):
        pts = np.vstack([foot[None], self.full[j + 1:]])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        n = int(np.searchsorted(s, ahead)) + 1
        return pts[: max(2, n)]


class ShowHysteresis:
    """on after `on` good frames in a row, off after `off` bad frames in a row (or immediately when forced)."""

    def __init__(self, on=2, off=4):
        self.on_n, self.off_n = on, off
        self.reset()

    def reset(self):
        self.showing = False
        self.good = self.bad = 0

    def __call__(self, ok, force_off=False):
        if force_off:
            self.showing = False
            self.good = self.bad = 0
            return False
        if ok:
            self.good += 1
            self.bad = 0
        else:
            self.bad += 1
            self.good = 0
        if not self.showing and self.good >= self.on_n:
            self.showing = True
        elif self.showing and self.bad >= self.off_n:
            self.showing = False
        return self.showing


# ------------------------------------------------------------------------------------------------ motion filter
class _State:
    """x / dx / t, the interface the drawing and the autopilot read (same as OneEuro's)."""

    def __init__(self):
        self.x, self.dx, self.t = None, 0.0, None


class _MotionNet:
    """Learned key -> motion step (tools/train_motion.py): (speed, turn rate, keys now / last 0.3 s / last 1 s) ->
    change in speed and turn rate over 0.1 s. Longer steps are taken in 0.1 s pieces."""

    PATH = RES / "models" / "motion.npz"

    def __init__(self, W):
        self.W = W
        self.step_dt = float(W.get("dt", 0.1))

    @classmethod
    def load(cls):
        try:
            z = np.load(cls.PATH)
            return cls({k: z[k] for k in z.files if k != "feats"})
        except (OSError, KeyError, ValueError):
            return None

    def _g(self, x):
        W = self.W
        h = np.tanh(((x - W["mu"]) / W["sd"]) @ W["W0"].T + W["b0"])
        h = np.tanh(h @ W["W1"].T + W["b1"])
        return h @ W["W2"].T + W["b2"]

    def _delta(self, f):
        W = self.W
        if "mirror" in W:          # steering left mirrors steering right exactly (as trained)
            a, b = self._g(f), self._g(f * W["mirror"])
            return np.array([(a[0] + b[0]) / 2, (a[1] - b[1]) / 2]) * W["dsd"]
        return self._g(f) * W["dsd"]

    def advance(self, s, w, thr, steer, means, dt):
        left = dt
        lo, hi = self.W.get("s_lim", (-25.0, 45.0))
        wl = float(self.W.get("w_lim", 2.5))
        while left > 1e-4:
            h = min(self.step_dt, left)
            d = self._delta(np.array([s, w, thr, steer, *means], float))
            s = float(np.clip(s + d[0] * h / self.step_dt, lo, hi))
            w = float(np.clip(w + d[1] * h / self.step_dt, -wl, wl))
            left -= h
        return s, w


class MotionFilter:
    """Camera pose Kalman filter with a car motion model, so measurement noise is smoothed without lagging.

    - yaw: (yaw, yaw rate). With driving-key input the yaw rate relaxes toward gain * steer * speed factor (gain
      learned online) and needs little process noise; without key input it is a freer random walk.
    - position: (x, z, vx, vz), constant velocity. Velocity changes mostly along the heading (throttle / brake)
      and little sideways; with key input it relaxes toward top_speed * throttle along the heading (top speed
      learned online). Measurements are trusted more across the corridor than along it.
    - parked (no driving keys held for a moment, or the picture not changing): rates decay to zero and the
      process noise nearly vanishes, so the pose holds still instead of jittering with the network noise.
    - an innovation far outside the expected spread is down-weighted; several in a row reset the filter onto the
      measurement (the car really is somewhere else).
    pitch / camera height / floor keep light one-euro smoothing.
    """

    NAMES = ("yaw", "pitch", "height", "x", "z", "floor")

    # max_corr: a correction never moves the drawn pose faster than 60 studs/s (+1 stud per frame), so a jump of
    # the tracked position glides over a few frames instead of teleporting the arrows. (Heavier smoothing via the
    # noise terms looked calmer in hindsight metrics but lagged ~1.3 studs behind the car: tools/eval_filter.py.)
    def __init__(self, sd_yaw=math.radians(3.0), sd_along=3.0, sd_lat=1.5, cam_lag=0.35, tau_w=0.3, tau_v=0.8,
                 q_w_drive=0.5, q_w_steer=1.5, q_w_free=6.0, q_a_drive=10.0, q_l_drive=5.0, q_free=30.0,
                 q_park=0.05, park_after=0.4, gain0=-1.0, top0=16.0, gate=3.0, reset_after=3, coast_tau=1.5,
                 motion=None, max_corr=60.0):
        self.sd_yaw, self.sd_along, self.sd_lat = sd_yaw, sd_along, sd_lat
        self.cam_lag, self.tau_w, self.tau_v = cam_lag, tau_w, tau_v
        self.q_w_drive, self.q_w_steer, self.q_w_free = q_w_drive, q_w_steer, q_w_free
        self.q_a_drive, self.q_l_drive, self.q_free, self.q_park = q_a_drive, q_l_drive, q_free, q_park
        self.park_after, self.gate, self.reset_after = park_after, gate, reset_after
        self.gain, self.top = gain0, top0
        self.coast_tau = coast_tau
        self.max_corr = max_corr      # studs/s: cap on how fast a correction may move the drawn pose (0: none)
        # how the keys move the car: the "hand" rules (gain / top speed re-learned online for whatever car is driven)
        # or, experimentally, the "learned" model (models/motion.npz, tools/train_motion.py: better open-loop dead
        # reckoning on the pickup it was trained on, but it can't adapt to another car). LT2_MOTION=learned to try it.
        motion = motion or os.environ.get("LT2_MOTION", "hand")
        self.net = _MotionNet.load() if motion == "learned" else None
        self._khist = collections.deque()          # (t, thr, steer) of recent key duty, for the learned model
        self._gn = self._gd = self._tn = self._td = 0.0
        self.pitch = OneEuro(min_cutoff=2.0, beta=0.3)
        self.height = OneEuro(min_cutoff=1.0, beta=0.05)
        self.floor = OneEuro(min_cutoff=3.0, beta=0.05)
        self.yaw, self.x, self.z = _State(), _State(), _State()
        self.reset()

    def reset(self):
        self.Y = None          # [yaw, w]
        self.P = None          # [x, z, vx, vz]
        self.t = None
        self.quiet_since = None
        self.parked = False
        self.n_out_y = self.n_out_p = 0
        for f in (self.pitch, self.height, self.floor):
            f.reset()
        self.yaw.x = self.x.x = self.z.x = None

    def _init(self, yaw, x, z, t):
        self.Y = np.array([yaw, 0.0]); self.PY = np.diag([self.sd_yaw ** 2, 0.5 ** 2])
        self.P = np.array([x, z, 0.0, 0.0]); self.PP = np.diag([self.sd_lat ** 2, self.sd_lat ** 2, 15.0 ** 2, 15.0 ** 2])
        self.t = t

    def _heading(self):
        return self.Y[0] + float(np.clip(self.cam_lag * self.Y[1], -0.8, 0.8))   # the car's heading leads the camera

    def _predict(self, dt, keys):
        th, w = self.Y
        known = keys is not None
        thr = keys["thr"] if known else 0.0
        steer = keys["steer"] if known else 0.0
        v = self.P[2:].copy()
        hd = self._heading()
        fwd = np.array([-math.sin(hd), -math.cos(hd)]); rgt = np.array([math.cos(hd), -math.sin(hd)])
        if self.parked:
            a_w = a_v = 1.0 - math.exp(-dt / 0.15)
            w_t, v_t = 0.0, np.zeros(2)
            qw, qa, ql = self.q_park * 0.2, self.q_park, self.q_park
        elif known:
            s = float(v @ fwd)
            a_w = 1.0 - math.exp(-dt / self.tau_w)
            a_v = 1.0 - math.exp(-dt / self.tau_v)
            if self.net is not None:
                # learned: speed and turn rate after dt from the current ones and the recent keys; the result is
                # written as the "target" of a full step so the update below lands exactly on it
                s2, w2n = self.net.advance(s, w, thr, steer, self._key_means(), dt)
                lat = float(v @ rgt) * math.exp(-dt / 0.3)          # no sliding: sideways speed dies out
                w_t, a_w = w2n, 1.0
                v_t, a_v = fwd * s2 + rgt * lat, 1.0
            else:
                # steering right (D, steer > 0) turns right, i.e. the yaw *decreases*: gain is negative
                sf = float(np.clip(abs(s) / 8.0, 0.0, 1.0)) * (1.0 if s >= -0.5 else -1.0)
                w_t = self.gain * steer * sf
                # along the heading: toward top * throttle (coasting when no throttle); sideways: decays (no sliding)
                s_t = self.top * thr if abs(thr) > 0.02 else s * math.exp(-dt / self.coast_tau)
                v_t = fwd * s_t
            qw = self.q_w_steer if abs(steer) > 0.05 else self.q_w_drive
            qa, ql = self.q_a_drive, self.q_l_drive
        else:
            w_t, v_t, a_w, a_v = w, v, 0.0, 0.0
            qw, qa, ql = self.q_w_free, self.q_free, self.q_free
        w2 = w + a_w * (w_t - w)
        self.Y = np.array([_wrap(th + 0.5 * (w + w2) * dt), w2])
        if a_w >= 1.0:                                       # learned step: covariance as for the rules
            a_w = 1.0 - math.exp(-dt / self.tau_w)
        F = np.array([[1.0, dt * (1 - 0.5 * a_w)], [0.0, 1 - a_w]])
        self.PY = F @ self.PY @ F.T + np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * qw ** 2
        v2 = v + a_v * (v_t - v)
        self.P = np.concatenate([self.P[:2] + 0.5 * (v + v2) * dt, v2])
        if a_v >= 1.0:
            a_v = 1.0 - math.exp(-dt / self.tau_v)
        Fp = np.eye(4); Fp[0, 2] = Fp[1, 3] = dt * (1 - 0.5 * a_v); Fp[2, 2] = Fp[3, 3] = 1 - a_v
        Qa = (np.outer(fwd, fwd) * qa ** 2 + np.outer(rgt, rgt) * ql ** 2)
        Qp = np.block([[Qa * dt ** 3 / 3, Qa * dt ** 2 / 2], [Qa * dt ** 2 / 2, Qa * dt]])
        self.PP = Fp @ self.PP @ Fp.T + Qp

    def _learn(self, keys, dt):
        """Online gain / top-speed fit from the filter's own rates while the keys are held."""
        if keys is None or self.parked:
            return
        hd = self._heading()
        s = float(self.P[2:] @ np.array([-math.sin(hd), -math.cos(hd)]))
        w = self.Y[1]
        u = keys["steer"] * float(np.clip(abs(s) / 8.0, 0, 1))
        k = math.exp(-dt / 20.0)
        if abs(u) > 0.3:
            self._gn = k * self._gn + w * u; self._gd = k * self._gd + u * u
            if self._gd > 2.0:
                self.gain = float(np.clip(self._gn / self._gd, -3.0, -0.1))
        if keys["thr"] > 0.6:
            self._tn = k * self._tn + s * keys["thr"]; self._td = k * self._td + keys["thr"] ** 2
            if self._td > 3.0:
                self.top = float(np.clip(self._tn / self._td, 4.0, 60.0))

    def _note_keys(self, keys, t):
        if keys is None:
            self._khist.clear()
            return
        self._khist.append((t, float(keys["thr"]), float(keys["steer"])))
        while self._khist and t - self._khist[0][0] > 1.05:
            self._khist.popleft()

    def _key_means(self):
        """Mean throttle / steer duty over the last 0.3 s and 1 s (thr3, steer3, thr10, steer10)."""
        if not self._khist:
            return 0.0, 0.0, 0.0, 0.0
        t1 = self._khist[-1][0]
        out = []
        for span in (0.3, 1.0):
            sel = [(a, b) for (tt, a, b) in self._khist if t1 - tt <= span + 1e-6]
            out += [sum(a for a, _ in sel) / len(sel), sum(b for _, b in sel) / len(sel)]
        return out[0], out[1], out[2], out[3]

    def update(self, yaw, pitch, height, x, z, floor, t, keys=None, still=False):
        self._note_keys(keys, t)
        out_pitch, out_h, out_f = self.pitch(pitch, t), self.height(height, t), self.floor(floor, t)
        # parked = the picture isn't changing and (when known) no driving key is held: a car coasts on for a second
        # or more after the keys are released, so key silence alone doesn't mean it stopped
        quiet = still and (keys is None or (abs(keys["thr"]) < 0.02 and abs(keys["steer"]) < 0.02))
        if quiet:
            self.quiet_since = self.quiet_since if self.quiet_since is not None else t
        else:
            self.quiet_since = None
        if self.Y is None:
            self._init(yaw, x, z, t)
        else:
            dt = float(np.clip(t - self.t, 1e-3, 0.5))
            self.t = t
            self.parked = self.quiet_since is not None and t - self.quiet_since >= self.park_after
            self._predict(dt, keys)
            # yaw measurement (robust)
            v = _wrap(yaw - self.Y[0])
            S = self.PY[0, 0] + self.sd_yaw ** 2
            out_y = v * v > self.gate ** 2 * S
            r = self.sd_yaw ** 2 * (v * v / (self.gate ** 2 * S) if out_y else 1.0)
            K = self.PY[:, 0] / (self.PY[0, 0] + r)
            self.Y = self.Y + K * v; self.Y[0] = _wrap(self.Y[0])
            self.PY = self.PY - np.outer(K, self.PY[0, :])
            # position measurement: anisotropic in the heading frame, robust
            hd = self.Y[0]
            fwd = np.array([-math.sin(hd), -math.cos(hd)]); rgt = np.array([math.cos(hd), -math.sin(hd)])
            Rm = np.outer(fwd, fwd) * self.sd_along ** 2 + np.outer(rgt, rgt) * self.sd_lat ** 2
            H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1.0
            inn = np.array([x, z]) - self.P[:2]
            S = H @ self.PP @ H.T + Rm
            m2 = float(inn @ np.linalg.solve(S, inn))
            out_p = m2 > self.gate ** 2 * 2
            if out_p:
                Rm = Rm * (m2 / (self.gate ** 2 * 2))
                S = H @ self.PP @ H.T + Rm
            K = self.PP @ H.T @ np.linalg.inv(S)
            dP = K @ inn
            step = float(np.hypot(dP[0], dP[1]))
            lim = self.max_corr * dt + 1.0
            if self.max_corr > 0 and step > lim:
                dP = dP * (lim / step)      # glide onto a far-off measurement over a few frames, never teleport
            self.P = self.P + dP
            self.PP = (np.eye(4) - K @ H) @ self.PP
            self.n_out_y = self.n_out_y + 1 if out_y else 0
            self.n_out_p = self.n_out_p + 1 if out_p else 0
            if self.n_out_y >= self.reset_after or self.n_out_p >= self.reset_after:
                # consistently somewhere else: loosen up so the next frames pull it over quickly (not a jump)
                if self.n_out_y >= self.reset_after:
                    self.PY += np.diag([(3 * self.sd_yaw) ** 2, 1.0])
                if self.n_out_p >= self.reset_after:
                    self.PP += np.diag([25.0, 25.0, 100.0, 100.0])
                self.n_out_y = self.n_out_p = 0
            else:
                self._learn(keys, dt)
        self.yaw.x, self.yaw.dx, self.yaw.t = float(self.Y[0]), float(self.Y[1]), t
        self.x.x, self.x.dx, self.x.t = float(self.P[0]), float(self.P[2]), t
        self.z.x, self.z.dx, self.z.t = float(self.P[1]), float(self.P[3]), t
        return dict(yaw=self.yaw.x, pitch=out_pitch, height=out_h, x=self.x.x, z=self.z.x, floor=out_f, t=t)

    def coast(self, t, keys):
        """No usable measurement (tracking dropped): dead-reckon from the motion model and the keys. Returns the
        pose like update(), and the distance travelled in this step."""
        if self.Y is None:
            return None, 0.0
        self._note_keys(keys, t)
        dt = float(np.clip(t - self.t, 1e-3, 0.5))
        self.t = t
        self.parked = False
        x0 = self.P[:2].copy()
        self._predict(dt, keys)
        hd = self._heading()
        self.yaw.x, self.yaw.dx, self.yaw.t = float(self.Y[0]), float(self.Y[1]), t
        self.x.x, self.x.dx, self.x.t = float(self.P[0]), float(self.P[2]), t
        self.z.x, self.z.dx, self.z.t = float(self.P[1]), float(self.P[3]), t
        for f in (self.pitch, self.height, self.floor):
            f.t = t
        return (dict(yaw=self.yaw.x, pitch=self.pitch.x, height=self.height.x, x=self.x.x, z=self.z.x,
                     floor=self.floor.x, t=t), float(np.linalg.norm(self.P[:2] - x0)))

    def snapshot(self):
        if self.yaw.x is None:
            return None
        return {k: (getattr(self, k).x, getattr(self, k).dx, getattr(self, k).t) for k in self.NAMES}

    def predict(self, t, max_ahead=0.25):
        return PoseSmoother.predict_snapshot(self.snapshot(), t, max_ahead)
