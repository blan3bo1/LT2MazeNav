"""Make the AR guidance stay put in the world.

- OneEuro filters smooth the camera pose: heavy smoothing when it is nearly still (kills jitter), light when it
  moves fast (keeps up with camera turns). Their velocity estimates let the overlay extrapolate the pose between
  camera fits, so the ribbon is redrawn at display rate instead of jumping with each fit.
- RouteAnchor keeps ONE world-space route polyline. Each frame the car is projected onto it and the part already
  driven is trimmed; it is only re-planned when the car leaves it. The ribbon is therefore a fixed object in the
  maze, and only the camera moves relative to it.
- ShowHysteresis turns the per-frame "is guidance trustworthy" decision into a steady on/off with fade.
"""
import math
import numpy as np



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
