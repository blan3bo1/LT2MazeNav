"""Robust heading: the network's heading reading with its occasional swings filtered out.

The network's heading is usually right to a degree or two, but in places it saw little of in training it can swing
by 90-180 degrees for a handful of frames while the picture hardly changes. A camera can't turn like that between
frames, and a wrong heading makes the tracker match the walls the wrong way round (and lock onto a wrong place).

A reading far from the predicted heading is held off until it has persisted for a moment (a real fast camera turn,
or the prediction itself was wrong). Optionally (use_fit) a clearly better floor-layout fit at a confident position
takes it at once; that measured worse on the test drives, so it is off by default.
The engine uses this when the driving keys are unknown; with keys its motion model gives the better prediction.
Unlike the engine's earlier gate, the held heading never wins a disagreement for long: a persistent reading always
takes over, so a wrong held heading can't lock itself in.
"""
import math
import numpy as np
import scipy.fft as sfft


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class RobustYaw:
    def __init__(self, gate_deg=35.0, persist_frames=3, persist_time=0.35, cand_tol_deg=35.0, margin=0.04,
                 max_rate=4.0, max_hold=2.0, use_fit=False):
        self.gate = math.radians(gate_deg)
        self.persist_frames, self.persist_time = persist_frames, persist_time
        self.cand_tol = math.radians(cand_tol_deg)
        self.margin, self.max_rate, self.max_hold = margin, max_rate, max_hold
        # deciding by the layout fit at the tracked spot measured worse on the test drives: at a slightly wrong fix
        # the fit can favour the held (wrong) heading and keep it, so it is off by default
        self.use_fit = use_fit
        self._lm = None
        self.reset()

    def reset(self):
        self.y = None           # filtered heading
        self.w = 0.0            # heading rate (rad/s)
        self.t = None
        self.cand = None        # [yaw, frames, t_first]
        self.held = False
        self.n_held = 0

    def _matcher(self):
        if self._lm is None:
            from .pftrack import LocalMatcher
            self._lm = LocalMatcher(half=2.0)
        return self._lm

    def fit(self, bev, x, z, floor, yaws):
        """Normalised fit of the layout to the map at (x, z) for each heading."""
        lm = self._matcher()
        S, _, _ = lm.window(x, z, floor)
        FS = sfft.rfft2(S, s=lm.fshape)
        ks = [lm.kernel(bev, y) for y in yaws]
        C = lm.correlate(FS, ks)
        return [float(c[lm.rw, lm.rw]) / max(float(np.abs(k).sum()), 1e-6) for c, k in zip(C, ks)]

    def _accept(self, y, t, dt):
        if self.y is None or dt is None:
            self.y, self.w = y, 0.0
        else:
            y_pred = _wrap(self.y + self.w * dt)
            d = _wrap(y - y_pred)
            new = _wrap(y_pred + 0.7 * d)
            rate = _wrap(new - self.y) / max(dt, 1e-3)
            self.w = float(np.clip(0.6 * self.w + 0.4 * rate, -self.max_rate, self.max_rate))
            self.y = new
        self.t = t

    def __call__(self, yaw, t, bev=None, fix=None):
        """yaw: network reading; fix: (x, z, floor) of a confident position, or None. Returns the heading to use."""
        dt = None if self.t is None else float(np.clip(t - self.t, 1e-3, 1.0))
        self.held = False
        if self.y is None:
            self._accept(yaw, t, None)
            return yaw
        y_pred = _wrap(self.y + self.w * dt)
        if abs(_wrap(yaw - y_pred)) <= self.gate:
            self.cand = None
            self.n_held = 0
            self._accept(yaw, t, dt)
            return yaw
        # far from the prediction
        if self.cand is not None and abs(_wrap(yaw - self.cand[0])) <= self.cand_tol:
            self.cand = [yaw, self.cand[1] + 1, self.cand[2], self.cand[3]]
        else:
            self.cand = [yaw, 1, t, t if self.cand is None else self.cand[3]]
        take = ((self.cand[1] >= self.persist_frames and t - self.cand[2] >= self.persist_time - 1e-6)
                or t - self.cand[3] >= self.max_hold)       # never hold a heading against the network for long
        if not take and self.use_fit and fix is not None and bev is not None:
            try:
                f_new, f_old = self.fit(bev, fix[0], fix[1], fix[2], [yaw, y_pred])
                if f_new > f_old + self.margin:
                    take = True
                elif f_old > f_new + self.margin:
                    self.cand[2] = t      # the map says the held heading is right: restart the persistence clock
                    self.cand[1] = 1
            except Exception:  # noqa: BLE001
                pass
        if take:
            self.cand = None
            self.n_held = 0
            self.y, self.w, self.t = yaw, 0.0, t
            return yaw
        self.held = True
        self.n_held += 1
        self.t = t
        self.y = y_pred
        return y_pred
