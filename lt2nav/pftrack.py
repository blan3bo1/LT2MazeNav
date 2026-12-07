"""Two-layer tracker: the graph tracker finds the car anywhere in the maze; a particle filter then follows it precisely.

Why: the graph tracker's belief lives on 4-stud nodes and has one global speed estimate, so in long corridors and on
ramps, where the floor layout looks the same for many studs, its estimate falls behind the car and swims. Its
heading comes straight from the network, so a burst of flipped headings can lock it onto a wrong place.

The local layer (once the graph tracker has a confident fix):
  * particles carry a continuous camera position, floor height and speed along the heading, so the estimate keeps
    moving at the speed it has been moving at where the corridor gives no along-track clue;
  * each frame the network's top-down floor layout is correlated (FFT, 2-stud grid) with the maze floor map in a
    window around the particles, at a few headings around the current one; particles are weighted by the score at
    their own position (bilinear, so the estimate isn't quantised), and the heading is refined to the best-fitting
    one (sub-degree, parabolic);
  * the heading is filtered robustly: a reading far from the prediction is only believed if the floor layout fits
    the map better with it (or, without a fix, once it has persisted), so a burst of flipped readings can't turn
    the estimate around;
  * the graph tracker keeps running as a check (at a lower rate while the local layer is healthy): if it is
    confidently somewhere else for a while, the local layer is re-seeded there (flagged `relocalized`).
Interface: the graph tracker's (pos, yaw, floor, confidence, modes(), update(), ...).
"""
import math
import numpy as np
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter, map_coordinates

from .bev import FloorMap, FWD1, LAT0, RES, BAND, axes
from .camera import R_from_yaw_pitch
from .graphtrack import GraphTracker
from .voxel import X0, Z0, V


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class LocalMatcher:
    """Correlation of the predicted floor layout with the floor map around a point, at a 2-stud grid."""

    def __init__(self, floors=None, half=44.0, clip=3.0, blur=0.7):
        self.floors = (floors if floors is not None else FloorMap().floors)[..., :2].astype(np.float32)
        self.clip, self.blur = clip, blur
        self.rk = int(math.ceil(math.hypot(max(FWD1, 8.0), -LAT0) / V)) + 1    # kernel radius (px) covering the layout
        self.rw = int(round(half / V))                                         # window radius (px) of positions
        o = (np.arange(2 * self.rk + 1) - self.rk) * V
        self.kdx, self.kdz = np.meshgrid(o, o, indexing="ij")
        n = 2 * (self.rk + self.rw) + 1
        self.n = n
        self.fshape = (sfft.next_fast_len(n), sfft.next_fast_len(n))

    def window(self, cx, cz, floor):
        """Signed (+1 floor at this level, -1 not) blurred map around (cx, cz); returns map, origin px."""
        r = self.rk + self.rw
        ix0 = int(round((cx - X0) / V - 0.5)) - r
        iz0 = int(round((cz - Z0) / V - 0.5)) - r
        F = self.floors
        w = np.full((self.n, self.n, F.shape[2]), np.nan, np.float32)
        sx0, sx1 = max(ix0, 0), min(ix0 + self.n, F.shape[0])
        sz0, sz1 = max(iz0, 0), min(iz0 + self.n, F.shape[1])
        if sx1 > sx0 and sz1 > sz0:
            w[sx0 - ix0: sx1 - ix0, sz0 - iz0: sz1 - iz0] = F[sx0:sx1, sz0:sz1]
        with np.errstate(invalid="ignore"):
            b = np.any(np.abs(w - floor) <= BAND, -1).astype(np.float32)
        S = gaussian_filter(2 * b - 1, self.blur)
        return S, ix0, iz0

    def kernel(self, bev_logit, yaw):
        """World-aligned (2rk+1)^2 kernel of clipped floor log-odds, camera at the centre (2-stud cells)."""
        L = np.clip(bev_logit, -self.clip, self.clip)
        fwd, right = axes(yaw)
        f = self.kdx * fwd[0] + self.kdz * fwd[1]
        l = self.kdx * right[0] + self.kdz * right[1]
        r = (FWD1 - f) / RES - 0.5
        c = (l - LAT0) / RES - 0.5
        return map_coordinates(L, [r, c], order=1, mode="constant", cval=0.0)

    def correlate(self, FS, kernels):
        """Correlation maps (one per kernel) over the window's positions: (k, 2rw+1, 2rw+1).
        C[p] = sum_u K(u) S(p + u)."""
        out = []
        for K in kernels:
            Fk = sfft.rfft2(K[::-1, ::-1], s=self.fshape)
            C = sfft.irfft2(FS * Fk, s=self.fshape)
            k2 = 2 * self.rk
            out.append(C[k2: k2 + 2 * self.rw + 1, k2: k2 + 2 * self.rw + 1])
        return np.stack(out)


class HybridTracker:
    """GraphTracker for global (re)localisation + a particle filter for precise local tracking."""

    def __init__(self, beta=0.012, n=400, yaw_steps=(-4.0, -2.0, 0.0, 2.0, 4.0), sd_v=12.0, sd_lat=2.5, sd_al=1.5,
                 v_min=-15.0, v_max=70.0, ll_cap=6.0, global_every=3, lock_conf=0.75, lost_spread=16.0,
                 switch_dist=30.0, switch_time=1.5, yaw_gate=30.0, yaw_persist=4, yaw_margin=0.05, yaw_refine=False,
                 **graph_kw):
        self.g = GraphTracker(**graph_kw)
        self.lm = LocalMatcher()
        self.beta, self.n_p = beta, n
        self.yaw_steps = np.radians(np.asarray(yaw_steps, float))
        self.sd_v, self.sd_lat, self.sd_al = sd_v, sd_lat, sd_al
        self.v_min, self.v_max, self.ll_cap = v_min, v_max, ll_cap
        self.global_every, self.lock_conf, self.lost_spread = global_every, lock_conf, lost_spread
        self.switch_dist, self.switch_time = switch_dist, switch_time
        self.yaw_gate, self.yaw_persist, self.yaw_margin = math.radians(yaw_gate), yaw_persist, yaw_margin
        self.yaw_refine = yaw_refine
        self.rng = np.random.default_rng(0)
        self.reset()

    # ------------------------------------------------------------------ graph-tracker passthrough
    def set_blocked(self, fine_nodes):
        self.g.set_blocked(fine_nodes)

    def entrance_prior(self, **kw):
        return self.g.entrance_prior(**kw)

    def modes(self, **kw):
        return self.g.modes(**kw)

    @property
    def inside(self):
        return self.g.inside

    @property
    def n(self):
        return self.g.n

    @property
    def still(self):
        return getattr(self.g, "still", False)

    @still.setter
    def still(self, v):
        self.g.still = v

    @property
    def parked(self):
        return self.g.parked

    @parked.setter
    def parked(self, v):
        self.g.parked = v

    # ------------------------------------------------------------------ state
    def reset(self, prior=None):
        self.g.reset(prior=prior)
        self.active = False
        self.P = None             # particles: (n, 4) x, z, floor, speed
        self.w = None
        self.pos = None
        self.yaw = self.pitch = self.height = self.floor = None
        self.confidence = 0.0
        self.relocalized = False
        self.lost = True
        self.fine = False
        self.speed = None
        self.t_last = None
        self.yr = None            # robust heading state: (yaw, rate)
        self._cand = None         # (yaw, count) of a persistent heading reading that disagrees with the state
        self._skip = 0
        self._g_dt = 0.0
        self._away = 0.0
        self.fit = 0.0
        self.dbg = {}

    # ------------------------------------------------------------------ particle filter
    def _seed(self, rng):
        """Particles from the graph tracker's belief around its tracked node."""
        g = self.g
        idx = g.g.ball(g.g.pos[g.track], 24.0)
        p = g.belief[idx]
        p = p / p.sum() if p.sum() > 0 else np.full(len(idx), 1.0 / len(idx))
        pick = idx[rng.choice(len(idx), self.n_p, p=p)]
        P = np.empty((self.n_p, 4))
        P[:, 0] = g.g.pos[pick, 0] + rng.uniform(-2.0, 2.0, self.n_p)
        P[:, 2] = g.g.pos[pick, 1]
        P[:, 1] = g.g.pos[pick, 2] + rng.uniform(-2.0, 2.0, self.n_p)
        if g.speed is not None:
            P[:, 3] = np.clip(g.speed + rng.normal(0, 8.0, self.n_p), self.v_min, self.v_max)
        else:
            P[:, 3] = rng.uniform(0.0, 40.0, self.n_p)
        self.P, self.w = P, np.full(self.n_p, 1.0 / self.n_p)
        self.active = True

    def _floor_follow(self, P):
        """Each particle's floor height follows the floor under it (ramps); off the floor (camera over a wall) it
        keeps its height."""
        F = self.lm.floors
        ix = np.clip(((P[:, 0] - X0) / V).astype(int), 0, F.shape[0] - 1)
        iz = np.clip(((P[:, 1] - Z0) / V).astype(int), 0, F.shape[1] - 1)
        col = F[ix, iz]
        with np.errstate(invalid="ignore"):
            d = np.abs(col - P[:, 2:3])
        d = np.where(np.isfinite(d), d, np.inf)
        j = d.argmin(1)
        dj = d[np.arange(len(P)), j]
        ok = dj <= 4.0
        P[ok, 2] = col[np.arange(len(P)), j][ok]
        return P

    def _predict(self, dt, yaw):
        rng = self.rng
        P = self.P
        fwd, right = axes(yaw)
        s = math.sqrt(dt)
        P[:, 3] = np.clip(P[:, 3] + rng.normal(0, self.sd_v * s, len(P)), self.v_min, self.v_max)
        if self.parked:
            P[:, 3] *= 0.2
        a = P[:, 3] * dt + rng.normal(0, self.sd_al * s, len(P))
        lat = rng.normal(0, self.sd_lat * s, len(P))
        P[:, 0] += a * fwd[0] + lat * right[0]
        P[:, 1] += a * fwd[1] + lat * right[1]
        self._floor_follow(P)

    def _lookup(self, C, ix0, iz0, x, z):
        """Bilinear lookup of correlation maps C (k, m, m) at world points; positions outside the window get the
        window's minimum."""
        r = self.lm.rk
        gx = (x - X0) / V - 0.5 - ix0 - r
        gz = (z - Z0) / V - 0.5 - iz0 - r
        m = C.shape[1]
        inside = (gx >= 0) & (gx <= m - 1) & (gz >= 0) & (gz <= m - 1)
        out = np.empty((C.shape[0], len(x)))
        for k in range(C.shape[0]):
            out[k] = map_coordinates(C[k], [gx, gz], order=1, mode="nearest")
            out[k][~inside] = C[k].min()
        return out

    def _measure(self, bev, yaw_cands, weight):
        """Correlate the layout at the candidate headings; weight particles; return per-candidate fit."""
        P = self.P
        cx, cz = float(np.average(P[:, 0], weights=self.w)), float(np.average(P[:, 1], weights=self.w))
        fl = float(np.average(P[:, 2], weights=self.w))
        S, ix0, iz0 = self.lm.window(cx, cz, fl)
        FS = sfft.rfft2(S, s=self.lm.fshape)
        kernels = [self.lm.kernel(bev, y) for y in yaw_cands]
        C = self.lm.correlate(FS, kernels)
        Lk = self._lookup(C, ix0, iz0, P[:, 0], P[:, 1])            # (k, n)
        norm = max(float(np.abs(kernels[0]).sum()), 1e-6)
        fit = (Lk * self.w[None]).sum(1) / norm                    # weighted mean normalised fit per heading
        return Lk, fit, norm

    def _apply(self, L, weight):
        ll = self.beta * L
        ll = np.maximum(ll, ll.max() - self.ll_cap) * weight
        lw = np.log(np.maximum(self.w, 1e-300)) + ll - ll.max()
        w = np.exp(lw - lw.max())
        self.w = w / w.sum()
        ess = 1.0 / float((self.w ** 2).sum())
        if ess < 0.5 * len(self.w):
            self._resample()

    def _resample(self):
        n = len(self.w)
        u = (self.rng.random() + np.arange(n)) / n
        idx = np.minimum(np.searchsorted(np.cumsum(self.w), u), n - 1)
        self.P = self.P[idx].copy()
        self.P[:, 0] += self.rng.normal(0, 0.3, n)
        self.P[:, 1] += self.rng.normal(0, 0.3, n)
        self.w = np.full(n, 1.0 / n)

    # ------------------------------------------------------------------ heading
    def _yaw_predict(self, dt):
        if self.yr is None:
            return None
        y, w = self.yr
        return _wrap(y + w * dt)

    def _yaw_accept(self, y_new, y_pred, dt):
        if self.yr is None or y_pred is None:
            self.yr = (y_new, 0.0)
            return
        d = _wrap(y_new - y_pred)
        y = _wrap(y_pred + 0.65 * d)
        w = 0.6 * self.yr[1] + 0.4 * float(np.clip(_wrap(y - self.yr[0]) / max(dt, 1e-3), -3.0, 3.0))
        self.yr = (y, w)

    # ------------------------------------------------------------------ main
    def update(self, cell_prob, yaw, pitch, height, inside_prob, bev_logit, t, informative=True, weight=1.0):
        dt = 0.15 if self.t_last is None else min(2.0, max(0.02, t - self.t_last))
        self.t_last = t
        self.relocalized = False
        self.pitch = pitch if self.pitch is None else self.pitch + 0.5 * (pitch - self.pitch)
        self.height = height if self.height is None else self.height + 0.4 * (height - self.height)
        y_pred = self._yaw_predict(dt)

        # heading: is the network's reading consistent with the prediction?
        flip = y_pred is not None and abs(_wrap(yaw - y_pred)) > self.yaw_gate
        if flip:
            if self._cand is not None and abs(_wrap(yaw - self._cand[0])) < math.radians(45):
                self._cand = (yaw, self._cand[1] + 1)
            else:
                self._cand = (yaw, 1)
        else:
            self._cand = None

        # the graph tracker: every frame until the local layer is locked, then every few frames as a check
        run_global = (not self.active) or self._skip <= 0 or not informative
        g_yaw = yaw
        if self.active and flip:
            g_yaw = y_pred              # don't feed the check a heading the local layer is still judging
        if self.active and self.speed is not None:
            self.g.speed = max(0.0, self.speed)
        if run_global:
            self._skip = self.global_every - 1
            self.g.update(cell_prob, g_yaw, pitch, height, inside_prob, bev_logit, t, informative=informative,
                          weight=weight)
        else:
            self._skip -= 1

        if not self.active:
            # no local fix: heading = network's, but a sudden swing has to persist a few frames first
            if flip and self._cand[1] < self.yaw_persist and y_pred is not None:
                self._yaw_accept(y_pred, y_pred, dt)
            else:
                self._yaw_accept(yaw, y_pred, dt)
            if self.g.pos is not None and self.g.confidence >= self.lock_conf and self.g.n >= 4 and informative:
                self._seed(self.rng)
                self.relocalized = True
            else:
                return self._from_global()

        # ---- local layer
        if not informative:
            self._yaw_accept(y_pred if y_pred is not None else yaw, y_pred, dt)
            self._predict(dt, self.yr[0])
            return self._summarise(dt)
        base = y_pred if (flip and y_pred is not None) else yaw
        steps = self.yaw_steps if self.yaw_refine else np.zeros(1)
        cands = [_wrap(base + s) for s in steps]
        if flip and y_pred is not None:
            cands += [_wrap(yaw + s) for s in steps]
        self._predict(dt, base)
        Lk, fit, norm = self._measure(bev_logit, cands, weight)
        ns = len(steps)
        k0 = int(np.argmax(fit[:ns]))
        best = fit[:ns]
        choose_alt = False
        if flip and y_pred is not None:
            alt = fit[ns:]
            # the network's new heading wins if the floor layout fits clearly better with it, or if it has
            # persisted (and fits no worse)
            if alt.max() > best.max() + self.yaw_margin or (self._cand[1] >= self.yaw_persist * 2 and alt.max() >= best.max()):
                choose_alt = True
        if choose_alt:
            k0 = int(np.argmax(fit[ns:]))
            sel = fit[ns:]
            ybase = yaw
            Lsel = Lk[ns:]
            self._cand = None
        else:
            sel = best
            ybase = base
            Lsel = Lk[:ns]
        # sub-step heading from the fit curve
        dy = steps[k0]
        if 0 < k0 < ns - 1:
            a, b, c = sel[k0 - 1], sel[k0], sel[k0 + 1]
            den = a - 2 * b + c
            if den < 0:
                dy += float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) * (steps[1] - steps[0])
        y_meas = _wrap(ybase + dy)
        if choose_alt:
            self.yr = (y_meas, 0.0)
        else:
            self._yaw_accept(y_meas, y_pred if y_pred is not None else y_meas, dt)
        self.fit = 0.8 * self.fit + 0.2 * float(sel[k0]) if self.fit else float(sel[k0])
        self._apply(Lsel[k0], weight)
        return self._summarise(dt)

    def _from_global(self):
        g = self.g
        self.active = False
        self.fine = False
        if g.pos is None:
            self.pos = None
            return None
        self.pos = g.pos.copy()
        self.floor = g.floor
        self.yaw = self.yr[0] if self.yr is not None else g.yaw
        self.confidence = g.confidence
        self.lost = g.lost
        self.relocalized = self.relocalized or g.relocalized
        self.speed = g.speed
        return self.pose()

    def _summarise(self, dt):
        P, w = self.P, self.w
        mx, mz = float(np.average(P[:, 0], weights=w)), float(np.average(P[:, 1], weights=w))
        fl = float(np.average(P[:, 2], weights=w))
        d = np.hypot(P[:, 0] - mx, P[:, 1] - mz)
        spread = float(np.sqrt(np.average(d ** 2, weights=w)))
        near = float(w[d < 8.0].sum())
        self.speed = float(np.average(P[:, 3], weights=w))
        g = self.g
        # cross-check with the graph tracker: confidently and persistently elsewhere -> re-seed there
        if g.pos is not None and g.confidence > 0.8 and np.hypot(g.pos[0] - mx, g.pos[2] - mz) > self.switch_dist:
            self._away += dt
        else:
            self._away = 0.0
        if self._away >= self.switch_time or spread > self.lost_spread:
            self._away = 0.0
            self.active = False
            if g.pos is not None and g.confidence >= self.lock_conf:
                self._seed(self.rng)
                self.relocalized = True
                return self._summarise(dt)
            return self._from_global()
        self.yaw = self.yr[0]
        self.floor = fl
        new = np.array([mx, fl + (self.height or 0.0), mz])
        self.pos = new
        self.confidence = float(np.clip(near * min(1.0, 0.5 + g.confidence), 0.0, 1.0)) if g.confidence > 0.05 else near * 0.5
        self.lost = self.confidence < 0.3
        self.fine = True
        self.dbg = {"spread": spread, "fit": self.fit, "speed": self.speed}
        return self.pose()

    def pose(self):
        if self.pos is None:
            return None
        return R_from_yaw_pitch(self.yaw, self.pitch), self.pos.copy()
