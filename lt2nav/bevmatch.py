"""Localise by matching the predicted top-down layout against the maze floor map, and track over time.

GridTracker keeps a belief over a 4-stud x/z grid of camera positions. Each frame:
  predict  - blur the belief by how far the car can move since the last frame
  correct  - multiply by the layout-match likelihood (and, weakly, the network's position-cell probabilities)
The layout match is a cross-correlation of the predicted floor logits (rotated to world axes using the
predicted heading) with the floor map of every height band, done with FFTs.
"""
import math
import numpy as np
import scipy.fft as sfft
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates, convolve

from .bev import FloorMap, GRID, RES, FWD1, LAT0, axes
from .camera import R_from_yaw_pitch
from .cells import load_cells, CELL, LEVEL_SPLIT_Y
from .voxel import X0, Z0, V

RM = 4.0             # match grid resolution (studs)
KR = 16              # kernel radius in match pixels (covers +-64 studs)
BAND_STEP = 8.0
BAND_HALF = 12.0
import os as _os
FFT_WORKERS = int(_os.environ.get("LT2_FFT_WORKERS", "2"))   # all cores (-1) costs more CPU in total for little gain


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class LayoutMatcher:
    def __init__(self):
        fm = FloorMap()
        f = fm.floors  # (1280, 680, 4) at 2 studs
        s = int(RM / V)
        nx, nz = f.shape[0] // s, f.shape[1] // s
        f = f[: nx * s, : nz * s].reshape(nx, s, nz, s, 4).transpose(0, 2, 1, 3, 4).reshape(nx, nz, -1)
        fin = f[np.isfinite(f)]
        self.levels = np.arange(np.floor(fin.min() / BAND_STEP) * BAND_STEP, fin.max() + BAND_STEP, BAND_STEP)
        with np.errstate(invalid="ignore"):
            maps = np.stack([np.any(np.abs(f - b) <= BAND_HALF, -1) for b in self.levels]).astype(np.float32)
            near = np.stack([np.any(np.abs(f - b) <= BAND_STEP / 2, -1) for b in self.levels])
        # where can a camera be for each band: within ~12 studs of floor at that level
        st = np.ones((7, 7), bool)
        self.valid = np.stack([binary_dilation(n, st) for n in near])          # (B, nx, nz)
        keep = self.valid.reshape(len(self.levels), -1).any(1)
        self.levels, maps, self.valid = self.levels[keep], maps[keep], self.valid[keep]
        self.nx, self.nz = nx, nz
        self.shape = (nx + 2 * KR + 1, nz + 2 * KR + 1)
        # single precision: half the work of double, and far more precise than the layout prediction itself
        self.maps = maps
        self._Fm = None
        # per band: the map cropped to where that band has floor (9% of the full-map work over all bands)
        self.crops = []
        for b in range(len(self.levels)):
            v = self.valid[b]
            xs, zs = np.flatnonzero(v.any(1)), np.flatnonzero(v.any(0))
            # positions where a camera can be on this band, widened by the kernel radius: every map pixel any of
            # their correlations reads
            x0, x1 = max(int(xs[0]) - KR, 0), min(int(xs[-1]) + 1 + KR, nx)
            z0, z1 = max(int(zs[0]) - KR, 0), min(int(zs[-1]) + 1 + KR, nz)
            shp = (sfft.next_fast_len(x1 - x0 + 2 * KR + 1, True), sfft.next_fast_len(z1 - z0 + 2 * KR + 1, True))
            F = sfft.rfft2(maps[b, x0:x1, z0:z1].astype(np.float32), s=shp, workers=FFT_WORKERS)
            self.crops.append((x0, x1, z0, z1, shp, F))
        self.any_valid = self.valid.any(0)
        # kernel sampling grid (world offsets of each kernel pixel)
        o = (np.arange(2 * KR + 1) - KR) * RM
        self.kdx, self.kdz = np.meshgrid(o, o, indexing="ij")

    def world_to_px(self, x, z):
        return (np.asarray(x) - X0) / RM, (np.asarray(z) - Z0) / RM

    def px_to_world(self, ix, iz):
        return X0 + (np.asarray(ix) + 0.5) * RM, Z0 + (np.asarray(iz) + 0.5) * RM

    def kernel(self, bev_logit, yaw, clip=3.0):
        """World-aligned kernel (2KR+1)^2 of floor log-odds, camera at the centre."""
        L = np.clip(np.asarray(bev_logit, np.float32), -clip, clip)
        L = L.reshape(GRID // 2, 2, GRID // 2, 2).mean((1, 3))  # 4-stud cells
        fwd, right = axes(yaw)
        f = self.kdx * fwd[0] + self.kdz * fwd[1]
        l = self.kdx * right[0] + self.kdz * right[1]
        r4 = (FWD1 - f) / (2 * RES) - 0.5
        c4 = (l - LAT0) / (2 * RES) - 0.5
        return map_coordinates(L, [r4, c4], order=1, mode="constant", cval=0.0).astype(np.float32)

    @property
    def Fm(self):
        """Full-map transform of every band (only for the full-map score_bands / score; built on first use)."""
        if self._Fm is None:
            self._Fm = sfft.rfft2(self.maps.astype(np.float32), s=self.shape, axes=(1, 2), workers=FFT_WORKERS)
        return self._Fm

    def node_groups(self, band, px, pz):
        """Precomputed lookup for score_nodes: per band, (node indices, crop-relative px, pz) of the nodes on it."""
        groups = []
        for b, (x0, x1, z0, z1, _, _) in enumerate(self.crops):
            idx = np.flatnonzero(band == b)
            ok = (px[idx] >= x0) & (px[idx] < x1) & (pz[idx] >= z0) & (pz[idx] < z1) & self.valid[b, px[idx], pz[idx]]
            idx = idx[ok]
            groups.append((idx, px[idx] - x0 + KR, pz[idx] - z0 + KR))
        return groups

    def score_nodes(self, bev_logit, yaw, groups, n):
        """score_bands(...)[band, px, pz] for every node, computed band by band on the cropped maps; -inf where a
        camera can't be."""
        K = self.kernel(bev_logit, yaw)[::-1, ::-1]
        out = np.full(n, -np.inf, np.float32)
        fk = {}
        for (x0, x1, z0, z1, shp, F), (idx, ix, iz) in zip(self.crops, groups):
            if not len(idx):
                continue
            Fk = fk.get(shp)
            if Fk is None:
                Fk = fk[shp] = sfft.rfft2(K, s=shp, workers=FFT_WORKERS)
            S = sfft.irfft2(F * Fk, s=shp, workers=FFT_WORKERS)
            out[idx] = S[ix, iz]
        return out

    def score_bands(self, bev_logit, yaw):
        """Correlation score for every (height band, x, z): (B, nx, nz); -inf where a camera can't be."""
        K = self.kernel(bev_logit, yaw)
        Fk = sfft.rfft2(K[::-1, ::-1], s=self.shape, workers=FFT_WORKERS)
        S = sfft.irfft2(self.Fm * Fk[None], s=self.shape, axes=(1, 2), workers=FFT_WORKERS)
        S = S[:, KR: KR + self.nx, KR: KR + self.nz]
        return np.where(self.valid, S, -np.inf)

    def score(self, bev_logit, yaw):
        """Log-likelihood (up to a constant) of every camera position: (nx, nz); -inf where impossible.
        Also returns the best height band index per position."""
        K = self.kernel(bev_logit, yaw)
        # correlation S(p) = sum_u K(u) M(p+u)  ==  convolution with the flipped kernel
        Fk = sfft.rfft2(K[::-1, ::-1], s=self.shape, workers=FFT_WORKERS)
        S = sfft.irfft2(self.Fm * Fk[None], s=self.shape, axes=(1, 2), workers=FFT_WORKERS)
        S = S[:, KR: KR + self.nx, KR: KR + self.nz]  # S[c] = C[c + KR]
        S = np.where(self.valid, S, -np.inf)
        band = S.argmax(0)
        return S.max(0), band


class GridTracker:
    def __init__(self, matcher=None, beta=0.25, cell_alpha=0.3, max_speed=45.0, eps=0.005):
        self.m = matcher or LayoutMatcher()
        self.beta, self.cell_alpha, self.max_speed, self.eps = beta, cell_alpha, max_speed, eps
        key, centers = load_cells()
        self.key = key
        # position-cell index for every match pixel, per level (-1 if none)
        cx, cz = self.m.px_to_world(np.arange(self.m.nx)[:, None], np.arange(self.m.nz)[None, :])
        cx, cz = np.broadcast_arrays(cx, cz)
        lut = {(int(a), int(b), int(c)): i for i, (a, b, c) in enumerate(key)}
        self.colcell = np.full((2, self.m.nx, self.m.nz), -1, np.int64)
        kx, kz = np.floor(cx / CELL).astype(int), np.floor(cz / CELL).astype(int)
        for lv in (0, 1):
            self.colcell[lv] = np.vectorize(lambda a, b: lut.get((a, b, lv), -1))(kx, kz)
        self.level_of_band = (self.m.levels > LEVEL_SPLIT_Y).astype(int)
        self.reset()

    def motion_kernel(self, yaw, dist, back=0.1, expect=None, spread=None, iso=0.2):
        """Displacement distribution in match pixels along the heading: a mix of uniform over [0, dist] studs and,
        when a speed estimate exists, a bump around the expected displacement; a little mass for reversing;
        blurred by ~3 studs for steering and heading error."""
        fwd, _ = axes(yaw)
        L = dist / RM
        r = int(np.ceil(L)) + 3
        k = np.zeros((2 * r + 1, 2 * r + 1))
        parts = [(np.linspace(0, L, 24), (1.0 - back) * (0.35 if expect is not None else 1.0)),
                 (np.linspace(0, -0.4 * L, 8), back)]
        if expect is not None:
            e, sp = expect / RM, max(spread / RM, 0.3)
            parts.append((np.clip(np.linspace(e - 2 * sp, e + 2 * sp, 17), 0, L), (1.0 - back) * 0.65))
        for s, w in parts:
            for v in s:
                x, z = r + v * fwd[0], r + v * fwd[1]
                x0, z0 = int(np.floor(x)), int(np.floor(z))
                fx, fz = x - x0, z - z0
                for dx, dz, ww in ((0, 0, (1 - fx) * (1 - fz)), (1, 0, fx * (1 - fz)), (0, 1, (1 - fx) * fz), (1, 1, fx * fz)):
                    k[x0 + dx, z0 + dz] += w * ww / len(s)
        k = gaussian_filter(k, 0.75)
        k /= k.sum()
        if iso > 0:  # direction-free share: the player may be looking sideways/back while driving
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
            disk = ((xx ** 2 + yy ** 2) <= max(L, 1.0) ** 2).astype(float)
            k = (1 - iso) * k + iso * disk / disk.sum()
        return k

    def reset(self):
        v = self.m.any_valid.astype(np.float64)
        self.belief = v / v.sum()
        self.t_last = None
        self.yaw = self.pitch = self.height = None
        self.pos = None
        self.floor = None
        self.inside = 0.0
        self.confidence = 0.0
        self.n = 0
        self.last_like = None
        self.speed = None
        self._last_band = None

    def update(self, cell_prob, yaw, pitch, height, inside_prob, bev_logit, t):
        dt = 0.15 if self.t_last is None else min(2.0, max(0.02, t - self.t_last))
        self.t_last = t
        self.inside = 0.7 * self.inside + 0.3 * inside_prob if self.n else inside_prob
        self.n += 1
        # orientation (heading is accurate; the layout match relies on it)
        if self.yaw is None or abs(_wrap(yaw - self.yaw)) > math.radians(40):
            self.yaw = yaw
        else:
            self.yaw = _wrap(self.yaw + 0.6 * _wrap(yaw - self.yaw))
        self.pitch = pitch if self.pitch is None else self.pitch + 0.5 * (pitch - self.pitch)
        self.height = height if self.height is None else self.height + 0.4 * (height - self.height)
        # predict: the car drives roughly where the camera looks, at an unknown speed in [0, max_speed]
        if self.speed is not None and self.confidence > 0.4:
            k = self.motion_kernel(self.yaw, self.max_speed * dt, expect=self.speed * dt, spread=0.3 * self.max_speed * dt)
        else:
            k = self.motion_kernel(self.yaw, self.max_speed * dt)
        b = convolve(self.belief, k, mode="constant")
        b = b * self.m.any_valid
        b = b / max(b.sum(), 1e-300) * (1 - self.eps) + self.eps * self.m.any_valid / self.m.any_valid.sum()
        # correct
        S, band = self.m.score(bev_logit, yaw)  # use the raw frame heading for the frame's own layout
        self._last_band = band
        ll = self.beta * (S - np.max(S[np.isfinite(S)]))
        if self.cell_alpha > 0:
            lv = self.level_of_band[band]
            ci = np.take_along_axis(self.colcell, lv[None], 0)[0]
            cp = np.where(ci >= 0, cell_prob[np.maximum(ci, 0)] * len(cell_prob), 1e-3)
            ll = ll + self.cell_alpha * np.log(np.clip(cp, 1e-3, None))
        like = np.exp(np.where(np.isfinite(ll), ll - np.max(ll[np.isfinite(ll)]), -np.inf))
        b = b * like
        s = b.sum()
        if not np.isfinite(s) or s <= 0:
            b = like / like.sum()
        else:
            b = b / s
        self.belief = b
        self.last_like = like
        i = np.unravel_index(int(np.argmax(b)), b.shape)
        r = 3
        sl = (slice(max(0, i[0] - r), i[0] + r + 1), slice(max(0, i[1] - r), i[1] + r + 1))
        w = b[sl]
        gx, gz = np.meshgrid(np.arange(sl[0].start, sl[0].start + w.shape[0]), np.arange(sl[1].start, sl[1].start + w.shape[1]), indexing="ij")
        px, pz = (w * gx).sum() / w.sum(), (w * gz).sum() / w.sum()
        x, z = self.m.px_to_world(px, pz)
        self.confidence = float(b[max(0, i[0] - 6): i[0] + 7, max(0, i[1] - 6): i[1] + 7].sum())
        self.floor = float(self.m.levels[band[i]])
        new = np.array([float(x), self.floor + self.height, float(z)])
        # speed along the heading from consecutive confident estimates (EMA)
        if self.pos is not None and self.confidence > 0.4:
            fwd, _ = axes(self.yaw)
            v = float(np.clip(((new - self.pos)[[0, 2]] @ fwd) / dt, 0, self.max_speed))
            if np.linalg.norm((new - self.pos)[[0, 2]]) < self.max_speed * dt * 2.5:
                self.speed = v if self.speed is None else 0.8 * self.speed + 0.2 * v
        self.pos = new
        return self.pose()

    def modes(self, k=6, nms=5, min_frac=0.03):
        """Top-k separated belief peaks: list of (x, z, floor, weight); weight = belief mass within nms px."""
        bel = self.belief.copy()
        out = []
        total = bel.sum()
        for _ in range(k):
            i = np.unravel_index(int(np.argmax(bel)), bel.shape)
            sl = (slice(max(0, i[0] - nms), i[0] + nms + 1), slice(max(0, i[1] - nms), i[1] + nms + 1))
            w = float(bel[sl].sum() / total)
            if w < min_frac and out:
                break
            x, z = self.m.px_to_world(i[0], i[1])
            bi = self._last_band[i] if self._last_band is not None else 0
            out.append((float(x), float(z), float(self.m.levels[bi]), w))
            bel[sl] = 0
        return out

    def pose(self):
        if self.pos is None:
            return None
        return R_from_yaw_pitch(self.yaw, self.pitch), self.pos.copy()
