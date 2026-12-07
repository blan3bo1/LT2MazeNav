"""Fine pose from the predicted top-down layout: line the network's local floor map up with the maze map.

The graph tracker works on 4-stud nodes and takes the heading straight from the network, so the drawn pose is
only good to a few studs / degrees, and its errors change from frame to frame (the arrows swim). Here the
predicted floor log-odds (32x32 cells of 2 studs, camera frame) are correlated with the maze's floor map at the
car's level over a fine grid of heading and position offsets around the tracker's pose; the best offset (with
sub-step interpolation and a prior toward the tracker) gives a pose that is consistent with the corridor walls
the network sees.
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .bev import FloorMap, LOCAL_F, LOCAL_L, BAND
from .voxel import X0, Z0, V


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class BevRefiner:
    def __init__(self, beta=0.01, sd_pos=1.5, sd_yaw=math.radians(5), yaw_range=8, yaw_step=1.0, pos_range=4.0,
                 pos_step=1.0, win=96.0, clip=3.0, along_range=4.0, sd_along=1.5):
        self.fm = FloorMap()
        self.beta, self.sd_pos, self.sd_yaw = beta, sd_pos, sd_yaw
        self.dyaws = np.radians(np.arange(-yaw_range, yaw_range + 1e-6, yaw_step))
        # offsets in the heading frame: wide along the corridor (where the tracker is least sure), narrow across
        oa = np.arange(-along_range, along_range + 1e-6, pos_step)
        ol = np.arange(-pos_range, pos_range + 1e-6, pos_step)
        self.na, self.nl = len(oa), len(ol)
        self.da, self.dl = [a.ravel() for a in np.meshgrid(oa, ol, indexing="ij")]
        self.sd_along = sd_along
        self.win, self.clip = win, clip
        self.f = LOCAL_F.ravel(); self.l = LOCAL_L.ravel()

    def _window(self, x, z, floor):
        """Signed floor map (+1 floor at this level, -1 not), blurred, in a window around (x, z)."""
        n = int(self.win / V)
        ix0 = int(np.floor((x - X0) / V)) - n
        iz0 = int(np.floor((z - Z0) / V)) - n
        fl = self.fm.floors
        sx = slice(max(ix0, 0), min(ix0 + 2 * n, fl.shape[0]))
        sz = slice(max(iz0, 0), min(iz0 + 2 * n, fl.shape[1]))
        w = np.full((2 * n, 2 * n, fl.shape[2]), np.nan, np.float32)
        w[sx.start - ix0: sx.stop - ix0, sz.start - iz0: sz.stop - iz0] = fl[sx, sz]
        with np.errstate(invalid="ignore"):
            b = np.any(np.abs(w - floor) <= BAND, -1).astype(np.float32)
        return gaussian_filter(2 * b - 1, 0.7), ix0, iz0

    def refine(self, bev_logit, x, z, yaw, floor):
        """Refined (x, z, yaw) and info {'gain': log-likelihood improvement over the input pose, 'sharp': ...}."""
        S, ix0, iz0 = self._window(x, z, floor)
        L = np.clip(bev_logit, -self.clip, self.clip).ravel()
        fwd0 = np.array([-math.sin(yaw), -math.cos(yaw)]); right0 = np.array([math.cos(yaw), -math.sin(yaw)])
        offx = self.da * fwd0[0] + self.dl * right0[0]
        offz = self.da * fwd0[1] + self.dl * right0[1]
        scores = np.empty((len(self.dyaws), len(self.da)))
        for k, dy in enumerate(self.dyaws):
            y = yaw + dy
            fwd = np.array([-math.sin(y), -math.cos(y)]); right = np.array([math.cos(y), -math.sin(y)])
            px = x + self.f * fwd[0] + self.l * right[0]          # cell centres (1024,)
            pz = z + self.f * fwd[1] + self.l * right[1]
            gx = (px[None, :] + offx[:, None] - X0) / V - ix0 - 0.5
            gz = (pz[None, :] + offz[:, None] - Z0) / V - iz0 - 0.5
            smp = map_coordinates(S, [gx.ravel(), gz.ravel()], order=1, mode="constant", cval=-1.0)
            scores[k] = smp.reshape(len(self.da), -1) @ L
        ll = self.beta * scores
        ll -= 0.5 * ((self.dyaws / self.sd_yaw) ** 2)[:, None]
        ll -= 0.5 * ((self.da / self.sd_along) ** 2 + (self.dl / self.sd_pos) ** 2)[None, :]
        k, j = np.unravel_index(int(np.argmax(ll)), ll.shape)
        def para(a, b, c):
            d = a - 2 * b + c
            return 0.0 if d >= 0 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
        dyaw = self.dyaws[k]
        if 0 < k < len(self.dyaws) - 1:
            dyaw += para(ll[k - 1, j], ll[k, j], ll[k + 1, j]) * (self.dyaws[1] - self.dyaws[0])
        G = ll[k].reshape(self.na, self.nl)
        a, b = np.unravel_index(j, (self.na, self.nl))
        step = self.da.reshape(self.na, self.nl)[1, 0] - self.da.reshape(self.na, self.nl)[0, 0]
        dal, dla = self.da[j], self.dl[j]
        if 0 < a < self.na - 1:
            dal += para(G[a - 1, b], G[a, b], G[a + 1, b]) * step
        if 0 < b < self.nl - 1:
            dla += para(G[a, b - 1], G[a, b], G[a, b + 1]) * step
        ddx = dal * fwd0[0] + dla * right0[0]
        ddz = dal * fwd0[1] + dla * right0[1]
        i0 = (len(self.dyaws) // 2, (self.na // 2) * self.nl + self.nl // 2)
        info = {"gain": float(ll[k, j] - ll[i0]), "dyaw": float(dyaw), "along": float(dal), "lat": float(dla)}
        return x + ddx, z + ddz, _wrap(yaw + dyaw), info


class FastBevRefiner:
    """BevRefiner's result at a fraction of the cost: the same correlation of the predicted layout with the floor
    map, done as small FFT correlations (one per heading offset, 2-stud position grid) instead of resampling the map
    at every cell for every offset; sub-step heading and position from parabolic fits, same priors."""

    def __init__(self, beta=0.01, sd_pos=1.5, sd_along=1.5, sd_yaw=math.radians(5), yaw_range=8.0, yaw_step=2.0,
                 pos_range=4.0):
        from .pftrack import LocalMatcher
        self.beta, self.sd_pos, self.sd_along, self.sd_yaw = beta, sd_pos, sd_along, sd_yaw
        self.dyaws = np.radians(np.arange(-yaw_range, yaw_range + 1e-6, yaw_step))
        self.lm = LocalMatcher(half=pos_range)
        r = self.lm.rw
        o = (np.arange(2 * r + 1) - r) * V
        self.ox, self.oz = np.meshgrid(o, o, indexing="ij")      # world offsets of the correlation grid

    def refine(self, bev_logit, x, z, yaw, floor):
        import scipy.fft as sfft
        lm = self.lm
        # window centred on the 2-stud cell containing (x, z): correlation grid point (rw, rw) = that cell's centre
        S, ix0, iz0 = lm.window(x, z, floor)
        cx = X0 + (ix0 + lm.rk + lm.rw + 0.5) * V
        cz = Z0 + (iz0 + lm.rk + lm.rw + 0.5) * V
        FS = sfft.rfft2(S, s=lm.fshape)
        C = lm.correlate(FS, [lm.kernel(bev_logit, yaw + dy) for dy in self.dyaws])     # (ny, m, m)
        fwd0 = np.array([-math.sin(yaw), -math.cos(yaw)]); right0 = np.array([math.cos(yaw), -math.sin(yaw)])
        dx, dz = self.ox + (cx - x), self.oz + (cz - z)                                 # offsets from the input pose
        al = dx * fwd0[0] + dz * fwd0[1]
        la = dx * right0[0] + dz * right0[1]
        ll = self.beta * C
        ll -= 0.5 * ((self.dyaws / self.sd_yaw) ** 2)[:, None, None]
        ll -= 0.5 * ((al / self.sd_along) ** 2 + (la / self.sd_pos) ** 2)[None]
        k, i, j = np.unravel_index(int(np.argmax(ll)), ll.shape)

        def para(a, b, c):
            d = a - 2 * b + c
            return 0.0 if d >= 0 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
        dyaw = self.dyaws[k]
        if 0 < k < len(self.dyaws) - 1:
            dyaw += para(ll[k - 1, i, j], ll[k, i, j], ll[k + 1, i, j]) * (self.dyaws[1] - self.dyaws[0])
        G = ll[k]
        m = G.shape[0]
        fx = para(G[i - 1, j], G[i, j], G[i + 1, j]) if 0 < i < m - 1 else 0.0
        fz = para(G[i, j - 1], G[i, j], G[i, j + 1]) if 0 < j < m - 1 else 0.0
        nx = x + dx[i, j] + fx * V
        nz = z + dz[i, j] + fz * V
        info = {"gain": float(ll[k, i, j] - ll.max()), "dyaw": float(dyaw)}
        return nx, nz, _wrap(yaw + dyaw), info
