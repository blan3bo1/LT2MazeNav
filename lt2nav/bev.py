"""Top-down ("bird's-eye") layout around the camera.

The network predicts which ground cells around the camera are drivable floor at the car's level; matching that
local layout against the known maze floor map localises the camera far more sharply than appearance alone,
because corridor shape is distinctive while the rock/sand textures are the same everywhere.

Local grid (camera frame, heading = camera look direction projected on the ground):
  GRID x GRID cells of RES studs; row 0 = farthest ahead, column 0 = leftmost.
  forward offset f in [FWD0, FWD1), lateral offset l in [LAT0, LAT1).
"""
import math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .world import navgraph, ENTRANCE, ROOT
from .voxel import X0, Z0, V

GRID = 32
RES = 2.0
FWD0, FWD1 = -8.0, 56.0
LAT0, LAT1 = -32.0, 32.0
BAND = 12.0  # floor counts as "this level" within +-BAND studs of the car floor

_f = FWD1 - (np.arange(GRID) + 0.5) * RES       # per row
_l = LAT0 + (np.arange(GRID) + 0.5) * RES       # per column
LOCAL_F, LOCAL_L = np.meshgrid(_f, _l, indexing="ij")  # (GRID, GRID)


def axes(yaw):
    """Unit (x, z) forward and right vectors for a Roblox camera yaw (0 = looking down -Z)."""
    fwd = np.array([-math.sin(yaw), -math.cos(yaw)])
    right = np.array([math.cos(yaw), -math.sin(yaw)])
    return fwd, right


class FloorMap:
    """Drivable floor heights per 2-stud column (up to 4 stacked floors), from the nav graph component that
    is reachable from the maze entrance (excludes wall tops and unreachable ledges)."""

    def __init__(self):
        f = ROOT / "data" / "floormap.npz"
        if f.exists():
            z = np.load(f)
            self.floors = z["floors"]
        else:
            self.floors = self._build()
            np.savez_compressed(f, floors=self.floors)
        self.nx, self.nz, self.k = self.floors.shape

    @staticmethod
    def _build():
        g = navgraph("all")
        r, c, _ = g.edges
        n = len(g.coords)
        A = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
        _, lab = connected_components(A, directed=False)
        keep = lab == lab[g.nearest(*ENTRANCE)]
        co = g.coords[keep]
        y = np.array([g.pos(i)[1] for i in np.flatnonzero(keep)], np.float32)
        nx, nz = g.occ.shape[0], g.occ.shape[2]
        floors = np.full((nx, nz, 4), np.nan, np.float32)
        order = np.lexsort((y, co[:, 2], co[:, 0]))
        cnt = np.zeros((nx, nz), np.int8)
        for i in order:
            ix, iz = co[i, 0], co[i, 2]
            k = cnt[ix, iz]
            if k < 4:
                floors[ix, iz, k] = y[i]
                cnt[ix, iz] = k + 1
        return floors

    def column(self, x, z):
        ix = np.floor((np.asarray(x) - X0) / V).astype(int)
        iz = np.floor((np.asarray(z) - Z0) / V).astype(int)
        return ix, iz

    def at_level(self, x, z, floor_y, band=BAND):
        """Boolean: column (x, z) has drivable floor within +-band of floor_y."""
        ix, iz = self.column(x, z)
        ok = (ix >= 0) & (ix < self.nx) & (iz >= 0) & (iz < self.nz)
        out = np.zeros(np.shape(ix), bool)
        fl = self.floors[ix[ok], iz[ok]]
        with np.errstate(invalid="ignore"):
            out[ok] = np.any(np.abs(fl - floor_y) <= band, axis=-1)
        return out

    def local_label(self, cam_x, cam_z, yaw, floor_y):
        """(GRID, GRID) uint8 drivable-floor map around a camera."""
        fwd, right = axes(yaw)
        wx = cam_x + LOCAL_F * fwd[0] + LOCAL_L * right[0]
        wz = cam_z + LOCAL_F * fwd[1] + LOCAL_L * right[1]
        return self.at_level(wx, wz, floor_y).astype(np.uint8)
