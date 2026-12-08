"""2.5D navigation graph over the voxel grid, with clearance-aware shortest paths."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from .voxel import V, world, index

CLEAR = 4          # voxels of headroom needed (8 studs, a pickup)
STEP = 1           # max voxel rise between neighbouring cells

class NavGraph:
    def __init__(self, occ=None):
        # Built from a voxel occupancy grid, or loaded compact via load_compact().
        self.occ = None
        self.stand = None
        self.ids = None
        self.coords = None
        self.edges = None
        self.clearance = None
        if occ is not None:
            self._build(occ)

    def _build(self, occ):
        nx, ny, nz = occ.shape
        solid_below = np.zeros_like(occ); solid_below[:, 1:, :] = occ[:, :-1, :]
        free = ~occ
        head = free.copy()
        for k in range(1, CLEAR):
            sh = np.zeros_like(free); sh[:, :-k, :] = free[:, k:, :]
            head &= sh
        stand = solid_below & head
        stand[:, 0, :] = False
        del solid_below, free, head
        coords = np.argwhere(stand).astype(np.int32)
        del stand
        # Packed-key lookup avoids a full 3D ids grid (which would be ~1GB+ for the maze volume).
        keys = ((coords[:, 0].astype(np.int64) * ny) + coords[:, 1]) * nz + coords[:, 2]
        order = np.argsort(keys)
        sk = keys[order]
        sid = order.astype(np.int32)
        del keys, order

        def lookup(b):
            bk = ((b[:, 0].astype(np.int64) * ny) + b[:, 1]) * nz + b[:, 2]
            pos = np.searchsorted(sk, bk)
            ok = pos < len(sk)
            ok2 = np.zeros_like(ok)
            ok2[ok] = sk[pos[ok]] == bk[ok]
            pos2 = pos[ok2]
            return ok2, sid[pos2]

        rows, cols, w = [], [], []
        for dx, dz in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            for dy in range(-STEP, STEP + 1):
                a = coords
                b = a + np.array([dx, dy, dz], dtype=np.int32)
                ok = (b[:, 0] >= 0) & (b[:, 0] < nx) & (b[:, 1] >= 0) & (b[:, 1] < ny) & (b[:, 2] >= 0) & (b[:, 2] < nz)
                a2, b2 = a[ok], b[ok]
                good, bid = lookup(b2)
                # source node IDs = indices in coords; np.flatnonzero(ok) maps a2 rows back to coords indices
                ia = np.flatnonzero(ok).astype(np.int32)[good]
                ib = bid.astype(np.int32)
                dist = np.sqrt(dx * dx + dz * dz + dy * dy) * V
                rows.append(ia); cols.append(ib); w.append(np.full(len(ia), dist, np.float32))
        self.edges = (np.concatenate(rows).astype(np.int32), np.concatenate(cols).astype(np.int32), np.concatenate(w).astype(np.float32))
        # wall clearance = graph distance (studs) to the nearest node missing one of its 8 neighbours
        r, c, d = self.edges
        n = len(coords)
        deg = np.bincount(r, minlength=n) + np.bincount(c, minlength=n)
        boundary = np.flatnonzero(deg < 8)
        A = sparse.coo_matrix((np.concatenate([d, d]), (np.concatenate([r, c]), np.concatenate([c, r]))), shape=(n, n)).tocsr()
        dist = dijkstra(A, directed=False, indices=boundary, min_only=True, limit=40.0)
        dist[~np.isfinite(dist)] = 40.0
        self.clearance = (dist + V / 2).astype(np.float32)
        self.coords = coords
        # Precompute "underground": nodes with solid overhead below ground level.
        # (Needed by router/minimap; keeps us from retaining the full occ grid.)
        top = np.full((nx, nz), -1, dtype=np.int16)
        occ_any = occ.any(1)
        iy = np.arange(ny, dtype=np.int16)[:, None]
        # top solid voxel per column
        col_top = np.where(occ_any, (occ_any * iy).max(0), -1).astype(np.int16)
        top = col_top
        covered = coords[:, 1] <= top[coords[:, 0], coords[:, 2]]
        from .voxel import world as _world
        xyz_y = _world(coords[:, 0].astype(int), coords[:, 1].astype(int), coords[:, 2].astype(int))[1] - V / 2
        self.underground = covered & (xyz_y < -30.0)
        # Drop giant voxel grids; only the compact graph is needed at runtime.
        self.occ = None
        self.stand = None
        self.ids = None

    def save_compact(self, path):
        r, c, w = self.edges
        np.savez_compressed(path, coords=self.coords.astype(np.int16), clearance=self.clearance.astype(np.float32),
                            underground=np.asarray(getattr(self, "underground", None), dtype=bool),
                            r=r.astype(np.int32), c=c.astype(np.int32), w=w.astype(np.float32))

    @classmethod
    def load_compact(cls, path):
        z = np.load(path)
        g = cls(None)
        g.coords = z["coords"].astype(np.int32)
        g.clearance = z["clearance"].astype(np.float32)
        g.edges = (z["r"].astype(np.int32), z["c"].astype(np.int32), z["w"].astype(np.float32))
        g.underground = z["underground"].astype(bool) if "underground" in z else None
        return g

    def matrix(self, min_clear=3.0, wall_weight=12.0):
        r, c, d = self.edges
        cl = np.minimum(self.clearance[r], self.clearance[c])
        keep = cl >= min_clear
        cost = d * (1 + wall_weight / np.maximum(cl, 0.5))
        r, c, cost = r[keep], c[keep], cost[keep]
        n = len(self.coords)
        return sparse.coo_matrix((np.concatenate([cost, cost]), (np.concatenate([r, c]), np.concatenate([c, r]))), shape=(n, n)).tocsr()

    def nearest(self, x, y, z, max_dy=12):
        ix, iy, iz = index(x, y, z)
        d = np.abs(self.coords[:, 0] - ix) + np.abs(self.coords[:, 2] - iz) + 3 * np.abs(self.coords[:, 1] - iy)
        return int(np.argmin(d))

    def pos(self, nid):
        ix, iy, iz = self.coords[nid]
        x, y, z = world(ix, iy, iz)
        return np.array([x, y - V / 2, z])  # standing surface height
