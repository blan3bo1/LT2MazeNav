"""2.5D navigation graph over the voxel grid, with clearance-aware shortest paths."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import distance_transform_edt
from .voxel import V, world, index

CLEAR = 4          # voxels of headroom needed (8 studs, a pickup)
STEP = 1           # max voxel rise between neighbouring cells

class NavGraph:
    def __init__(self, occ):
        self.occ = occ
        nx, ny, nz = occ.shape
        solid_below = np.zeros_like(occ); solid_below[:, 1:, :] = occ[:, :-1, :]
        free = ~occ
        head = free.copy()
        for k in range(1, CLEAR):
            sh = np.zeros_like(free); sh[:, :-k, :] = free[:, k:, :]
            head &= sh
        stand = solid_below & head
        stand[:, 0, :] = False
        self.stand = stand
        ids = -np.ones(occ.shape, np.int64)
        coords = np.argwhere(stand)
        ids[tuple(coords.T)] = np.arange(len(coords))
        self.ids, self.coords = ids, coords
        rows, cols, w = [], [], []
        for dx, dz in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            for dy in range(-STEP, STEP + 1):
                a = coords
                b = a + np.array([dx, dy, dz])
                ok = (b[:, 0] >= 0) & (b[:, 0] < nx) & (b[:, 1] >= 0) & (b[:, 1] < ny) & (b[:, 2] >= 0) & (b[:, 2] < nz)
                a2, b2 = a[ok], b[ok]
                bid = ids[tuple(b2.T)]
                good = bid >= 0
                ia, ib = ids[tuple(a2[good].T)], bid[good]
                dist = np.sqrt(dx * dx + dz * dz + dy * dy) * V
                rows.append(ia); cols.append(ib); w.append(np.full(len(ia), dist))
        self.edges = (np.concatenate(rows), np.concatenate(cols), np.concatenate(w))
        # wall clearance = graph distance (studs) to the nearest node missing one of its 8 neighbours
        r, c, d = self.edges
        n = len(coords)
        deg = np.bincount(r, minlength=n) + np.bincount(c, minlength=n)
        boundary = np.flatnonzero(deg < 8)
        A = sparse.coo_matrix((np.concatenate([d, d]), (np.concatenate([r, c]), np.concatenate([c, r]))), shape=(n, n)).tocsr()
        dist = dijkstra(A, directed=False, indices=boundary, min_only=True, limit=40.0)
        dist[~np.isfinite(dist)] = 40.0
        self.clearance = (dist + V / 2).astype(np.float32)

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
