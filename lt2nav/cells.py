"""Discretisation of the covered area into position cells (2.5D: x/z grid x {underground, surface})."""
import numpy as np
from .world import ROOT

CELL = 16.0
LEVEL_SPLIT_Y = -90.0  # floor y below this = underground
YAW_BINS = 72


def level_of(y):
    return (np.asarray(y) > LEVEL_SPLIT_Y).astype(int)


def build_cells():
    from .sampling import coverage_nodes
    g, nodes = coverage_nodes(min_clear=2.0)
    p = np.array([g.pos(n) for n in nodes])
    key = np.stack([np.floor(p[:, 0] / CELL), np.floor(p[:, 2] / CELL), level_of(p[:, 1])], 1).astype(int)
    key = np.unique(key, axis=0)
    # dilate by one cell (camera can sit just outside drivable space, e.g. over a wall when pulled in)
    off = np.array([[dx, dz, 0] for dx in (-1, 0, 1) for dz in (-1, 0, 1)])
    key = np.unique((key[:, None, :] + off[None]).reshape(-1, 3), axis=0)
    centers = np.stack([(key[:, 0] + 0.5) * CELL, (key[:, 1] + 0.5) * CELL], 1)
    np.savez(ROOT / "data" / "cells.npz", key=key, centers=centers)
    return key, centers


def load_cells():
    f = ROOT / "data" / "cells.npz"
    if not f.exists():
        return build_cells()
    z = np.load(f)
    return z["key"], z["centers"]


if __name__ == "__main__":
    k, c = build_cells()
    print(len(k), "cells;", (k[:, 2] == 0).sum(), "underground,", (k[:, 2] == 1).sum(), "surface")
