"""Top-down picture of the maze for the HUD maps (minimap and the big map): drivable floor on transparency.

One image for the whole area, made once from the navigation graph. The HUD draws it rotated, scaled and cropped
(lt2nav/hud.py); routes and markers are drawn on top as vector shapes.
"""
import numpy as np

from .imgops import dilate2

X0, X1, Z0, Z1 = 2900.0, 5460.0, -60.0, 1300.0     # area covered: x east, z south (studs)
SCALE = 1.0                                           # image pixels per stud


def base_map(router, scale=SCALE):
    """BGRA uint8 image: pixel (u, v) shows world point (X0 + u / scale, Z0 + v / scale)."""
    W, H = int((X1 - X0) * scale), int((Z1 - Z0) * scale)
    xyz = router.xyz
    drv = router.drivable()
    ug = router.underground()
    # draw order: the ground outside first, then cave floors from the deepest up (shallower ones end up on top)
    key = np.where(ug, xyz[:, 1], -1e9)
    order = np.argsort(key, kind="stable")
    p = xyz[order]
    u = ((p[:, 0] - X0) * scale).astype(int)
    v = ((p[:, 2] - Z0) * scale).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, p, d = u[ok], v[ok], p[ok], drv[order][ok]
    surface = ~ug[order][ok]
    # cave floors: light grey, a little darker the deeper they are; the ground outside: dim green-grey
    depth = np.clip((-60.0 - p[:, 1]) / 170.0, 0, 1)
    shade = (200 - 45 * depth).astype(np.uint8)
    col = np.empty((len(p), 4), np.uint8)
    col[:, 0] = shade + 6
    col[:, 1] = shade + 2
    col[:, 2] = shade
    col[:, 3] = 255
    col[surface] = (84, 96, 88, 255)
    col[~d & ~surface] = (128, 124, 120, 255)          # too tight for the car: darker
    img = np.zeros((H, W, 4), np.uint8)
    # the ground above the cave would hide its walls: only draw the ground away from the cave's footprint
    from scipy.ndimage import binary_dilation, binary_fill_holes
    cave = np.zeros((H, W), bool)
    cave[v[~surface], u[~surface]] = True
    under = binary_fill_holes(binary_dilation(cave, iterations=int(14 * scale)))   # incl. walls inside the maze
    keep = ~surface | ~under[v, u]
    img[v[keep], u[keep]] = col[keep]                   # later (shallower) floors overwrite deeper ones
    # which nodes the map shows: clicks on the map pick only those (Router.node_at_map_point)
    shown = np.zeros(len(xyz), bool)
    shown[order[np.flatnonzero(ok)[keep]]] = True
    router.map_shown = shown
    if scale > 0.75:                                    # fill the gaps between 2-stud voxels
        filled = dilate2(img)
        img = np.where(img[..., 3:4] > 0, img, filled)
    # dark outline along the walls
    a = img[..., 3] > 0
    near = dilate2(dilate2(a.astype(np.uint8))).astype(bool)
    edge = near & ~a
    img[edge] = (38, 34, 30, 255)
    # soften the 2-stud voxel staircase along walls (the maps are drawn magnified)
    from scipy.ndimage import gaussian_filter
    f = img.astype(np.float32)
    al = gaussian_filter(f[..., 3], 0.6)
    prem = np.stack([gaussian_filter(f[..., c] * f[..., 3] / 255.0, 0.6) for c in range(3)], -1)
    out = np.zeros_like(img)
    nz = al > 0.5
    out[..., :3][nz] = np.clip(prem[nz] / (al[nz, None] / 255.0), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(al, 0, 255).astype(np.uint8)
    return out
