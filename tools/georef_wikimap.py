"""Line the Lumber Tycoon 2 wiki's top-down Lumberland map up with world coordinates and save it as the HUD's world map
(data/worldmap.jpg, covering worldmap.X0..X1, Z0..Z1 at worldmap.SCALE).

  python tools/georef_wikimap.py <MapLumberland2025.png>

The picture: https://lumber-tycoon-2.fandom.com/wiki/File:MapLumberland2025.png (the base of the wiki's interactive
map, Map:Lumberland), CC BY-SA. It is north up with no rotation, so the fit is a scale and offset per axis: a first
guess from the store markers of the interactive map, then refined by lining up its water with the water of our own
raster of the exported parts (worldmap.build(), exact coordinates).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lt2nav import worldmap  # noqa: E402

# interactive-map marker (x, y from the bottom left, picture pixels) -> store centre (x, z studs)
MARKERS = [((1765, 2347), (301, 60)), ((1753, 2446), (283, -99)), ((1903, 3308), (510, -1446)),
           ((1742, 4024), (262, -2541)), ((4550, 2902), (4610, -813)), ((4998, 1895), (5256, 720))]

src = cv2.imread(sys.argv[1])
Hs = src.shape[0]
# u = ax * x + bx ; row = az * z + bz   (row counted from the top)
A = np.array([[m[1][0], 1] for m in MARKERS], float)
ax, bx = np.linalg.lstsq(A, [m[0][0] for m in MARKERS], rcond=None)[0]
A = np.array([[m[1][1], 1] for m in MARKERS], float)
az, bz = np.linalg.lstsq(A, [Hs - m[0][1] for m in MARKERS], rcond=None)[0]
print(f"markers: u = {ax:.4f} x + {bx:.1f}   row = {az:.4f} z + {bz:.1f}")

S = worldmap.SCALE
W, H = int((worldmap.X1 - worldmap.X0) * S), int((worldmap.Z1 - worldmap.Z0) * S)


def warp(ax, bx, az, bz, img, interp=cv2.INTER_AREA):
    # output pixel (u', v') = world (X0 + u'/S, Z0 + v'/S) -> source pixel
    M = np.array([[ax / S, 0, ax * worldmap.X0 + bx], [0, az / S, az * worldmap.Z0 + bz]], np.float32)
    return cv2.warpAffine(img, M, (W, H), flags=interp | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0))


def water(bgr):
    b, g, r = [bgr[..., i].astype(int) for i in range(3)]
    return ((b > g) & (g > r + 30) & (b > 100)).astype(np.float32)


ours = worldmap.build()[..., :3].copy()
tw = cv2.GaussianBlur(water(ours), (0, 0), 3)
x = np.array([ax, bx, az, bz], float)
sw = water(src)
for it in range(2):
    cur = cv2.GaussianBlur(warp(*x, sw, cv2.INTER_LINEAR), (0, 0), 3)
    # only where the wiki picture shows something (not past its edges or in its black margins)
    shown = (src.max(2) >= 10).astype(np.uint8) * 255
    inside = (cv2.erode(warp(*x, shown, cv2.INTER_NEAREST), np.ones((41, 41), np.uint8)) > 0).astype(np.uint8)
    warp_m = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp_m = cv2.findTransformECC(tw, cur.astype(np.float32), warp_m, cv2.MOTION_AFFINE,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), inside, 5)
    except cv2.error as e:
        print("ECC failed:", e)
        break
    # cur(warp_m @ p) ~ tw(p): compose with the world -> source map (ignore the tiny shear terms)
    sx, ox = warp_m[0, 0], warp_m[0, 2]
    sz, oz = warp_m[1, 1], warp_m[1, 2]
    # output pixel p -> p' = s p + o in the current warp, i.e. world X0 + p'/S
    x = np.array([x[0] * sx, x[1] + x[0] * (ox / S + worldmap.X0 * (1 - sx)),
                  x[2] * sz, x[3] + x[2] * (oz / S + worldmap.Z0 * (1 - sz))])
    print(f"ECC {it}: shear {warp_m[0, 1]:.4f} {warp_m[1, 0]:.4f}  u = {x[0]:.4f} x + {x[1]:.1f}   row = {x[2]:.4f} z + {x[3]:.1f}")

for (mu, mv), (wx, wz) in MARKERS:
    print(f"  marker ({mu},{mv}) -> world ({(mu - x[1]) / x[0]:.0f}, {(Hs - mv - x[3]) / x[2]:.0f})  store ({wx}, {wz})")
out = warp(*x, src)
# outside the wiki picture (and its own black margins): open sea in the picture's sea colour
sea = np.median(src[sw > 0], axis=0)
out[out.max(2) < 10] = sea.astype(np.uint8)
cv2.imwrite(str(ROOT / "data" / "worldmap.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
over = (0.5 * out + 0.5 * ours).astype(np.uint8)
cv2.imwrite("/tmp/georef_overlay.jpg" if len(sys.argv) < 3 else sys.argv[2], cv2.resize(over, (W // 2, H // 2)))
print("transform", list(np.round(x, 5)))

# ---- destinations: the interactive map's markers, moved into world coordinates (stores: their exact centres)
import json  # noqa: E402
CATS = {"1": "Shops", "2": "Regions", "3": "Caves", "4": "Oddities", "5": "Landforms", "6": "Structures", "8": "People"}
SKIP = {"Cavecrawler Cavern", "Road", "Ferry", "Billboards", "Woodbaby", "Maze", "Fine Arts Shop", "Point Nemo", "Eastern Sand Strip",
        "Northern Sand Strip"}
STORE = {"Wood R Us": "WoodRUs", "Land Store": "LandStore", "Boxed Cars": "CarStore",
         "Fancy Furnishings": "FurnitureStore", "Bob's Shack": "ShackShop", "Link's Logic": "LogicStore"}
meta = json.load(open(ROOT / "data" / "world_meta.json"))
ground = worldmap.Ground(ROOT / "data" / "world_ground.npz")
places, seen = [], {}
for cat, name, mu, mv in json.load(open(ROOT / "tools" / "wiki_markers.json")):
    if cat not in CATS or name in SKIP:
        continue
    if name in STORE:
        st = meta["stores"][STORE[name]]
        wx, wy, wz = st["c"][0], st["c"][1] - st["s"][1] / 2 + 3.0, st["c"][2]     # the store's floor
    else:
        wx, wz = (mu - x[1]) / x[0], (Hs - mv - x[3]) / x[2]
        v, u = ground.cell(wx, wz)
        h = int(ground.h[v, u])
        wy = (h if h != worldmap.NO_GROUND else 0) + 3.0
    seen[name] = seen.get(name, 0) + 1
    label = name if seen[name] == 1 else f"{name} {seen[name]}"
    places.append({"label": label, "cat": CATS[cat], "pos": [round(wx, 1), round(wy, 1), round(wz, 1)]})
(ROOT / "data" / "world_places.json").write_text(json.dumps(places, indent=0))
print(f"{len(places)} places")
