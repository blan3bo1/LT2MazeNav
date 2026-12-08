"""Merge a Studio export (tools/export_world.luau) into data/world_parts.json and data/world_meta.json.

  python tools/build_world.py <folder with parts_*.json and meta.json>
"""
import glob
import json
import sys

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DROP_TOPS = {"Region_Test", "Region_Asia", "VIP!!!!", "Ad", "VeryExpressionalSign", "Meshes/toy"}
DROP_NAMES = ("TestSpawn",)

src = Path(sys.argv[1])
parts = []
for f in sorted(glob.glob(str(src / "parts_*.json")), key=lambda f: int(Path(f).stem.split("_")[1])):
    for p in json.load(open(f)):
        if p["top"] in DROP_TOPS or any(n in p["path"] for n in DROP_NAMES):
            continue
        p["cf"] = [round(v, 4) for v in p["cf"]]
        p["s"] = [round(v, 3) for v in p["s"]]
        p["col"] = [round(v, 3) for v in p["col"]]
        parts.append(p)
meta = json.load(open(src / "meta.json"))
meta["regions"] = {k: v for k, v in meta["regions"].items() if k not in DROP_TOPS}
meta.pop("spawns", None)
(ROOT / "data" / "world_parts.json").write_text(json.dumps(parts, separators=(",", ":")))
(ROOT / "data" / "world_meta.json").write_text(json.dumps(meta, indent=1))
sys.path.insert(0, str(ROOT))
from lt2nav import worldmap  # noqa: E402
from lt2nav.worldroute import RoadGraph  # noqa: E402
h, water = worldmap.build_ground(parts)
np.savez_compressed(ROOT / "data" / "world_ground.npz", h=h, water=np.packbits(water, axis=None), shape=np.array(water.shape))
g = RoadGraph.build(parts, meta, worldmap.Ground(ROOT / "data" / "world_ground.npz"))
g.save(ROOT / "data" / "world_roads.npz")
print(f"roads: {len(g.P)} points, {len(g.edges[0])} edges")
print(f"{len(parts)} parts; stores {sorted(meta['stores'])}; regions {len(meta['regions'])}")
