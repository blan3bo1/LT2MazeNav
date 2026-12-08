"""Static world knowledge: start/destination points, door schedule, cached nav graphs."""
import time
from functools import lru_cache
import numpy as np

from .voxel import load_parts, voxelize, is_blockade, blockade_id
from .navgraph import NavGraph

from .paths import RES as ROOT, CACHE  # noqa: E402  (ROOT = read-only resources; CACHE is per-user, writable)

# Surface point at the top of the Tropics sand ramp that leads into the cave.
ENTRANCE = (5150.0, -17.0, 420.0)
DESTINATIONS = {
    "cavern": {"label": "Cavecrawler Cavern", "pos": (3320.0, -228.0, 491.0), "cat": "Maze"},
    "fineart": {"label": "Fine Arts Shop", "pos": (5256.0, -168.0, 720.0), "cat": "Maze"},
    "entrance": {"label": "Maze entrance", "pos": ENTRANCE, "cat": "Maze"},   # the way back out
}
# The rest of Lumberland: the markers of the wiki's interactive map (data/world_places.json, made by
# tools/georef_wikimap.py). Keys are "p:<name>".
PLACE_CATS = ("Shops", "Regions", "Structures", "Landforms", "Caves", "Oddities", "People")


def _load_places():
    import json
    f = ROOT / "data" / "world_places.json"
    if not f.exists():
        return
    for d in json.loads(f.read_text()):
        key = "p:" + "".join(c if c.isalnum() else "_" for c in d["label"].lower()).strip("_")
        DESTINATIONS.setdefault(key, {"label": d["label"], "pos": tuple(d["pos"]), "cat": d["cat"]})


_load_places()
# A point picked on the map (added to DESTINATIONS while set; see Worker.set_waypoint).
WAYPOINT = "waypoint"

# Workspace.Region_MazeCave.Blockade.Blockader (server script):
#   period = 8, unit = 4 days; day = floor(t % (period*unit) / unit); Blockade<day> is destroyed.
DOOR_PERIOD = 8
DOOR_UNIT = 24 * 60 * 60 * 4
DOOR_IDS = (0, 1, 2, 3, 4, 6, 7)  # Blockade5 does not exist in the map


def door_state(t=None):
    """Index of the blockade that is removed (open) at unix time t. LT2 servers run UTC, tick()==unix time."""
    t = int(time.time() if t is None else t)
    return (t % (DOOR_PERIOD * DOOR_UNIT)) // DOOR_UNIT


def door_schedule(t=None, n=8):
    """[(start_unix, end_unix, open_door), ...] starting with the current window."""
    t = int(time.time() if t is None else t)
    start = t - t % DOOR_UNIT
    return [(start + i * DOOR_UNIT, start + (i + 1) * DOOR_UNIT, door_state(start + i * DOOR_UNIT)) for i in range(n)]


@lru_cache(maxsize=None)
def parts():
    return load_parts()


@lru_cache(maxsize=None)
def occupancy(open_door):
    """Voxel occupancy with Blockade<open_door> removed. open_door=None keeps all, 'all' removes all."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"occ_{open_door}.npz"
    if f.exists():
        return np.load(f)["occ"]
    if open_door == "all":
        inc = lambda p: not is_blockade(p)
    else:
        inc = lambda p: not (is_blockade(p) and blockade_id(p) == open_door)
    occ = voxelize(parts(), include=inc)
    np.savez_compressed(f, occ=occ)
    return occ


NAV_CACHE_VERSION = 1       # bump when NavGraph's saved format or how it's built changes


@lru_cache(maxsize=None)
def _parts_hash():
    """The maze data and the graph's build settings: a cached graph built from anything else isn't used."""
    import hashlib
    from . import navgraph as ng, voxel
    h = hashlib.sha1((ROOT / "data" / "maze_parts.json").read_bytes())
    h.update(repr((voxel.V, ng.CLEAR, ng.STEP)).encode())
    return h.hexdigest()[:10]


@lru_cache(maxsize=None)
def navgraph(open_door):
    """Load a compact cached graph when available; otherwise build from occupancy once and compact it."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cf = CACHE / f"nav{NAV_CACHE_VERSION}_{_parts_hash()}_{open_door}.npz"   # a new maze or graph format: a new file
    if cf.exists():
        return NavGraph.load_compact(cf)
    g = NavGraph(occupancy(open_door))
    try:
        g.save_compact(cf)
    except OSError:
        pass
    # Drop the heavy occupancy from the in-process cache once the graph exists;
    # LOS now uses the 3D ray-cast model instead of voxel occupancy.
    try:
        occupancy.cache_clear()
    except Exception:
        pass
    return g
