"""User display settings, kept between launches in the per-user folder (settings.json)."""
import json
import threading

from .paths import USER

DEFAULTS = {
    "show_arrows": True,        # AR arrows on the road
    "show_minimap": True,
    "show_directions": True,    # turn-by-turn box above the minimap
    "stream_visible": True,     # overlay shows up in screen sharing / streams (Discord, OBS)
    "map_zoom": 1,              # index into hud.ZOOMS
    "hud_corner": "tr",         # where the map / directions sit: tr, tl, br, bl (the debug stats fill both bottom corners)
    "hud_opacity": 0.55,        # map / directions background opacity (debug-stats text shows through)
    "camera_zoom": "normal",    # how far Roblox's camera sits behind the car (lt2nav/vehcam.py ZOOMS)
    "auto_stats_panel": True,   # open Roblox's debug stats (Shift+F3) when it isn't showing: exact position from it
}


class Settings:
    def __init__(self, path=None):
        self.path = path or USER / "settings.json"
        self.lock = threading.Lock()
        self.v = dict(DEFAULTS)
        try:
            data = json.loads(self.path.read_text())
            self.v.update({k: type(DEFAULTS[k])(data[k]) for k in DEFAULTS if k in data})
        except (OSError, ValueError, TypeError):
            pass

    def __getitem__(self, k):
        return self.v[k]

    def __setitem__(self, k, val):
        with self.lock:
            self.v[k] = val
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                # only what differs from the defaults, so a later change of default reaches everyone who left it
                tmp.write_text(json.dumps({k: v for k, v in self.v.items() if v != DEFAULTS[k]}, indent=1))
                tmp.replace(self.path)
            except OSError:
                pass

    def toggle(self, k):
        self[k] = not self[k]
        return self[k]
