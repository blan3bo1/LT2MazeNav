"""Per-OS pieces: finding and capturing the Roblox window, reading and sending driving keys.

Every backend module provides
    NAME, ROBLOX_LOG_DIRS
    find_roblox() -> {"handle", "bounds": (x, y, w, h) of the captured image, "content": (x, y, w, h) game area,
                      "tb": title-bar height cropped from the image}  or None
    Grabber().grab(win) -> BGR uint8 image of win["bounds"]
    frontmost(win=None) -> is Roblox the active app
    KeySampler: thread with take() -> {"thr", "steer", "dt", "t"} (W-S and D-A duty since the last call)
    Keys: set(k, on) / tap(k) / release_all() / .down    for k in w a s d i
    post_access_ok(prompt=False)
Coordinates are in the units the backend's overlay window uses (points on macOS, physical pixels on Windows,
X11 pixels on Linux).
"""
import sys


def current():
    if sys.platform == "darwin":
        from . import mac as m
    elif sys.platform == "win32":
        from . import win as m
    else:
        from . import x11 as m
    return m
