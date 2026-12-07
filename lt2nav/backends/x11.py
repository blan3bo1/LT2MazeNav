"""Linux backend for X11 sessions (python-xlib).

Roblox runs on Linux through Sober (a Flatpak). The overlay needs an X11 session (or Roblox running under
XWayland) and a compositing window manager (for a see-through overlay; every mainstream desktop has one).
Window: the largest mapped client whose WM_CLASS or title mentions Sober / Roblox.
Capture: XGetImage on the Roblox window itself. Under a compositor that reads the window's own picture, so our
    overlay on top of it doesn't leak into the frames. Falls back to a screen grab (mss) if that fails.
Keys: XQueryKeymap is polled for W A S D / arrows; the autopilot presses keys with the XTEST extension.
On a pure Wayland session none of this is possible (Wayland doesn't let apps read or place other windows):
the overlay says so.
"""
import os
import threading
import time
from pathlib import Path

import numpy as np

from ..imgops import resize_area

NAME = "Linux"
_home = Path.home()
# Where Sober may keep the Roblox client logs (best guess; if none exist the "inside LT2?" check is skipped)
ROBLOX_LOG_DIRS = [
    _home / ".var/app/org.vinegarhq.Sober/data/sober/sober_logs",
    _home / ".var/app/org.vinegarhq.Sober/data/sober/appData/logs",
    _home / ".var/app/org.vinegarhq.Sober/data/sober/exe/logs",
]
MATCH = ("sober", "roblox")


def session_problem():
    """Human-readable reason the overlay can't work here, or None."""
    if not os.environ.get("DISPLAY"):
        if os.environ.get("WAYLAND_DISPLAY"):
            return "Wayland-only session: log in with an X11 session (see the README)"
        return "No X11 display found"
    return None


class _X:
    """One X connection per thread (python-xlib connections aren't thread-safe)."""
    _tls = threading.local()

    @classmethod
    def d(cls):
        d = getattr(cls._tls, "d", None)
        if d is None:
            from Xlib import display
            d = cls._tls.d = display.Display()
        return d


def _atom(name):
    return _X.d().intern_atom(name)


def _prop(w, name, typ=0):
    try:
        p = w.get_full_property(_atom(name), typ)
        return p.value if p is not None else None
    except Exception:  # noqa: BLE001
        return None


def _is_roblox(w):
    try:
        cls = " ".join(w.get_wm_class() or ()).lower()
    except Exception:  # noqa: BLE001
        cls = ""
    title = _prop(w, "_NET_WM_NAME")
    title = (title.decode("utf-8", "ignore") if isinstance(title, bytes) else str(title or "")).lower()
    return any(m in cls for m in MATCH) or title in ("roblox", "sober")


def find_roblox():
    if session_problem():
        return None
    d = _X.d()
    root = d.screen().root
    ids = _prop(root, "_NET_CLIENT_LIST") or []
    best = None
    for wid in ids:
        try:
            w = d.create_resource_object("window", int(wid))
            if w.get_attributes().map_state != 2 or not _is_roblox(w):      # 2 = IsViewable
                continue
            g = w.get_geometry()
            t = w.translate_coords(root, 0, 0)
            x, y = -t.x, -t.y
            if g.width < 300 or g.height < 200:
                continue
            if best is None or g.width * g.height > best[0]:
                best = (g.width * g.height, int(wid), (x, y, g.width, g.height))
        except Exception:  # noqa: BLE001
            continue
    if best is None:
        return None
    return {"handle": best[1], "bounds": best[2], "content": best[2], "tb": 0.0}


def frontmost(win=None):
    try:
        root = _X.d().screen().root
        act = _prop(root, "_NET_ACTIVE_WINDOW")
        if not act:
            return False
        w = _X.d().create_resource_object("window", int(act[0]))
        return _is_roblox(w)
    except Exception:  # noqa: BLE001
        return False


class Grabber:
    MAX_W = 1600

    def __init__(self):
        self._sct = None

    def grab(self, win):
        x, y, w, h = win["bounds"]
        img = None
        try:
            from Xlib import X
            xw = _X.d().create_resource_object("window", win["handle"])
            raw = xw.get_image(0, 0, int(w), int(h), X.ZPixmap, 0xFFFFFFFF)
            a = np.frombuffer(raw.data, np.uint8)
            if a.size == w * h * 4:
                img = a.reshape(h, w, 4)[:, :, :3]
        except Exception:  # noqa: BLE001
            img = None
        if img is None:
            try:
                import mss
                if self._sct is None:
                    self._sct = mss.mss()
                img = np.asarray(self._sct.grab({"left": int(x), "top": int(y), "width": int(w), "height": int(h)}))[:, :, :3]
            except Exception:  # noqa: BLE001
                return None
        if img.shape[1] > self.MAX_W:
            s = self.MAX_W / img.shape[1]
            img = resize_area(np.ascontiguousarray(img), self.MAX_W, int(round(img.shape[0] * s)))
        return np.ascontiguousarray(img)


# ------------------------------------------------------------------------------------------------ keys
KEYSYMS = {"w": ("w",), "a": ("a",), "s": ("s",), "d": ("d",), "up": ("Up",), "down": ("Down",), "left": ("Left",),
           "right": ("Right",), "space": ("space",), "f8": ("F8",), "i": ("i",), "esc": ("Escape",),
           "shift": ("Shift_L",), "f3": ("F3",), "1": ("1",)}
DRIVE = {"w": ("w", "up"), "s": ("s", "down"), "a": ("a", "left"), "d": ("d", "right")}


def _keycodes(name):
    from Xlib import XK
    d = _X.d()
    return [d.keysym_to_keycode(XK.string_to_keysym(s)) for s in KEYSYMS[name]]


def _keymap():
    return _X.d().query_keymap()


def key_down(name, km=None):
    km = km if km is not None else _keymap()
    return any(km[c // 8] & (1 << (c % 8)) for c in _keycodes(name))


class KeySampler(threading.Thread):
    def __init__(self, rate=200.0):
        super().__init__(daemon=True)
        self.dt = 1.0 / rate
        self.lock = threading.Lock()
        self.acc = {k: 0.0 for k in DRIVE}
        self.t_last = time.time()
        self._stop = False

    def run(self):
        if session_problem():
            return
        prev = time.time()
        while not self._stop:
            time.sleep(self.dt)
            now = time.time()
            h, prev = now - prev, now
            try:
                km = _keymap()
            except Exception:  # noqa: BLE001
                continue
            downs = {k: any(key_down(n, km) for n in names) for k, names in DRIVE.items()}
            with self.lock:
                for k, dn in downs.items():
                    if dn:
                        self.acc[k] += h

    def take(self):
        now = time.time()
        with self.lock:
            dt = max(1e-3, now - self.t_last)
            a = {k: min(1.0, v / dt) for k, v in self.acc.items()}
            self.acc = {k: 0.0 for k in DRIVE}
            self.t_last = now
        return {"thr": a["w"] - a["s"], "steer": a["d"] - a["a"], "dt": dt, "t": now}

    def stop(self):
        self._stop = True


class Keys:
    """Synthetic key presses through XTEST."""

    def __init__(self):
        self.down = set()
        self.t_change = {}
        self.lock = threading.Lock()

    def set(self, k, on):
        if on == (k in self.down):
            return
        from Xlib import X
        from Xlib.ext import xtest
        (self.down.add if on else self.down.discard)(k)
        self.t_change[k] = time.time()
        with self.lock:
            d = _X.d()
            xtest.fake_input(d, X.KeyPress if on else X.KeyRelease, _keycodes(k)[0])
            d.sync()

    def tap(self, k):
        self.set(k, True); time.sleep(0.04); self.set(k, False)

    def combo(self, mod, k):
        """Press k with modifier mod held (e.g. "shift", "f3": Roblox's debug stats). A synthetic F3 is F3 whatever
        the keyboard's Fn / media-key setting (that only changes what the physical key sends)."""
        self.set(mod, True); time.sleep(0.04)
        self.tap(k)
        time.sleep(0.04); self.set(mod, False)

    def release_all(self):
        for k in list(self.down):
            self.set(k, False)


def post_access_ok(prompt=False):
    return session_problem() is None
