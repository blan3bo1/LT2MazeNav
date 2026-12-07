"""macOS backend: Quartz window list / capture, CGEvent keyboard state and synthetic keys."""
import time
from pathlib import Path

import Quartz

from ..capture import WindowGrabber, find_roblox_player
from ..keystate import KeySampler  # noqa: F401  (CGEventSourceKeyState sampler)

NAME = "macOS"
TITLE_BAR = 32.0      # points, Roblox windowed mode
FKEYS = {"f3"}
KEYCODES = {"w": 13, "a": 0, "s": 1, "d": 2, "i": 34, "shift": 56, "f3": 99, "1": 18}
TAG = 0x4C5432        # 'LT2' in kCGEventSourceUserData marks our own synthetic key events
ROBLOX_LOG_DIRS = [Path.home() / "Library" / "Logs" / "Roblox"]
LOGICAL_COORDS = True   # points = Qt's logical pixels (the Qt front end can run here too, for testing)
VK = {"w": (13,), "a": (0,), "s": (1,), "d": (2,), "up": (126,), "down": (125,), "left": (123,), "right": (124,),
      "space": (49,), "f8": (100,), "i": (34,)}


def key_down(name):
    st = Quartz.kCGEventSourceStateCombinedSessionState
    return any(Quartz.CGEventSourceKeyState(st, c) for c in VK[name])


def find_roblox():
    """{"handle": window id, "bounds": (x, y, w, h) of the grabbed image, "content": game area, "tb": title bar}
    in points (top-left origin), or None."""
    w = find_roblox_player()
    if w is None:
        return None
    wid, b = w
    scr = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
    full = b["Y"] <= 0.5 and abs(b["Height"] - scr.size.height) < 2
    tb = 0.0 if full else TITLE_BAR
    return {"handle": wid, "bounds": (b["X"], b["Y"], b["Width"], b["Height"]),
            "content": (b["X"], b["Y"] + tb, b["Width"], b["Height"] - tb), "tb": tb}


_asked = False


def capture_allowed():
    """Screen Recording permission. Without it every capture attempt makes macOS show its permission prompt again,
    so: ask once per launch, and don't capture until the user has allowed it (macOS applies it after a relaunch)."""
    global _asked
    try:
        if Quartz.CGPreflightScreenCaptureAccess():
            return True
        if not _asked:
            _asked = True
            Quartz.CGRequestScreenCaptureAccess()
        return False
    except AttributeError:          # macOS < 10.15: no such permission
        return True


class Grabber:
    def __init__(self):
        self.g = WindowGrabber()

    def grab(self, win):
        if not capture_allowed():
            return None
        return self.g.grab(win["handle"], win["bounds"][2])


def frontmost(win=None):
    from AppKit import NSWorkspace
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    return app is not None and app.localizedName() == "Roblox"


def post_access_ok(prompt=False):
    """True if this process may post keyboard events (System Settings > Privacy > Accessibility)."""
    try:
        if Quartz.CGPreflightPostEventAccess():
            return True
        if prompt:
            Quartz.CGRequestPostEventAccess()
        return False
    except AttributeError:
        return True


def is_own_event(cg_event):
    try:
        return Quartz.CGEventGetIntegerValueField(cg_event, Quartz.kCGEventSourceUserData) == TAG
    except Exception:  # noqa: BLE001
        return False


class Keys:
    def __init__(self):
        self.down = set()
        self.t_change = {}
        self.src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)

    def set(self, k, on):
        if on == (k in self.down):
            return
        ev = Quartz.CGEventCreateKeyboardEvent(self.src, KEYCODES[k], bool(on))
        Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGEventSourceUserData, TAG)
        # a posted Shift press doesn't carry over to later events from a private source: each event states the
        # modifiers itself; F-keys also carry the function-key flag, as the real keys do
        flags = 0
        if "shift" in self.down or (k == "shift" and on):
            flags |= Quartz.kCGEventFlagMaskShift
        if k in FKEYS:
            flags |= Quartz.kCGEventFlagMaskSecondaryFn
        if k == "shift":
            Quartz.CGEventSetType(ev, Quartz.kCGEventFlagsChanged)
        Quartz.CGEventSetFlags(ev, flags)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
        (self.down.add if on else self.down.discard)(k)
        self.t_change[k] = time.time()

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
