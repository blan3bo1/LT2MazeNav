"""Windows backend (plain ctypes, no pywin32).

Window: the top-level window of RobloxPlayerBeta.exe; the game area is its client rect (no title bar to crop).
Capture: Windows Graphics Capture of the Roblox window (windows-capture), which sees only that window's own
    picture, so our overlay can stay visible to screen sharing / streams without ending up in the frames the network
    sees. If that's unavailable, or the user hides the overlay from streams, the client rect is copied from the
    screen with mss and the overlay is excluded from capture (SetWindowDisplayAffinity, Windows 10 2004+).
Keys: GetAsyncKeyState is polled for W A S D / arrows (the driving cue for the pose filter, and to notice the
    player taking over); the autopilot sends scan-code key events with SendInput.
All coordinates are physical pixels (the process is per-monitor DPI aware).
"""
import ctypes
import os
import threading
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np

from ..imgops import resize_area

NAME = "Windows"
user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
dwmapi = ctypes.WinDLL("dwmapi")

try:                                                    # per-monitor v2: real pixel coordinates everywhere
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:  # noqa: BLE001
    pass

ROBLOX_EXES = {"robloxplayerbeta.exe"}
_local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
ROBLOX_LOG_DIRS = [_local / "Roblox" / "logs"]

WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsIconic.argtypes = [wintypes.HWND]
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetAncestor.restype = wintypes.HWND
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
GA_ROOTOWNER = 3

_exe_cache = {}


def _exe_name(hwnd):
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if pid.value in _exe_cache:
        return _exe_cache[pid.value]
    name = ""
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if h:
        try:
            buf = ctypes.create_unicode_buffer(1024)
            n = wintypes.DWORD(len(buf))
            if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
                name = os.path.basename(buf.value).lower()
        finally:
            kernel32.CloseHandle(h)
    if len(_exe_cache) > 512:
        _exe_cache.clear()
    _exe_cache[pid.value] = name
    return name


def _client_rect(hwnd):
    r = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(r)):
        return None
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, r.right - r.left, r.bottom - r.top


def find_roblox():
    found = []

    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd) and _exe_name(hwnd) in ROBLOX_EXES:
            rc = _client_rect(hwnd)
            if rc and rc[2] >= 300 and rc[3] >= 200:
                found.append((rc[2] * rc[3], hwnd, rc))
        return True

    user32.EnumWindows(WNDENUMPROC(cb), 0)
    if not found:
        return None
    _, hwnd, rc = max(found)
    return {"handle": hwnd, "bounds": rc, "content": rc, "tb": 0.0}


def frontmost(win=None):
    fg = user32.GetForegroundWindow()
    if not fg:
        return False
    fg = user32.GetAncestor(fg, GA_ROOTOWNER) or fg
    return _exe_name(fg) in ROBLOX_EXES


def _frame_bounds(hwnd):
    """The window's visible frame on screen (what Windows Graphics Capture returns), or None."""
    r = wintypes.RECT()
    if dwmapi.DwmGetWindowAttribute(wintypes.HWND(hwnd), 9, ctypes.byref(r), ctypes.sizeof(r)) != 0:  # EXTENDED_FRAME_BOUNDS
        return None
    return r.left, r.top, r.right - r.left, r.bottom - r.top


def _import_windows_capture():
    """windows-capture's __init__ imports OpenCV only to save screenshots, which we never do: give it a stand-in
    so the app doesn't have to carry OpenCV (~100 MB)."""
    import importlib.util
    import sys
    import types
    if "cv2" not in sys.modules and importlib.util.find_spec("cv2") is None:   # source checkouts may have it
        sys.modules["cv2"] = types.ModuleType("cv2")
    from windows_capture import WindowsCapture
    return WindowsCapture


class WindowCapture:
    """Windows Graphics Capture of one window: only that window's own picture, so overlays on top of it (ours, or
    anything else) never end up in the frames. Frames arrive on the library's thread; grab() returns the newest."""

    def __init__(self, hwnd):
        WindowsCapture = _import_windows_capture()
        self.hwnd = hwnd
        self.lock = threading.Lock()
        self.frame = None
        self.t_frame = 0.0
        self.closed = False
        self.error = None
        self.control = None
        # turning the yellow border off and limiting the frame rate both need Windows 11 / recent Windows 10
        # (Windows Server 2022 and older Windows 10 refuse them when the capture starts): fall back step by step
        for border, interval in ((False, 30), (None, 30), (None, None)):
            try:
                cap = WindowsCapture(cursor_capture=False, draw_border=border, window_hwnd=int(hwnd),
                                     minimum_update_interval=interval)
                cap.event(self.on_frame_arrived)
                cap.event(self.on_closed)
                self.control = cap.start_free_threaded()
                break
            except Exception as e:  # noqa: BLE001
                self.error = e
        if self.control is None:
            raise RuntimeError(f"Windows Graphics Capture unavailable: {self.error}")

    def on_frame_arrived(self, frame, control):
        if self.closed:
            control.stop()
            return
        buf = frame.frame_buffer
        with self.lock:
            self.frame = np.array(buf[:, :, :3])       # copy: the buffer is reused for the next frame
            self.t_frame = time.time()

    def on_closed(self):
        self.closed = True

    def latest(self, max_age=1.0):
        with self.lock:
            if self.frame is None or time.time() - self.t_frame > max_age:
                return None
            return self.frame

    def stop(self):
        self.closed = True
        try:
            self.control.stop()
        except Exception:  # noqa: BLE001
            pass


class Grabber:
    """Frames of the Roblox game area.

    window_only=True (the default, needed when our overlay is visible to screen sharing / streams): Windows Graphics
    Capture of the Roblox window. window_only=False: a screen copy (mss) with our overlay excluded from capture.
    If Windows Graphics Capture can't start, `window_only_failed` is set and the screen copy is used."""
    MAX_W = 1600          # large/4K windows are scaled down: the network sees a 448-wide picture anyway

    def __init__(self):
        self._sct = None          # mss is per-thread: created on first grab in the capture thread
        self.window_only = True
        self.window_only_failed = None
        self._wgc = None

    def _grab_window(self, win):
        hwnd = win["handle"]
        if self._wgc is not None and (self._wgc.hwnd != hwnd or self._wgc.closed):
            self._wgc.stop()
            self._wgc = None
        if self._wgc is None:
            self._wgc = WindowCapture(hwnd)
            t0 = time.time()
            while self._wgc.latest() is None and time.time() - t0 < 2.0:
                time.sleep(0.02)
        img = self._wgc.latest()
        if img is None:
            return None
        # the capture is the whole window frame: crop the game (client) area
        fb = _frame_bounds(hwnd)
        x, y, w, h = win["bounds"]
        if fb is not None:
            sx = img.shape[1] / max(1, fb[2])
            sy = img.shape[0] / max(1, fb[3])
            x0, y0 = int(round((x - fb[0]) * sx)), int(round((y - fb[1]) * sy))
            x1, y1 = x0 + int(round(w * sx)), y0 + int(round(h * sy))
            if 0 <= x0 < x1 <= img.shape[1] and 0 <= y0 < y1 <= img.shape[0]:
                img = img[y0:y1, x0:x1]
        return img

    def _grab_screen(self, win):
        import mss
        if self._sct is None:
            self._sct = mss.mss()
        x, y, w, h = win["bounds"]
        try:
            shot = self._sct.grab({"left": int(x), "top": int(y), "width": int(w), "height": int(h)})
        except Exception:  # noqa: BLE001
            return None
        return np.asarray(shot)[:, :, :3]

    def grab(self, win):
        img = None
        if self.window_only and self.window_only_failed is None:
            try:
                img = self._grab_window(win)
            except Exception as e:  # noqa: BLE001
                print("window capture failed, using screen capture:", e, flush=True)
                self.window_only_failed = str(e)
        if img is None and not (self.window_only and self.window_only_failed is None):
            img = self._grab_screen(win)
        if img is None:
            return None
        if img.shape[1] > self.MAX_W:
            s = self.MAX_W / img.shape[1]
            img = resize_area(np.ascontiguousarray(img), self.MAX_W, int(round(img.shape[0] * s)))
        return np.ascontiguousarray(img)


def set_capture_visible(hwnd, visible):
    """visible=False keeps a window (our overlay) out of all screen capture, screen sharing and streams included."""
    WDA_NONE, WDA_EXCLUDEFROMCAPTURE = 0x0, 0x11
    return bool(user32.SetWindowDisplayAffinity(wintypes.HWND(hwnd), WDA_NONE if visible else WDA_EXCLUDEFROMCAPTURE))


def exclude_from_capture(hwnd):
    return set_capture_visible(hwnd, False)


def _set_exstyle(hwnd, add):
    GWL_EXSTYLE = -20
    get = user32.GetWindowLongPtrW if hasattr(user32, "GetWindowLongPtrW") else user32.GetWindowLongW
    put = user32.SetWindowLongPtrW if hasattr(user32, "SetWindowLongPtrW") else user32.SetWindowLongW
    get.restype = ctypes.c_ssize_t
    get.argtypes = [wintypes.HWND, ctypes.c_int]
    put.restype = ctypes.c_ssize_t
    put.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    h = wintypes.HWND(hwnd)
    put(h, GWL_EXSTYLE, get(h, GWL_EXSTYLE) | add)


WS_EX_LAYERED, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE, WS_EX_TOPMOST = 0x80000, 0x20, 0x80, 0x08000000, 0x8
WM_MOUSEACTIVATE, MA_NOACTIVATE = 0x21, 3


def make_click_through(hwnd):
    """Layered + transparent + no-activate tool window, always on top (the arrows overlay)."""
    _set_exstyle(hwnd, WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TOPMOST)


def make_no_activate(hwnd):
    """Clickable, but clicking it never takes focus from the game (the minimap / map window)."""
    _set_exstyle(hwnd, WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TOPMOST)


def place_window(hwnd, rect):
    """Put our overlay exactly over the game area (physical pixels), topmost, without activating it."""
    HWND_TOPMOST = wintypes.HWND(-1)
    SWP_NOACTIVATE, SWP_SHOWWINDOW = 0x10, 0x40
    x, y, w, h = (int(round(v)) for v in rect)
    user32.SetWindowPos(wintypes.HWND(hwnd), HWND_TOPMOST, x, y, w, h, SWP_NOACTIVATE | SWP_SHOWWINDOW)


# ------------------------------------------------------------------------------------------------ keys
VK = {"w": (0x57,), "a": (0x41,), "s": (0x53,), "d": (0x44,), "up": (0x26,), "down": (0x28,), "left": (0x25,),
      "right": (0x27,), "space": (0x20,), "f8": (0x77,), "i": (0x49,), "esc": (0x1B,)}
DRIVE = {"w": ("w", "up"), "s": ("s", "down"), "a": ("a", "left"), "d": ("d", "right")}


def key_down(name):
    return any(user32.GetAsyncKeyState(v) & 0x8000 for v in VK[name])


class KeySampler(threading.Thread):
    """Driving-key duty (W-S, D-A) since the last take(); counts the player's and the autopilot's presses."""

    def __init__(self, rate=200.0):
        super().__init__(daemon=True)
        self.dt = 1.0 / rate
        self.lock = threading.Lock()
        self.acc = {k: 0.0 for k in DRIVE}
        self.t_last = time.time()
        self._stop = False

    def run(self):
        prev = time.time()
        while not self._stop:
            time.sleep(self.dt)
            now = time.time()
            h, prev = now - prev, now
            downs = {k: any(key_down(n) for n in names) for k, names in DRIVE.items()}
            with self.lock:
                for k, d in downs.items():
                    if d:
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


ULONG_PTR = ctypes.c_size_t


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]


class _U(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
SCAN = {"w": 0x11, "a": 0x1E, "s": 0x1F, "d": 0x20, "i": 0x17, "shift": 0x2A, "f3": 0x3D, "1": 0x02}
KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE = 0x2, 0x8
TAG = 0x4C5432


class Keys:
    """Synthetic key presses (scan codes, which games read) for the autopilot."""

    def __init__(self):
        self.down = set()
        self.t_change = {}          # key -> last time we pressed/released it (the takeover watcher ignores those)

    def set(self, k, on):
        if on == (k in self.down):
            return
        (self.down.add if on else self.down.discard)(k)
        self.t_change[k] = time.time()
        inp = INPUT(type=1)       # INPUT_KEYBOARD
        inp.u.ki = KEYBDINPUT(0, SCAN[k], KEYEVENTF_SCANCODE | (0 if on else KEYEVENTF_KEYUP), 0, TAG)
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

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
    return True
