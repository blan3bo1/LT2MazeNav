"""Window capture helpers (macOS Quartz)."""
import numpy as np
import Quartz

def find_window(owner_substr, title_substr=None, min_w=400):
    best = None
    for w in Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID):
        o = w.get("kCGWindowOwnerName", "") or ""
        t = w.get("kCGWindowName", "") or ""
        b = w["kCGWindowBounds"]
        if owner_substr not in o or w.get("kCGWindowLayer", 0) != 0 or b["Width"] < min_w:
            continue
        if title_substr is not None and title_substr not in t:
            continue
        if best is None or b["Width"] * b["Height"] > best[1]["Width"] * best[1]["Height"]:
            best = (w["kCGWindowNumber"], dict(b))
    return best  # (window_id, bounds in points) or None

def grab(window_id, nominal=True):
    """Return BGR uint8 image of a window (nominal = point resolution, not retina pixels)."""
    opts = Quartz.kCGWindowImageBoundsIgnoreFraming
    if nominal:
        opts |= Quartz.kCGWindowImageNominalResolution
    img = Quartz.CGWindowListCreateImage(Quartz.CGRectNull, Quartz.kCGWindowListOptionIncludingWindow, window_id, opts)
    if img is None:
        return None
    w, h = Quartz.CGImageGetWidth(img), Quartz.CGImageGetHeight(img)
    bpr = Quartz.CGImageGetBytesPerRow(img)
    data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(img))
    a = np.frombuffer(data, np.uint8).reshape(h, bpr // 4, 4)[:, :w, :3]
    return np.ascontiguousarray(a)  # BGRA -> BGR


# ---------------------------------------------------------------------------------------------------------------
# Robust grabbing. In some freshly started processes CGWindowListCreateImage blocks forever inside
# ScreenCaptureKit (SLSWindowListCreateImageProxying waits on replayd). WindowGrabber probes the fast Quartz path
# once with a timeout and otherwise falls back to the `screencapture` CLI (~120 ms per frame).
import os, subprocess, tempfile, threading


class WindowGrabber:
    def __init__(self, probe_timeout=3.0, half=True):
        self.mode = None
        self.half = half
        self.probe_timeout = probe_timeout
        self._tmp = os.path.join(tempfile.gettempdir(), f"lt2nav_grab_{os.getpid()}.jpg")

    def _probe(self, window_id):
        box = {}
        t = threading.Thread(target=lambda: box.setdefault("img", grab(window_id)), daemon=True)
        t.start(); t.join(self.probe_timeout)
        self.mode = "quartz" if "img" in box and box["img"] is not None else "screencapture"
        return box.get("img")

    def _screencapture(self, window_id):
        import cv2
        r = subprocess.run(["screencapture", "-x", "-o", "-t", "jpg", "-l", str(window_id), self._tmp],
                           capture_output=True, timeout=5)
        if r.returncode != 0 or not os.path.exists(self._tmp):
            return None
        img = cv2.imread(self._tmp, cv2.IMREAD_REDUCED_COLOR_2 if self.half else cv2.IMREAD_COLOR)  # Retina: decode at half size
        try:
            os.remove(self._tmp)
        except OSError:
            pass
        return img

    def grab(self, window_id, width_pt=None):
        """BGR image of the window at point resolution (width_pt = window width in points, for retina downscale)."""
        import cv2
        if self.mode is None:
            img = self._probe(window_id)
            if img is not None:
                return img
        img = grab(window_id) if self.mode == "quartz" else self._screencapture(window_id)
        if img is not None and width_pt and img.shape[1] > width_pt * 1.2:
            h = int(round(img.shape[0] * width_pt / img.shape[1]))
            img = cv2.resize(img, (int(width_pt), h), interpolation=cv2.INTER_AREA)
        return img


def find_roblox_player():
    """(window_id, bounds) of the Roblox game client (not Studio)."""
    best = None
    for w in Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID):
        if (w.get("kCGWindowOwnerName") or "") != "Roblox" or w.get("kCGWindowLayer", 0) != 0:
            continue
        b = dict(w["kCGWindowBounds"])
        if b["Width"] < 300 or b["Height"] < 200:
            continue
        if best is None or b["Width"] * b["Height"] > best[1]["Width"] * best[1]["Height"]:
            best = (w["kCGWindowNumber"], b)
    return best
