"""Continuous capture of one window with ScreenCaptureKit (macOS 12.3+).

The `screencapture` CLI fallback writes a full-resolution file per call (~0.5-0.8 s on a Retina screen), which
starves the tracker. An SCStream delivers frames of just the Roblox window, already downscaled, at up to `fps`;
`latest()` returns the newest frame and the time it was captured.
"""
import threading
import time

import numpy as np
import objc
import ScreenCaptureKit as SCK
import CoreMedia as CM
import Quartz
from Foundation import NSObject

try:
    import dispatch
    _QUEUE = dispatch.dispatch_queue_create(b"lt2nav.capture", None)
except Exception:  # noqa: BLE001
    _QUEUE = None


def _wait(fn, timeout=5.0):
    """Call an ObjC API that takes a completion handler(result, error); return (result, error)."""
    box, ev = {}, threading.Event()

    def done(*args):
        box["args"] = args
        ev.set()
    fn(done)
    if not ev.wait(timeout):
        return None, "timeout"
    a = box["args"]
    return (a[0] if len(a) > 1 else None), a[-1]


class _Output(NSObject):
    def initWithOwner_(self, owner):
        self = objc.super(_Output, self).init()
        if self is None:
            return None
        self.owner = owner
        return self

    def stream_didOutputSampleBuffer_ofType_(self, stream, sbuf, kind):
        if kind != SCK.SCStreamOutputTypeScreen:
            return
        try:
            pb = CM.CMSampleBufferGetImageBuffer(sbuf)
            if pb is None:
                return
            Quartz.CVPixelBufferLockBaseAddress(pb, 1)
            try:
                w = Quartz.CVPixelBufferGetWidth(pb)
                h = Quartz.CVPixelBufferGetHeight(pb)
                bpr = Quartz.CVPixelBufferGetBytesPerRow(pb)
                base = Quartz.CVPixelBufferGetBaseAddress(pb)
                buf = base.as_buffer(bpr * h)
                img = np.frombuffer(buf, np.uint8).reshape(h, bpr // 4, 4)[:, :w, :3].copy()  # BGRA -> BGR
            finally:
                Quartz.CVPixelBufferUnlockBaseAddress(pb, 1)
            self.owner._push(img)
        except Exception:  # noqa: BLE001
            pass

    def stream_didStopWithError_(self, stream, err):
        self.owner._stopped = True




class SCKWindowStream:
    def __init__(self, fps=20, max_width=1280):
        self.fps, self.max_width = fps, max_width
        self.stream = None
        self.window_id = None
        self.size = None
        self._lock = threading.Lock()
        self._frame = None
        self._t = 0.0
        self._n = 0
        self._stopped = False
        self._out = _Output.alloc().initWithOwner_(self)

    def _push(self, img):
        with self._lock:
            self._frame, self._t = img, time.time()
            self._n += 1

    def _find(self, window_id):
        content, err = _wait(lambda cb: SCK.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(True, True, cb))
        if content is None:
            raise RuntimeError(f"ScreenCaptureKit unavailable: {err}")
        for w in content.windows():
            if w.windowID() == window_id:
                return w
        return None

    def start(self, window_id, width_pt, height_pt):
        """(Re)start streaming the given window at ~point resolution (capped at max_width)."""
        self.stop()
        win = self._find(window_id)
        if win is None:
            raise RuntimeError("window not found")
        filt = SCK.SCContentFilter.alloc().initWithDesktopIndependentWindow_(win)
        cfg = SCK.SCStreamConfiguration.alloc().init()
        scale = min(1.0, self.max_width / max(width_pt, 1))
        W, H = int(width_pt * scale) // 2 * 2, int(height_pt * scale) // 2 * 2
        cfg.setWidth_(W)
        cfg.setHeight_(H)
        cfg.setMinimumFrameInterval_(CM.CMTimeMake(1, int(self.fps)))
        cfg.setPixelFormat_(int.from_bytes(b"BGRA", "big"))
        cfg.setShowsCursor_(False)
        cfg.setQueueDepth_(3)
        st = SCK.SCStream.alloc().initWithFilter_configuration_delegate_(filt, cfg, self._out)
        ok, err = st.addStreamOutput_type_sampleHandlerQueue_error_(self._out, SCK.SCStreamOutputTypeScreen, _QUEUE, None)
        if not ok:
            raise RuntimeError(f"addStreamOutput failed: {err}")
        _, err = _wait(lambda cb: st.startCaptureWithCompletionHandler_(lambda e: cb(e)))
        if err is not None and err != "timeout":
            raise RuntimeError(f"startCapture failed: {err}")
        self.stream, self.window_id, self.size, self._stopped = st, window_id, (W, H), False

    def stop(self):
        if self.stream is not None:
            st, self.stream = self.stream, None
            try:
                _wait(lambda cb: st.stopCaptureWithCompletionHandler_(lambda e: cb(e)), timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
        with self._lock:
            self._frame = None

    def latest(self):
        """(BGR image, capture time, frame counter) of the newest frame, or (None, 0, n)."""
        with self._lock:
            return self._frame, self._t, self._n
