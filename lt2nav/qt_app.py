"""Windows / Linux overlay (Qt): draws the AR navigation arrows over the Roblox window.

  python -m lt2nav.qt_app [--dest fineart|cavern|entrance] [--door N] [--fps 15] [--debug]

Same behaviour as the macOS app (overlay_app.py): a transparent, click-through, always-on-top window follows
the Roblox game area and draws the AR arrows; a second small window draws the HUD (turn-by-turn box, minimap, big
map; lt2nav/hud.py) and takes clicks without ever taking focus from Roblox. A tray icon menu picks the destination,
autopilot, display options, pause, quit; F8 toggles the autopilot and pressing a driving key yourself takes
over. The shared work happens in worker.Worker.
"""
import argparse
import sys
import threading
import time
import traceback

import numpy as np
from PySide6.QtCore import Qt, QTimer, QPointF, QRectF
from PySide6.QtGui import (QAction, QActionGroup, QColor, QFont, QFontMetricsF, QIcon, QImage, QPainter, QPainterPath,
                           QPen, QPixmap, QPolygonF)
from PySide6.QtWidgets import QApplication, QLabel, QMenu, QMessageBox, QPushButton, QSystemTrayIcon, QVBoxLayout, QWidget

from .backends import current
from .hud import CORNERS, OPACITIES, Hud
from .settings import Settings
from .paths import LOGS
from .worker import Worker, shutdown_and_exit
from .world import DESTINATIONS, PLACE_CATS, WAYPOINT

TAKEOVER_KEYS = ("w", "a", "s", "d", "up", "down", "left", "right", "space")


def qcolor(rgba, fade=1.0):
    r, g, b, a = rgba
    return QColor.fromRgbF(r, g, b, a * fade)


class KeyWatcher(threading.Thread):
    """Polls F8 and the driving keys (the overlay never has keyboard focus). Edges are queued for the UI timer.
    Keys the autopilot itself is pressing (or just changed) aren't counted as the player taking over."""

    def __init__(self, backend, autopilot):
        super().__init__(daemon=True)
        self.be, self.ap = backend, autopilot
        self.events = []
        self.lock = threading.Lock()

    def run(self):
        prev = {}
        while True:
            time.sleep(0.02)
            try:
                now = time.time()
                for name in ("f8", "esc") + TAKEOVER_KEYS:
                    d = self.be.key_down(name)
                    if d and not prev.get(name):
                        own = False
                        k = self.ap.keys
                        if k is not None and name in ("w", "a", "s", "d"):
                            own = name in k.down or now - k.t_change.get(name, 0.0) < 0.25
                        if not own:
                            with self.lock:
                                self.events.append(name)
                    prev[name] = d
            except Exception:  # noqa: BLE001
                time.sleep(0.5)

    def take(self):
        with self.lock:
            ev, self.events = self.events, []
        return ev


class Overlay(QWidget):
    def __init__(self, worker, backend):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool | Qt.WindowTransparentForInput
                         | Qt.WindowDoesNotAcceptFocus | Qt.NoDropShadowWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.worker, self.be = worker, backend
        self.state = None
        self.show_arrows = True
        self.fade = 0.0
        self.autopilot_status = ""
        self.debug_text = ""
        self._native_done = False
        self._capture_visible = None
        self.rect_native = None

    def place(self, rect, capture_visible):
        """rect: game area in the backend's native pixels."""
        if rect == self.rect_native and self.isVisible() and capture_visible == self._capture_visible:
            return
        self.rect_native = rect
        if not self.isVisible():
            self.show()
        if sys.platform == "win32":
            if not self._native_done:
                self.be.make_click_through(int(self.winId()))
                self._native_done = True
            if capture_visible != self._capture_visible:
                if not self.be.set_capture_visible(int(self.winId()), capture_visible) and not capture_visible:
                    print("warning: couldn't exclude the overlay from screen capture (Windows 10 2004+ needed)", flush=True)
            self.be.place_window(int(self.winId()), rect)
        else:
            dpr = 1.0 if getattr(self.be, "LOGICAL_COORDS", False) else (self.devicePixelRatioF() or 1.0)
            x, y, w, h = (int(round(v / dpr)) for v in rect)
            self.setGeometry(x, y, w, h)
        self._capture_visible = capture_visible

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setCompositionMode(QPainter.CompositionMode_Source)
        p.fillRect(self.rect(), Qt.transparent)
        p.setCompositionMode(QPainter.CompositionMode_SourceOver)
        W, H = self.width(), self.height()
        st = self.state
        self.fade = min(1.0, self.fade + 0.12) if st is not None and st.get("shapes") else 0.0
        if st is not None and self.show_arrows:
            # shapes come in native pixels of the game area: map them onto this widget
            nw = self.rect_native[2] if self.rect_native else W
            k = W / max(1.0, nw)
            p.save()
            p.scale(k, k)
            for sh in st["shapes"]:
                pts = sh["poly"]
                if not np.all(np.isfinite(pts)):
                    continue
                poly = QPolygonF([QPointF(float(a), float(b)) for a, b in pts])
                path = QPainterPath()
                path.addPolygon(poly)
                path.closeSubpath()
                p.fillPath(path, qcolor(sh["fill"], self.fade))
                if "stroke" in sh:
                    p.setPen(QPen(qcolor(sh["stroke"]), 1.5 / k))
                    p.drawPath(path)
            pin = st.get("pin")
            if pin is not None:
                (tx, ty), (bx, by) = pin["top"], pin["base"]
                c = qcolor((1.0, 0.78, 0.15, 0.9))
                p.setPen(QPen(c, 3 / k))
                p.drawLine(QPointF(bx, by), QPointF(tx, ty))
                p.setPen(Qt.NoPen)
                p.setBrush(c)
                p.drawEllipse(QPointF(tx, ty), 11 / k, 11 / k)
            p.restore()
        self.draw_hud(p, W, H, st)
        p.end()

    def draw_hud(self, p, W, H, st):
        lines = self.worker.hud_lines(st, self.autopilot_status, self.debug_text)
        if not lines:
            return
        fonts = []
        for t, s, b, _ in lines:
            f = QFont()
            f.setPixelSize(int(s * 1.1))
            f.setBold(b)
            fonts.append((f, QFontMetricsF(f)))
        sizes = [(fm.horizontalAdvance(t), fm.height()) for (t, *_), (_, fm) in zip(lines, fonts)]
        w = max(s[0] for s in sizes) + 28
        h = sum(s[1] for s in sizes) + 16
        x0, y0 = (W - w) / 2, 70
        p.setPen(Qt.NoPen)
        p.setBrush(qcolor((0.05, 0.07, 0.1, 0.72)))
        p.drawRoundedRect(QRectF(x0, y0, w, h), 10, 10)
        y = y0 + 8
        for (t, s, b, c), (f, fm), (tw, th) in zip(lines, fonts, sizes):
            p.setFont(f)
            p.setPen(qcolor(c))
            p.drawText(QPointF((W - tw) / 2, y + fm.ascent()), t)
            y += th


# --------------------------------------------------------------------------------------------- HUD painting
_fonts = {}


def _font(size, bold):
    key = (round(size * 2), bold)
    if key not in _fonts:
        f = QFont()
        f.setPixelSize(max(1, int(round(size * 1.08))))
        f.setBold(bold)
        _fonts[key] = (f, QFontMetricsF(f))
    return _fonts[key]


def paint_cmds(p, cmds, images):
    """Paint lt2nav.hud drawing commands with a QPainter (already translated to overlay coordinates)."""
    from PySide6.QtCore import Qt as _Qt
    from PySide6.QtGui import QBrush, QTransform
    clips = 0
    for c in cmds:
        op = c[0]
        if op == "rect":
            _, x, y, w, h, r, fill, stroke, sw = c
            p.setBrush(QBrush(qcolor(fill)) if fill else _Qt.NoBrush)
            p.setPen(QPen(qcolor(stroke), sw) if stroke else _Qt.NoPen)
            p.drawRoundedRect(QRectF(x, y, w, h), r, r)
        elif op == "clip":
            _, x, y, w, h, r = c
            p.save(); clips += 1
            path = QPainterPath(); path.addRoundedRect(QRectF(x, y, w, h), r, r)
            p.setClipPath(path, _Qt.IntersectClip)
        elif op == "unclip":
            if clips:
                p.restore(); clips -= 1
        elif op == "image":
            _, key, (u0, v0, u1, v1), m, alpha = c
            img = images.get(key)
            if img is None or img.isNull() or u1 <= u0 or v1 <= v0:
                continue
            p.save()
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            a, b, cc, d, tx, ty = m
            p.setTransform(QTransform(a, b, cc, d, tx, ty), True)
            p.setOpacity(alpha)
            src = QRectF(u0, v0, u1 - u0, v1 - v0)
            p.drawImage(src, img, src)
            p.restore()
        elif op == "line":
            _, pts, col, w = c
            pen = QPen(qcolor(col), w)
            pen.setCapStyle(_Qt.RoundCap); pen.setJoinStyle(_Qt.RoundJoin)
            p.setPen(pen); p.setBrush(_Qt.NoBrush)
            p.drawPolyline(QPolygonF([QPointF(float(a), float(b)) for a, b in pts]))
        elif op == "poly":
            _, pts, fill, stroke, sw = c
            p.setBrush(QBrush(qcolor(fill)) if fill else _Qt.NoBrush)
            p.setPen(QPen(qcolor(stroke), sw) if stroke else _Qt.NoPen)
            p.drawPolygon(QPolygonF([QPointF(float(a), float(b)) for a, b in pts]))
        elif op == "circle":
            _, cx, cy, r, fill, stroke, sw = c
            p.setBrush(QBrush(qcolor(fill)) if fill else _Qt.NoBrush)
            p.setPen(QPen(qcolor(stroke), sw) if stroke else _Qt.NoPen)
            p.drawEllipse(QPointF(cx, cy), r, r)
        elif op == "text":
            _, t, x, y, size, bold, col, align = c
            f, fm = _font(size, bold)
            w = fm.horizontalAdvance(t)
            x0 = x if align == "l" else x - w / 2 if align == "c" else x - w
            p.setFont(f); p.setPen(qcolor(col))
            p.drawText(QPointF(x0, y + fm.ascent()), t)
    while clips:
        p.restore(); clips -= 1


class HudWindow(QWidget):
    """The minimap / turn-by-turn / big map window. Clickable, but never takes focus from the game."""

    def __init__(self, hud, worker, backend):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool | Qt.WindowDoesNotAcceptFocus
                         | Qt.NoDropShadowWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.NoFocus)
        self.hud, self.worker, self.be = hud, worker, backend
        self.cmds = []
        self.origin = (0.0, 0.0)          # this window's top-left in overlay coordinates
        self.images = {}
        self._img_src = {}
        self._native_done = False
        self._capture_visible = None
        self.setMouseTracking(False)

    def nativeEvent(self, event_type, message):
        # Windows: a click must not activate this window (Roblox keeps keyboard focus, the autopilot keeps working)
        if sys.platform == "win32" and event_type == b"windows_generic_MSG":
            try:
                from ctypes import wintypes
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == self.be.WM_MOUSEACTIVATE:
                    return True, self.be.MA_NOACTIVATE
            except Exception:  # noqa: BLE001
                pass
        return False, 0

    def update_images(self):
        for k, png in self.worker.images.items():
            if self._img_src.get(k) is not png:
                self._img_src[k] = png
                self.images[k] = QImage.fromData(png)        # PNG or JPEG

    def place(self, game_native, game_logical_w, region, capture_visible):
        """game_native: game area (native px); region: HUD rect in overlay (logical) coordinates."""
        gx, gy, gw, gh = game_native
        k = gw / max(1.0, game_logical_w)          # native px per overlay unit
        rx, ry, rw, rh = region
        self.origin = (rx, ry)
        if not self.isVisible():
            self.show()
        if sys.platform == "win32":
            if not self._native_done:
                self.be.make_no_activate(int(self.winId()))
                self._native_done = True
            if capture_visible != self._capture_visible:
                self.be.set_capture_visible(int(self.winId()), capture_visible)
                self._capture_visible = capture_visible
            self.be.place_window(int(self.winId()), (gx + rx * k, gy + ry * k, rw * k, rh * k))
        else:
            dpr = 1.0 if getattr(self.be, "LOGICAL_COORDS", False) else (self.devicePixelRatioF() or 1.0)
            x, y = (gx + rx * k) / dpr, (gy + ry * k) / dpr
            self.setGeometry(int(round(x)), int(round(y)), int(round(rw * k / dpr)), int(round(rh * k / dpr)))
        self.scale_k = self.width() / max(1.0, rw)

    def _hud_point(self, ev):
        k = getattr(self, "scale_k", 1.0)
        pos = ev.position()
        return self.origin[0] + pos.x() / k, self.origin[1] + pos.y() / k

    def mousePressEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            return
        self.hud.press(*self._hud_point(ev))
        self.update()

    def mouseMoveEvent(self, ev):
        if ev.buttons() & Qt.LeftButton:
            self.hud.drag(*self._hud_point(ev))
            self.update()

    def mouseReleaseEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            return
        self.hud.release(*self._hud_point(ev))
        self.update()

    def wheelEvent(self, ev):
        d = ev.angleDelta().y() / 120.0 or ev.pixelDelta().y() / 30.0       # wheel notches (or trackpad pixels)
        if d:
            self.hud.scroll(*self._hud_point(ev), float(d))
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setCompositionMode(QPainter.CompositionMode_Source)
        p.fillRect(self.rect(), Qt.transparent)
        p.setCompositionMode(QPainter.CompositionMode_SourceOver)
        k = getattr(self, "scale_k", 1.0)
        p.scale(k, k)
        p.translate(-self.origin[0], -self.origin[1])
        paint_cmds(p, self.cmds, self.images)
        p.end()


def app_icon():
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(40, 120, 255))
    p.setPen(Qt.NoPen)
    p.drawEllipse(2, 2, 60, 60)
    p.setBrush(Qt.white)
    p.drawPolygon(QPolygonF([QPointF(32, 10), QPointF(50, 46), QPointF(32, 38), QPointF(14, 46)]))
    p.end()
    return QIcon(pm)


class App:
    def __init__(self, args):
        self.args = args
        self.be = current()
        self.settings = Settings()
        self.worker = Worker(self.be, args.dest, args.door, args.fps, debug=args.debug,
                             stream_visible=self.settings["stream_visible"])
        self.worker.auto_panel = self.settings["auto_stats_panel"]
        self.worker.zoom = self.settings["camera_zoom"]
        self.worker.start()
        self.overlay = Overlay(self.worker, self.be)
        self.overlay.show_arrows = self.settings["show_arrows"]
        self.hud = Hud(self.worker, self.settings)
        self.hudwin = HudWindow(self.hud, self.worker, self.be)
        self.keys = KeyWatcher(self.be, self.worker.autopilot)
        self.keys.start()
        self.menu = self.build_menu()
        self.icon = app_icon()
        self.control = None
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray = QSystemTrayIcon(self.icon)
            self.tray.setToolTip("LT2 Maze Nav")
            self.tray.setContextMenu(self.menu)
            self.tray.activated.connect(lambda r: self.menu.popup(self.tray.geometry().center())
                                        if r == QSystemTrayIcon.Trigger else None)
            self.tray.show()
        else:                       # e.g. GNOME without a tray extension: a small control window instead
            self.tray = None
            self.control = QWidget()
            self.control.setWindowTitle("LT2 Maze Nav")
            self.control.setWindowIcon(self.icon)
            lay = QVBoxLayout(self.control)
            self.control_label = QLabel("Running. Use the menu to change the destination.")
            btn = QPushButton("Menu")
            btn.setMenu(self.menu)
            lay.addWidget(self.control_label)
            lay.addWidget(btn)
            self.control.show()
        self.timer = QTimer()
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        self._rlog = None

    def build_menu(self):
        m = QMenu()
        m.aboutToShow.connect(self.refresh_menu)
        self.dest_group = QActionGroup(m)
        self.dest_actions = {}
        subs = {c: QMenu(c, m) for c in PLACE_CATS}
        for k, d in list(DESTINATIONS.items()) + [(WAYPOINT, {"label": "Waypoint (set on the map)"})]:
            c = d.get("cat")
            a = QAction(d["label"], m, checkable=True)
            a.triggered.connect(lambda _=False, k=k: self.worker.set_dest(k))
            self.dest_group.addAction(a); (subs[c] if c in subs else m).addAction(a); self.dest_actions[k] = a
            if k == "entrance":
                m.addSeparator()
                for sm in subs.values():
                    m.addMenu(sm)
                m.addSeparator()
        a = QAction("Open map…", m)
        a.triggered.connect(lambda: setattr(self.hud, "big_open", True))
        m.addAction(a)
        self.clear_wp_action = QAction("Clear waypoint", m)
        self.clear_wp_action.triggered.connect(self.worker.clear_waypoint)
        m.addAction(self.clear_wp_action)
        m.addSeparator()
        self.ap_action = QAction("Autopilot (F8)", m, checkable=True)
        self.ap_action.triggered.connect(lambda _=False: self.toggle_autopilot())
        m.addAction(self.ap_action)
        m.addSeparator()
        dm = m.addMenu("Display")
        self.display_actions = {}
        for key, label in (("show_arrows", "Navigation arrows"), ("show_minimap", "Minimap"),
                           ("show_directions", "Turn-by-turn directions")):
            a = QAction(label, dm, checkable=True)
            a.triggered.connect(lambda on, key=key: self.set_setting(key, on))
            dm.addAction(a); self.display_actions[key] = a
        dm.addSeparator()
        a = QAction("Visible in screen sharing / streams", dm, checkable=True)
        a.triggered.connect(lambda on: self.set_setting("stream_visible", on))
        if sys.platform.startswith("linux"):
            a.setEnabled(False)
            a.setText("Visible in screen sharing / streams (always, on Linux)")
        dm.addAction(a); self.display_actions["stream_visible"] = a
        dm.addSeparator()
        a = QAction("Open Roblox debug stats for exact position (Shift+F3)", dm, checkable=True)
        a.triggered.connect(lambda on: self.set_setting("auto_stats_panel", on))
        dm.addAction(a); self.display_actions["auto_stats_panel"] = a
        dm.addSeparator()
        self.corner_actions, self.opacity_actions, self.zoom_actions = {}, {}, {}
        for title, choices, key, conv, store in (
                ("Map position", list(zip(CORNERS, ("Bottom right", "Bottom left", "Top right", "Top left"))),
                 "hud_corner", str, self.corner_actions),
                ("Map opacity", list(OPACITIES), "hud_opacity", float, self.opacity_actions),
                ("Camera distance (scroll zoom)", [("close", "Close"), ("normal", "Normal"), ("far", "Far (Roblox's default)")], "camera_zoom", str, self.zoom_actions)):
            sm = dm.addMenu(title)
            g = QActionGroup(sm)
            for val, name in choices:
                a = QAction(name, sm, checkable=True)
                a.triggered.connect(lambda _=False, key=key, val=val, conv=conv: self.pick_setting(key, conv(val)))
                g.addAction(a); sm.addAction(a); store[val] = a
        m.addSeparator()
        self.pause_action = QAction("Pause", m, checkable=True)
        self.pause_action.triggered.connect(lambda on: setattr(self.worker, "paused", on))
        m.addAction(self.pause_action)
        m.addSeparator()
        q = QAction("Quit LT2 Nav", m)
        q.triggered.connect(self.quit)
        m.addAction(q)
        self.refresh_menu()
        return m

    def refresh_menu(self):
        has_wp = WAYPOINT in DESTINATIONS
        for k, a in self.dest_actions.items():
            a.setChecked(k == self.worker.dest)
        self.dest_actions[WAYPOINT].setEnabled(has_wp)
        self.clear_wp_action.setEnabled(has_wp)
        for key, a in self.display_actions.items():
            a.setChecked(bool(self.settings[key]) or (key == "stream_visible" and sys.platform.startswith("linux")))
        for c, a in self.corner_actions.items():
            a.setChecked(self.settings["hud_corner"] == c)
        for o, a in self.opacity_actions.items():
            a.setChecked(abs(self.settings["hud_opacity"] - o) < 0.01)
        for z, a in self.zoom_actions.items():
            a.setChecked(self.settings["camera_zoom"] == z)

    def pick_setting(self, key, val):
        self.settings[key] = val
        if key == "camera_zoom":
            self.worker.set_zoom(val)

    def set_setting(self, key, on):
        self.settings[key] = bool(on)
        if key == "show_arrows":
            self.overlay.show_arrows = bool(on)
        elif key == "stream_visible":
            self.worker.set_stream_visible(on)
        elif key == "auto_stats_panel":
            self.worker.auto_panel = bool(on)

    def toggle_autopilot(self):
        ap = self.worker.autopilot
        if not ap.enabled and not self.be.post_access_ok(prompt=True):
            ap.status = "Autopilot can't send keys in this session"
            ap.t_status = time.time()
        else:
            ap.toggle()
        self.ap_action.setChecked(ap.enabled)

    def quit(self):
        shutdown_and_exit(self.worker)

    def capture_visible(self):
        """May our windows show up in screen capture? Only if the user wants that and our own frames can't see them."""
        return bool(self.settings["stream_visible"]) and self.worker.capture_isolated()

    def tick(self):
        w, ov, hw = self.worker, self.overlay, self.hudwin
        try:
            for ev in self.keys.take():
                if ev == "f8":
                    self.toggle_autopilot()
                elif ev == "esc":
                    self.hud.big_open = False
                elif w.autopilot.enabled:
                    w.autopilot.disengage("Autopilot off (you took over)")
            ap = w.autopilot
            if ap.enabled != self.ap_action.isChecked():
                self.ap_action.setChecked(ap.enabled)
            with w.lock:
                latest = w.latest
            if self.control is not None:
                self.control_label.setText(w.message or (ap.status if ap.enabled else "Running"))
            win = w.win
            if w.paused or win is None or not self.be.frontmost(win):
                if ov.isVisible():
                    ov.hide()
                if hw.isVisible():
                    hw.hide()
                return
            if latest is None:
                rect, st = win["content"], None
            else:
                if self.args.debug and self._rlog is None:
                    LOGS.mkdir(parents=True, exist_ok=True)
                    self._rlog = open(LOGS / "render_debug.jsonl", "a")
                rect, st = w.frame_shapes(latest, self._rlog)
            ov.debug_text = w.debug_text(st) if self.args.debug and st is not None else ""
            ov.autopilot_status = ap.status if (ap.enabled or time.time() - ap.t_status < 4.0) else ""
            vis = self.capture_visible()
            ov.place(tuple(rect), vis)
            ov.state = st
            ov.update()
            # the HUD window: placed over the HUD's own rect only, so the rest of the game still gets clicks
            W, H = ov.width(), ov.height()
            region = self.hud.region(W, H, st)
            if region is None:
                if hw.isVisible():
                    hw.hide()
            else:
                hw.update_images()
                hw.cmds = self.hud.build(W, H, st)
                hw.place(tuple(rect), W, region, vis)      # Windows: SetWindowPos puts it above the overlay
                if sys.platform != "win32":
                    hw.raise_()
                hw.update()
        except Exception:  # noqa: BLE001
            traceback.print_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="fineart", choices=list(DESTINATIONS))
    ap.add_argument("--door", type=int, default=None, help="override today's maze door slot (0-7)")
    ap.add_argument("--fps", type=float, default=15.0, help="max capture rate")
    ap.add_argument("--debug", action="store_true", help="show update rate / tracker info in the HUD")
    args = ap.parse_args()
    qapp = QApplication(sys.argv[:1])
    qapp.setQuitOnLastWindowClosed(False)
    qapp.setApplicationName("LT2 Maze Nav")
    be = current()
    problem = getattr(be, "session_problem", lambda: None)()
    if problem:
        QMessageBox.critical(None, "LT2 Maze Nav", problem)
        return 1
    app = App(args)
    qapp.aboutToQuit.connect(lambda: shutdown_and_exit(app.worker))   # session end / other quit paths
    code = qapp.exec()
    shutdown_and_exit(app.worker, code)


if __name__ == "__main__":
    sys.exit(main())
