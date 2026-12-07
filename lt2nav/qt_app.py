"""Windows / Linux overlay (Qt): draws the AR navigation arrows over the Roblox window.

  python -m lt2nav.qt_app [--dest fineart|cavern|entrance] [--door N] [--fps 15] [--debug]

Same behaviour as the macOS app (overlay_app.py): a transparent, click-through, always-on-top window follows
the Roblox game area; a tray icon menu picks the destination, model, autopilot, minimap, pause, quit; F8 toggles
the autopilot and pressing a driving key yourself takes over. The shared work happens in worker.Worker.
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
from .modelstore import MODELS, active_model
from .paths import LOGS
from .worker import Worker, shutdown_and_exit
from .world import DESTINATIONS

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
                for name in ("f8",) + TAKEOVER_KEYS:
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
        self.show_minimap = True
        self.fade = 0.0
        self.autopilot_status = ""
        self.debug_text = ""
        self.mini_png = None
        self.mini_img = None
        self._native_done = False
        self.rect_native = None

    def place(self, rect):
        """rect: game area in the backend's native pixels."""
        if rect == self.rect_native and self.isVisible():
            return
        self.rect_native = rect
        if not self.isVisible():
            self.show()
        if sys.platform == "win32":
            if not self._native_done:
                self.be.make_click_through(int(self.winId()))
                if not self.be.exclude_from_capture(int(self.winId())):
                    print("warning: couldn't exclude the overlay from screen capture (Windows 10 2004+ needed)", flush=True)
                self._native_done = True
            self.be.place_window(int(self.winId()), rect)
        else:
            dpr = 1.0 if getattr(self.be, "LOGICAL_COORDS", False) else (self.devicePixelRatioF() or 1.0)
            x, y, w, h = (int(round(v / dpr)) for v in rect)
            self.setGeometry(x, y, w, h)

    def set_mini(self, png):
        if png is not None and png is not self.mini_png:
            self.mini_png = png
            self.mini_img = QImage.fromData(png, "PNG")

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setCompositionMode(QPainter.CompositionMode_Source)
        p.fillRect(self.rect(), Qt.transparent)
        p.setCompositionMode(QPainter.CompositionMode_SourceOver)
        W, H = self.width(), self.height()
        st = self.state
        self.fade = min(1.0, self.fade + 0.12) if st is not None and st.get("shapes") else 0.0
        if st is not None:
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
        if self.show_minimap and self.mini_img is not None and not self.mini_img.isNull() and st is not None \
                and st.get("inside", 0) >= 0.5:
            iw, ih = self.mini_img.width(), self.mini_img.height()
            k = min(1.0, (W * 0.28) / iw)
            p.setOpacity(0.92)
            p.drawImage(QRectF(W - iw * k - 12, H - ih * k - 12, iw * k, ih * k), self.mini_img)
            p.setOpacity(1.0)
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
        self.worker = Worker(self.be, args.dest, args.door, args.fps, debug=args.debug)
        self.worker.start()
        self.overlay = Overlay(self.worker, self.be)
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
        g = QActionGroup(m)
        self.dest_actions = {}
        for k, d in DESTINATIONS.items():
            a = QAction(d["label"], m, checkable=True)
            a.setChecked(k == self.worker.dest)
            a.triggered.connect(lambda _=False, k=k: self.worker.set_dest(k))
            g.addAction(a); m.addAction(a); self.dest_actions[k] = a
        m.addSeparator()
        a = QAction("I'm at the maze entrance (reset position)", m)
        a.triggered.connect(self.reset_entrance)
        m.addAction(a)
        self.ap_action = QAction("Autopilot (F8)", m, checkable=True)
        self.ap_action.triggered.connect(lambda _=False: self.toggle_autopilot())
        m.addAction(self.ap_action)
        m.addSeparator()
        mm = m.addMenu("Model")
        gm = QActionGroup(mm)
        cur = active_model()
        for k, (label, *_r) in MODELS.items():
            a = QAction(label, mm, checkable=True)
            a.setChecked(k == cur)
            a.triggered.connect(lambda _=False, k=k: self.worker.set_model(k))
            gm.addAction(a); mm.addAction(a)
        m.addSeparator()
        self.mini_action = QAction("Show minimap", m, checkable=True)
        self.mini_action.setChecked(True)
        self.mini_action.triggered.connect(lambda on: setattr(self.overlay, "show_minimap", on))
        m.addAction(self.mini_action)
        self.pause_action = QAction("Pause", m, checkable=True)
        self.pause_action.triggered.connect(lambda on: setattr(self.worker, "paused", on))
        m.addAction(self.pause_action)
        m.addSeparator()
        q = QAction("Quit LT2 Nav", m)
        q.triggered.connect(self.quit)
        m.addAction(q)
        return m

    def reset_entrance(self):
        if self.worker.engine is not None:
            self.worker.reset_request = True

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

    def tick(self):
        w, ov = self.worker, self.overlay
        try:
            for ev in self.keys.take():
                if ev == "f8":
                    self.toggle_autopilot()
                elif w.autopilot.enabled:
                    w.autopilot.disengage("Autopilot off (you took over)")
            ap = w.autopilot
            if ap.enabled != self.ap_action.isChecked():
                self.ap_action.setChecked(ap.enabled)
            with w.lock:
                latest, mini = w.latest, w.minimap
            if self.control is not None:
                self.control_label.setText(w.message or (ap.status if ap.enabled else "Running"))
            win = w.win
            if w.paused or win is None or not self.be.frontmost(win):
                if ov.isVisible():
                    ov.hide()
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
            ov.place(tuple(rect))
            ov.state = st
            ov.set_mini(mini)
            ov.update()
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
