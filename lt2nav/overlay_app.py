"""macOS overlay: draws AR navigation arrows over the Roblox (Lumber Tycoon 2) window.

  .venv/bin/python -m lt2nav.overlay_app [--dest fineart|cavern] [--door N] [--fps 8]

A transparent, click-through window follows the Roblox game window and draws the AR arrows. A worker thread grabs
the game frame, reads the exact position from Roblox's debug stats, plans the route and fits the camera (NavEngine),
and hands the resulting shapes to the view.
A second, small non-activating panel draws the HUD (turn-by-turn box, minimap, big map; lt2nav/hud.py): it takes
clicks without activating this app, so Roblox keeps keyboard focus.
Menu-bar item "LT2 Nav": destination / waypoint, map, autopilot, display options, pause, quit.
The route is drawn at display rate (30 Hz) from the camera pose, extrapolated between updates.
Autopilot: F8 or the menu toggles it; pressing W/A/S/D/arrows/space yourself takes over (turns it off).
"""
import argparse
import time
import traceback

import numpy as np
import objc
from AppKit import (NSEvent, NSEventMaskKeyDown, NSApplication, NSWindow, NSPanel, NSView, NSColor, NSBezierPath, NSFont,
                    NSScreen, NSImage, NSGraphicsContext, NSAffineTransform,
                    NSStatusBar, NSMenu, NSMenuItem, NSAttributedString, NSFontAttributeName,
                    NSForegroundColorAttributeName, NSBackingStoreBuffered, NSWindowStyleMaskBorderless,
                    NSFloatingWindowLevel, NSApplicationActivationPolicyAccessory, NSVariableStatusItemLength,
                    NSWindowCollectionBehaviorCanJoinAllSpaces, NSWindowCollectionBehaviorFullScreenAuxiliary,
                    NSWindowCollectionBehaviorStationary, NSCompositingOperationSourceOver)
from Foundation import NSObject, NSTimer, NSMakeRect, NSMakePoint, NSData

from .backends import mac as backend
from .hud import CORNERS, OPACITIES, Hud
from .paths import LOGS
from .settings import Settings
from .worker import Worker, shutdown_and_exit
from .world import DESTINATIONS, PLACE_CATS, WAYPOINT

NSWindowStyleMaskNonactivatingPanel = 1 << 7
NSImageInterpolationHigh = 3


# --------------------------------------------------------------------------------------------- drawing
def ns_color(rgba):
    r, g, b, a = rgba
    return NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, a)


def draw_text(s, x, y, size=13, color=(1, 1, 1, 1), bold=False):
    font = NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size)
    a = NSAttributedString.alloc().initWithString_attributes_(s, {NSFontAttributeName: font, NSForegroundColorAttributeName: ns_color(color)})
    a.drawAtPoint_(NSMakePoint(x, y))
    return a.size()


def text_size(s, size=13, bold=False):
    font = NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size)
    return NSAttributedString.alloc().initWithString_attributes_(s, {NSFontAttributeName: font}).size()


_text_cache = {}


def _attr_string(s, size, bold, color):
    key = (s, round(size * 2), bold, color)
    a = _text_cache.get(key)
    if a is None:
        font = NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size)
        a = NSAttributedString.alloc().initWithString_attributes_(
            s, {NSFontAttributeName: font, NSForegroundColorAttributeName: ns_color(color)})
        if len(_text_cache) > 400:
            _text_cache.clear()
        _text_cache[key] = a
    return a


def _path_from(pts, close):
    path = NSBezierPath.bezierPath()
    path.moveToPoint_(NSMakePoint(float(pts[0][0]), float(pts[0][1])))
    for q in pts[1:]:
        path.lineToPoint_(NSMakePoint(float(q[0]), float(q[1])))
    if close:
        path.closePath()
    return path


def _fill_stroke(path, fill, stroke, sw):
    if fill:
        ns_color(fill).set()
        path.fill()
    if stroke:
        ns_color(stroke).set()
        path.setLineWidth_(sw)
        path.stroke()


def paint_cmds(cmds, images):
    """Paint lt2nav.hud drawing commands in the current (flipped) view, already offset to overlay coordinates."""
    ctx = NSGraphicsContext.currentContext()
    clips = 0
    for c in cmds:
        op = c[0]
        if op == "rect":
            _, x, y, w, h, r, fill, stroke, sw = c
            _fill_stroke(NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x, y, w, h), r, r), fill, stroke, sw)
        elif op == "clip":
            _, x, y, w, h, r = c
            NSGraphicsContext.saveGraphicsState(); clips += 1
            NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x, y, w, h), r, r).addClip()
        elif op == "unclip":
            if clips:
                NSGraphicsContext.restoreGraphicsState(); clips -= 1
        elif op == "image":
            _, key, (u0, v0, u1, v1), m, alpha = c
            img = images.get(key)
            if img is None or u1 <= u0 or v1 <= v0:
                continue
            NSGraphicsContext.saveGraphicsState()
            ctx.setImageInterpolation_(NSImageInterpolationHigh)
            t = NSAffineTransform.transform()
            t.setTransformStruct_(tuple(float(v) for v in m))
            t.concat()
            ih = img.size().height                     # NSImage source rects count from the bottom
            img.drawInRect_fromRect_operation_fraction_respectFlipped_hints_(
                NSMakeRect(u0, v0, u1 - u0, v1 - v0), NSMakeRect(u0, ih - v1, u1 - u0, v1 - v0),
                NSCompositingOperationSourceOver, alpha, True, None)
            NSGraphicsContext.restoreGraphicsState()
        elif op == "line":
            _, pts, col, w = c
            if len(pts) < 2:
                continue
            path = _path_from(pts, False)
            path.setLineCapStyle_(1); path.setLineJoinStyle_(1)          # round
            ns_color(col).set(); path.setLineWidth_(w); path.stroke()
        elif op == "poly":
            _, pts, fill, stroke, sw = c
            _fill_stroke(_path_from(pts, True), fill, stroke, sw)
        elif op == "circle":
            _, cx, cy, r, fill, stroke, sw = c
            _fill_stroke(NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(cx - r, cy - r, 2 * r, 2 * r)), fill, stroke, sw)
        elif op == "text":
            _, t, x, y, size, bold, col, align = c
            a = _attr_string(t, size, bold, tuple(col))
            w = a.size().width
            x0 = x if align == "l" else x - w / 2 if align == "c" else x - w
            a.drawAtPoint_(NSMakePoint(x0, y))
    while clips:
        NSGraphicsContext.restoreGraphicsState(); clips -= 1


class HudPanel(NSPanel):
    """Never becomes key or main: clicking it leaves Roblox focused."""

    def canBecomeKeyWindow(self):
        return False

    def canBecomeMainWindow(self):
        return False


class HudView(NSView):
    def initWithFrame_(self, frame):
        self = objc.super(HudView, self).initWithFrame_(frame)
        if self is None:
            return None
        self.hud = None
        self.cmds = []
        self.origin = (0.0, 0.0)
        self.images = {}
        self._img_src = {}
        return self

    def isFlipped(self):
        return True

    def acceptsFirstMouse_(self, ev):
        return True

    def update_images(self, worker):
        for k, png in worker.images.items():
            if self._img_src.get(k) is not png:
                self._img_src[k] = png
                self.images[k] = NSImage.alloc().initWithData_(NSData.dataWithBytes_length_(png, len(png)))

    @objc.python_method
    def _hud_point(self, ev):
        p = self.convertPoint_fromView_(ev.locationInWindow(), None)
        return self.origin[0] + p.x, self.origin[1] + p.y

    @objc.python_method
    def _send(self, fn, ev, *args):
        try:
            if self.hud is not None:
                x, y = self._hud_point(ev)
                getattr(self.hud, fn)(x, y, *args)
                self.setNeedsDisplay_(True)
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    def mouseDown_(self, ev):
        self._send("press", ev)

    def mouseDragged_(self, ev):
        self._send("drag", ev)

    def mouseUp_(self, ev):
        self._send("release", ev)

    def scrollWheel_(self, ev):
        # a wheel notch is ~1 line; a trackpad gives precise pixel deltas (scale them down to notches)
        dy = ev.scrollingDeltaY() / 30.0 if ev.hasPreciseScrollingDeltas() else ev.deltaY()
        if dy:
            self._send("scroll", ev, float(dy))

    def magnifyWithEvent_(self, ev):                    # trackpad pinch
        self._send("zoom_big", ev, 1.0 + float(ev.magnification()))

    def drawRect_(self, rect):
        NSColor.clearColor().set()
        NSBezierPath.fillRect_(rect)
        t = NSAffineTransform.transform()
        t.translateXBy_yBy_(-self.origin[0], -self.origin[1])
        NSGraphicsContext.saveGraphicsState()
        t.concat()
        try:
            paint_cmds(self.cmds, self.images)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        NSGraphicsContext.restoreGraphicsState()


class OverlayView(NSView):
    def initWithFrame_(self, frame):
        self = objc.super(OverlayView, self).initWithFrame_(frame)
        if self is None:
            return None
        self.state = None
        self.message = ""
        self.show_arrows = True
        self.fade = 0.0
        self.autopilot_status = ""
        self.debug_text = ""
        self.worker = None
        return self

    def isFlipped(self):
        return True

    def drawRect_(self, rect):
        NSColor.clearColor().set()
        NSBezierPath.fillRect_(rect)
        W = self.frame().size.width
        H = self.frame().size.height
        st = self.state
        self.fade = min(1.0, self.fade + 0.12) if st is not None and st.get("shapes") else 0.0
        if st is not None and self.show_arrows:
            for sh in st["shapes"]:
                p = sh["poly"]
                if not np.all(np.isfinite(p)):
                    continue
                path = NSBezierPath.bezierPath()
                path.moveToPoint_(NSMakePoint(*p[0]))
                for q in p[1:]:
                    path.lineToPoint_(NSMakePoint(*q))
                path.closePath()
                r_, g_, b_, a_ = sh["fill"]
                ns_color((r_, g_, b_, a_ * self.fade)).set()
                path.fill()
                if "stroke" in sh:
                    ns_color(sh["stroke"]).set()
                    path.setLineWidth_(1.5)
                    path.stroke()
            pin = st.get("pin")
            if pin is not None:
                (tx, ty), (bx, by) = pin["top"], pin["base"]
                ln = NSBezierPath.bezierPath(); ln.moveToPoint_(NSMakePoint(bx, by)); ln.lineToPoint_(NSMakePoint(tx, ty))
                ns_color((1.0, 0.78, 0.15, 0.9)).set(); ln.setLineWidth_(3); ln.stroke()
                NSBezierPath.bezierPathWithOvalInRect_(NSMakeRect(tx - 11, ty - 11, 22, 22)).fill()
        self.draw_hud(W, H, st)

    def draw_hud(self, W, H, st):
        lines = self.worker.hud_lines(st, self.autopilot_status, self.debug_text)
        if not lines:
            return
        sizes = [text_size(t, s, b) for t, s, b, _ in lines]
        w = max(s.width for s in sizes) + 34
        h = sum(s.height for s in sizes) + 20
        x0, y0 = (W - w) / 2, 70  # under Roblox's top bar
        ns_color((0.04, 0.06, 0.08, 0.86)).set()
        NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x0, y0, w, h), 10, 10).fill()
        ns_color((1, 1, 1, 0.18)).set()
        border = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x0, y0, w, h), 10, 10)
        border.setLineWidth_(1.0)
        border.stroke()
        y = y0 + 10
        for (t, s, b, c), sz in zip(lines, sizes):
            draw_text(t, (W - sz.width) / 2, y, s, c, b)
            y += sz.height


# --------------------------------------------------------------------------------------------- app
class AppDelegate(NSObject):
    def initWithArgs_(self, args):
        self = objc.super(AppDelegate, self).init()
        self.args = args
        return self

    def applicationShouldTerminate_(self, _):
        """Every quit path (menu, Cmd-Q, logout) ends here: exit at once, without a slow teardown."""
        shutdown_and_exit(getattr(self, "worker", None))
        return 1   # NSTerminateNow (not reached)

    def applicationDidFinishLaunching_(self, _):
        a = self.args
        self.settings = Settings()
        self.worker = Worker(backend, a.dest, a.door, a.fps, debug=a.debug, stream_visible=self.settings["stream_visible"])
        self.worker.auto_panel = self.settings["auto_stats_panel"]
        self.worker.zoom = self.settings["camera_zoom"]
        self.worker.start()
        behaviour = (NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary
                     | NSWindowCollectionBehaviorStationary)
        self.win = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 400, 300), NSWindowStyleMaskBorderless, NSBackingStoreBuffered, False)
        self.win.setOpaque_(False)
        self.win.setBackgroundColor_(NSColor.clearColor())
        self.win.setHasShadow_(False)
        self.win.setIgnoresMouseEvents_(True)
        self.win.setLevel_(NSFloatingWindowLevel)
        self.win.setCollectionBehavior_(behaviour)
        self.view = OverlayView.alloc().initWithFrame_(NSMakeRect(0, 0, 400, 300))
        self.view.worker = self.worker
        self.view.show_arrows = self.settings["show_arrows"]
        self.win.setContentView_(self.view)
        # the HUD: a non-activating panel, so clicking the minimap / map never takes focus from Roblox
        self.hud = Hud(self.worker, self.settings)
        self.panel = HudPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 300, 200), NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered, False)
        self.panel.setOpaque_(False)
        self.panel.setBackgroundColor_(NSColor.clearColor())
        self.panel.setHasShadow_(False)
        self.panel.setIgnoresMouseEvents_(False)
        self.panel.setHidesOnDeactivate_(False)          # this app is never the active one
        self.panel.setBecomesKeyOnlyIfNeeded_(True)
        self.panel.setFloatingPanel_(True)
        self.panel.setLevel_(NSFloatingWindowLevel + 1)
        self.panel.setCollectionBehavior_(behaviour)
        self.hudview = HudView.alloc().initWithFrame_(NSMakeRect(0, 0, 300, 200))
        self.hudview.hud = self.hud
        self.panel.setContentView_(self.hudview)
        self.apply_sharing()
        self.build_menu()
        self.monitor = NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(NSEventMaskKeyDown, self.keyDown_)
        self.timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(1 / 30, self, "tick:", None, True)

    @objc.python_method
    def apply_sharing(self):
        """Screen sharing / streams see our windows only if the user wants that. (Our own capture reads the Roblox
        window's picture alone, so it never contains them either way.)"""
        t = 1 if self.settings["stream_visible"] else 0          # NSWindowSharingReadOnly / NSWindowSharingNone
        self.win.setSharingType_(t)
        self.panel.setSharingType_(t)

    @objc.python_method
    def _item(self, menu, title, action, key=""):
        it = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, key)
        it.setTarget_(self)
        menu.addItem_(it)
        return it

    def build_menu(self):
        self.item = NSStatusBar.systemStatusBar().statusItemWithLength_(NSVariableStatusItemLength)
        self.item.button().setTitle_("LT2 Nav")
        m = NSMenu.alloc().init()
        m.setDelegate_(self)
        self.dest_items = {}
        subs = {}
        for c in PLACE_CATS:
            sm = NSMenu.alloc().init()
            sm.setAutoenablesItems_(False)
            top = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(c, None, "")
            top.setSubmenu_(sm)
            subs[c] = (top, sm)
        for k, d in list(DESTINATIONS.items()) + [(WAYPOINT, {"label": "Waypoint (set on the map)"})]:
            c = d.get("cat")
            it = self._item(subs[c][1] if c in subs else m, d["label"], "pickDest:")
            it.setRepresentedObject_(k)
            self.dest_items[k] = it
            if k == "entrance":
                m.addItem_(NSMenuItem.separatorItem())
                for top, sm in subs.values():
                    if sm.numberOfItems():
                        m.addItem_(top)
                m.addItem_(NSMenuItem.separatorItem())
        self._item(m, "Open map…", "openMap:")
        self.clear_wp_item = self._item(m, "Clear waypoint", "clearWaypoint:")
        m.addItem_(NSMenuItem.separatorItem())
        self.ap_item = self._item(m, "Autopilot (F8)", "toggleAutopilot:")
        m.addItem_(NSMenuItem.separatorItem())
        dm = NSMenu.alloc().init()
        dm.setAutoenablesItems_(False)
        self.display_items = {}
        for key, label in (("show_arrows", "Navigation arrows"), ("show_minimap", "Minimap"),
                           ("show_directions", "Turn-by-turn directions"), (None, None),
                           ("stream_visible", "Visible in screen sharing / streams"), (None, None),
                           ("auto_stats_panel", "Open Roblox debug stats for exact position (Shift+F3)")):
            if key is None:
                dm.addItem_(NSMenuItem.separatorItem())
                continue
            it = self._item(dm, label, "toggleSetting:")
            it.setRepresentedObject_(key)
            self.display_items[key] = it
        dm.addItem_(NSMenuItem.separatorItem())
        self.corner_items, self.opacity_items, self.zoom_items = {}, {}, {}
        for title, choices, action, store in (
                ("Map position", [(c, n) for c, n in zip(CORNERS, ("Bottom right", "Bottom left", "Top right", "Top left"))],
                 "pickCorner:", self.corner_items),
                ("Map opacity", list(OPACITIES), "pickOpacity:", self.opacity_items),
                ("Camera distance (scroll zoom)", [("close", "Close"), ("normal", "Normal"), ("far", "Far (Roblox's default)")], "pickZoom:", self.zoom_items)):
            sm = NSMenu.alloc().init()
            for val, name in choices:
                it = self._item(sm, name, action)
                it.setRepresentedObject_(val)
                store[val] = it
            sub = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, None, "")
            sub.setSubmenu_(sm); dm.addItem_(sub)
        top = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Display", None, "")
        top.setSubmenu_(dm); m.addItem_(top)
        m.addItem_(NSMenuItem.separatorItem())
        self.pause_item = self._item(m, "Pause", "togglePause:")
        m.addItem_(NSMenuItem.separatorItem())
        q = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Quit LT2 Nav", "terminate:", "q")
        m.addItem_(q)
        m.setAutoenablesItems_(False)
        self.item.setMenu_(m)
        self.refresh_menu()

    def menuWillOpen_(self, _):
        self.refresh_menu()

    def refresh_menu(self):
        has_wp = WAYPOINT in DESTINATIONS
        for k, it in self.dest_items.items():
            it.setState_(1 if k == self.worker.dest else 0)
        self.dest_items[WAYPOINT].setEnabled_(has_wp)
        self.clear_wp_item.setEnabled_(has_wp)
        for key, it in self.display_items.items():
            it.setState_(1 if self.settings[key] else 0)
        for c, it in self.corner_items.items():
            it.setState_(1 if self.settings["hud_corner"] == c else 0)
        for o, it in self.opacity_items.items():
            it.setState_(1 if abs(self.settings["hud_opacity"] - o) < 0.01 else 0)
        for z, it in self.zoom_items.items():
            it.setState_(1 if self.settings["camera_zoom"] == z else 0)
        self.pause_item.setState_(1 if self.worker.paused else 0)
        self.ap_item.setState_(1 if self.worker.autopilot.enabled else 0)

    def toggleSetting_(self, sender):
        key = sender.representedObject()
        on = self.settings.toggle(key)
        if key == "show_arrows":
            self.view.show_arrows = on
        elif key == "stream_visible":
            self.apply_sharing()
        elif key == "auto_stats_panel":
            self.worker.auto_panel = on
        self.refresh_menu()

    def pickCorner_(self, sender):
        self.settings["hud_corner"] = str(sender.representedObject())
        self.refresh_menu()

    def pickOpacity_(self, sender):
        self.settings["hud_opacity"] = float(sender.representedObject())
        self.refresh_menu()

    def pickZoom_(self, sender):
        self.settings["camera_zoom"] = str(sender.representedObject())
        self.worker.set_zoom(self.settings["camera_zoom"])
        self.refresh_menu()

    def openMap_(self, _):
        self.hud.big_open = True

    def clearWaypoint_(self, _):
        self.worker.clear_waypoint()
        self.refresh_menu()

    def toggleAutopilot_(self, _):
        ap = self.worker.autopilot
        if not ap.enabled and not backend.post_access_ok(prompt=True):
            ap.status = "Autopilot needs Accessibility permission (System Settings > Privacy & Security)"
            ap.t_status = time.time()
        else:
            ap.toggle()
        self.refresh_menu()

    def keyDown_(self, ev):
        """Global key monitor: F8 toggles the autopilot; the player's own driving keys take over."""
        try:
            if backend.is_own_event(ev.CGEvent()):
                return
            code = ev.keyCode()
            ap = self.worker.autopilot
            if code == 100:                                   # F8
                self.toggleAutopilot_(None)
            elif ap.enabled and code in (13, 0, 1, 2, 49, 123, 124, 125, 126):
                ap.disengage("Autopilot off (you took over)")
                self.refresh_menu()
            elif code == 53 and self.hud.big_open:            # Esc closes the big map
                self.hud.big_open = False
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    def pickDest_(self, sender):
        self.worker.set_dest(sender.representedObject())
        self.refresh_menu()

    def togglePause_(self, _):
        self.worker.paused = not self.worker.paused
        self.refresh_menu()

    @objc.python_method
    def hide_all(self):
        self.win.orderOut_(None)
        self.panel.orderOut_(None)

    def tick_(self, _):
        w = self.worker
        with w.lock:
            latest = w.latest
        if self.worker.paused or not backend.frontmost():
            self.hide_all()
            return
        if latest is None:
            b = w.win or backend.find_roblox()
            if b is None:
                self.hide_all()
                return
            x, y, cw, ch = b["content"]
            st = None
        else:
            try:
                if self.args.debug and not hasattr(self, "_rlog"):
                    LOGS.mkdir(parents=True, exist_ok=True)
                    self._rlog = open(LOGS / "render_debug.jsonl", "a")
                (x, y, cw, ch), st = w.frame_shapes(latest, getattr(self, "_rlog", None))
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                (x, y, cw, ch), st = latest
                st = dict(st, shapes=[], pin=None)
        ap = w.autopilot
        if ap.enabled != bool(self.ap_item.state()):
            self.refresh_menu()
        if self.args.debug and st is not None:
            self.view.debug_text = w.debug_text(st)
        self.view.autopilot_status = ap.status if (ap.enabled or time.time() - ap.t_status < 4.0) else ""
        primary_h = NSScreen.screens()[0].frame().size.height
        frame = NSMakeRect(x, primary_h - (y + ch), cw, ch)
        if self.win.frame() != frame:
            self.win.setFrame_display_(frame, False)
            self.view.setFrame_(NSMakeRect(0, 0, cw, ch))
        self.view.state = st
        self.view.message = w.message
        self.view.setNeedsDisplay_(True)
        if not self.win.isVisible():
            self.win.orderFrontRegardless()
        # HUD panel over the HUD's own rect only: the rest of the game keeps getting its clicks
        try:
            region = self.hud.region(cw, ch, st)
            if region is None:
                self.panel.orderOut_(None)
            else:
                rx, ry, rw, rh = region
                self.hudview.update_images(w)
                self.hudview.cmds = self.hud.build(cw, ch, st)
                self.hudview.origin = (rx, ry)
                pf = NSMakeRect(x + rx, primary_h - (y + ry + rh), rw, rh)
                if self.panel.frame() != pf:
                    self.panel.setFrame_display_(pf, False)
                    self.hudview.setFrame_(NSMakeRect(0, 0, rw, rh))
                self.hudview.setNeedsDisplay_(True)
                if not self.panel.isVisible():
                    self.panel.orderFrontRegardless()
        except Exception:  # noqa: BLE001
            traceback.print_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="fineart", choices=list(DESTINATIONS))
    ap.add_argument("--door", type=int, default=None, help="override today's maze door slot (0-7)")
    ap.add_argument("--fps", type=float, default=15.0, help="max capture rate")
    ap.add_argument("--debug", action="store_true", help="show update rate / tracker info in the HUD")
    args = ap.parse_args()
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    delegate = AppDelegate.alloc().initWithArgs_(args)
    app.setDelegate_(delegate)
    app.run()


if __name__ == "__main__":
    main()
