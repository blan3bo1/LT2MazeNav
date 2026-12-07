"""macOS overlay: draws AR navigation arrows over the Roblox (Lumber Tycoon 2) window.

  .venv/bin/python -m lt2nav.overlay_app [--dest fineart|cavern] [--door N] [--fps 8]

A transparent, click-through window follows the Roblox game window. A worker thread grabs the game frame,
runs the pose model + tracker + router (NavEngine) and hands the resulting shapes to the view.
Menu-bar item "LT2 Nav": choose destination, autopilot, toggle minimap, pause, quit.
The route is drawn at display rate (30 Hz) from the smoothed pose, extrapolated between tracker updates.
Autopilot: F8 or the menu toggles it; pressing W/A/S/D/arrows/space yourself takes over (turns it off).
"""
import argparse
import time
import traceback

import numpy as np
import objc
from AppKit import (NSEvent, NSEventMaskKeyDown, NSApplication, NSWindow, NSView, NSColor, NSBezierPath, NSFont, NSScreen, NSImage,
                    NSStatusBar, NSMenu, NSMenuItem, NSAttributedString, NSFontAttributeName,
                    NSForegroundColorAttributeName, NSBackingStoreBuffered, NSWindowStyleMaskBorderless,
                    NSFloatingWindowLevel, NSApplicationActivationPolicyAccessory, NSVariableStatusItemLength,
                    NSWindowCollectionBehaviorCanJoinAllSpaces, NSWindowCollectionBehaviorFullScreenAuxiliary,
                    NSWindowCollectionBehaviorStationary, NSCompositingOperationSourceOver)
from Foundation import NSObject, NSTimer, NSMakeRect, NSMakePoint, NSData

from .backends import mac as backend
from .paths import LOGS
from .worker import Worker, shutdown_and_exit
from .world import DESTINATIONS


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


class OverlayView(NSView):
    def initWithFrame_(self, frame):
        self = objc.super(OverlayView, self).initWithFrame_(frame)
        if self is None:
            return None
        self.state = None
        self.message = ""
        self.mini_png = None
        self.mini_img = None
        self.show_minimap = True
        self.fade = 0.0
        self.autopilot_status = ""
        self.debug_text = ""
        self.worker = None
        return self

    def isFlipped(self):
        return True

    def setMini_(self, png):
        if png is not None and png is not self.mini_png:
            self.mini_png = png
            self.mini_img = NSImage.alloc().initWithData_(NSData.dataWithBytes_length_(png, len(png)))

    def drawRect_(self, rect):
        NSColor.clearColor().set()
        NSBezierPath.fillRect_(rect)
        W = self.frame().size.width
        H = self.frame().size.height
        st = self.state
        self.fade = min(1.0, self.fade + 0.12) if st is not None and st.get("shapes") else 0.0
        if st is not None:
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
        if self.show_minimap and self.mini_img is not None and st is not None and st.get("inside", 0) >= 0.5:
            sz = self.mini_img.size()
            k = min(1.0, (W * 0.28) / sz.width)
            r = NSMakeRect(W - sz.width * k - 12, H - sz.height * k - 12, sz.width * k, sz.height * k)
            self.mini_img.drawInRect_fromRect_operation_fraction_respectFlipped_hints_(
                r, NSMakeRect(0, 0, 0, 0), NSCompositingOperationSourceOver, 0.92, True, None)

    def draw_hud(self, W, H, st):
        lines = self.worker.hud_lines(st, self.autopilot_status, self.debug_text)
        if not lines:
            return
        sizes = [text_size(t, s, b) for t, s, b, _ in lines]
        w = max(s.width for s in sizes) + 28
        h = sum(s.height for s in sizes) + 16
        x0, y0 = (W - w) / 2, 70  # under Roblox's top bar
        ns_color((0.05, 0.07, 0.1, 0.72)).set()
        NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x0, y0, w, h), 10, 10).fill()
        y = y0 + 8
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
        """Every quit path (menu, Cmd-Q, logout) ends here: exit without the teardown that crashes torch."""
        shutdown_and_exit(getattr(self, "worker", None))
        return 1   # NSTerminateNow (not reached)

    def applicationDidFinishLaunching_(self, _):
        a = self.args
        self.worker = Worker(backend, a.dest, a.door, a.fps, debug=a.debug)
        self.worker.start()
        self.win = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 400, 300), NSWindowStyleMaskBorderless, NSBackingStoreBuffered, False)
        self.win.setOpaque_(False)
        self.win.setBackgroundColor_(NSColor.clearColor())
        self.win.setHasShadow_(False)
        self.win.setIgnoresMouseEvents_(True)
        self.win.setLevel_(NSFloatingWindowLevel)
        self.win.setCollectionBehavior_(NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary
                                        | NSWindowCollectionBehaviorStationary)
        self.view = OverlayView.alloc().initWithFrame_(NSMakeRect(0, 0, 400, 300))
        self.view.worker = self.worker
        self.win.setContentView_(self.view)
        self.build_menu()
        self.monitor = NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(NSEventMaskKeyDown, self.keyDown_)
        self.timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(1 / 30, self, "tick:", None, True)

    def build_menu(self):
        self.item = NSStatusBar.systemStatusBar().statusItemWithLength_(NSVariableStatusItemLength)
        self.item.button().setTitle_("LT2 Nav")
        m = NSMenu.alloc().init()
        self.dest_items = {}
        for k, d in DESTINATIONS.items():
            it = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(d["label"], "pickDest:", "")
            it.setTarget_(self); it.setRepresentedObject_(k)
            m.addItem_(it); self.dest_items[k] = it
        m.addItem_(NSMenuItem.separatorItem())
        it = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("I'm at the maze entrance (reset position)", "resetEntrance:", "")
        it.setTarget_(self); m.addItem_(it)
        self.ap_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Autopilot (F8)", "toggleAutopilot:", "")
        self.ap_item.setTarget_(self); m.addItem_(self.ap_item)
        m.addItem_(NSMenuItem.separatorItem())
        from .modelstore import MODELS
        mm = NSMenu.alloc().init()
        self.model_items = {}
        for k, (label, *_r) in MODELS.items():
            it = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(label, "pickModel:", "")
            it.setTarget_(self); it.setRepresentedObject_(k)
            mm.addItem_(it); self.model_items[k] = it
        top = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Model", None, "")
        top.setSubmenu_(mm); m.addItem_(top)
        m.addItem_(NSMenuItem.separatorItem())
        self.mini_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Show minimap", "toggleMini:", "")
        self.mini_item.setTarget_(self); m.addItem_(self.mini_item)
        self.pause_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Pause", "togglePause:", "")
        self.pause_item.setTarget_(self); m.addItem_(self.pause_item)
        m.addItem_(NSMenuItem.separatorItem())
        q = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Quit LT2 Nav", "terminate:", "q")
        m.addItem_(q)
        self.item.setMenu_(m)
        self.refresh_menu()

    def refresh_menu(self):
        for k, it in self.dest_items.items():
            it.setState_(1 if k == self.worker.dest else 0)
        self.mini_item.setState_(1 if self.view.show_minimap else 0)
        self.pause_item.setState_(1 if self.worker.paused else 0)
        self.ap_item.setState_(1 if self.worker.autopilot.enabled else 0)
        from .modelstore import active_model
        cur = self.worker.model_request or active_model()
        for k, it in self.model_items.items():
            it.setState_(1 if k == cur else 0)

    def resetEntrance_(self, _):
        if self.worker.engine is not None:
            self.worker.reset_request = True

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
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    def pickModel_(self, sender):
        self.worker.set_model(sender.representedObject())
        self.refresh_menu()

    def pickDest_(self, sender):
        self.worker.set_dest(sender.representedObject())
        self.refresh_menu()

    def toggleMini_(self, _):
        self.view.show_minimap = not self.view.show_minimap
        self.refresh_menu()

    def togglePause_(self, _):
        self.worker.paused = not self.worker.paused
        self.refresh_menu()

    def tick_(self, _):
        w = self.worker
        with w.lock:
            latest, mini = w.latest, w.minimap
        if self.worker.paused or not backend.frontmost():
            self.win.orderOut_(None)
            return
        if latest is None:
            b = w.win or backend.find_roblox()
            if b is None:
                self.win.orderOut_(None)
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
        self.view.setMini_(mini)
        self.view.setNeedsDisplay_(True)
        if not self.win.isVisible():
            self.win.orderFrontRegardless()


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
