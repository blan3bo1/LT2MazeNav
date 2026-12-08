"""Per-frame navigation pipeline (UI-agnostic): exact position -> route -> HUD info, plus the camera pose for the AR
arrows.

Position: Roblox's own debug stats panel (lt2nav/statspanel.py) gives the character's world position, exactly. The
route (maze graph inside the cave, the road graph and the ferry outside: lt2nav/worldroute.py), the minimap and the
turn-by-turn directions need nothing else, so they never go wrong while the panel is up.

Camera: the AR arrows also need where the camera looks. Lumber Tycoon 2 uses Roblox's standard vehicle camera, which
sits behind the car at a fixed pitch and follows its heading, so lt2nav/vehcam.py works it out from the car's motion
(plus a zoom setting); walls pull it in like Roblox's does. No image analysis.
"""
import datetime
import math
import time

import numpy as np

from .imgops import pad_lr, resize_area
from .camera import CANON_W, CANON_H, CANON_VFOV, R_from_yaw_pitch
from .stabilize import OneEuro, PoseSmoother, RouteAnchor, ShowHysteresis
from .ar import build_shapes, destination_pin, LineOfSight
from .world import DESTINATIONS, ENTRANCE, door_state, door_schedule, occupancy, ROOT

ARRIVE_STUDS = 25.0     # route length left (from the car) that counts as arrived


def to_canonical(frame):
    """Game content frame (any aspect, vertical FOV 70) -> canonical 16:9 image at the same vertical FOV."""
    h, w = frame.shape[:2]
    cw = int(round(h * 16 / 9))
    if w >= cw:
        x0 = (w - cw) // 2
        out = frame[:, x0:x0 + cw]
    else:
        pad = (cw - w) // 2
        out = pad_lr(frame, pad, cw - w - pad)
    return resize_area(out, CANON_W, CANON_H)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class NavEngine:
    def __init__(self, dest="fineart", door_override=None, camera=True, zoom="normal"):
        from .router import Router
        from .worldroute import RoadGraph, Planner
        self.router = Router()
        self.roads = RoadGraph()
        self.planner = Planner(self.router, self.roads, DESTINATIONS, ENTRANCE)
        self.dest = dest
        self.door_override = door_override
        self.anchor = RouteAnchor(self.planner, off_route=14.0)
        self.show = ShowHysteresis(on=1, off=3)
        self.heading = OneEuro(min_cutoff=2.0, beta=0.3, angle=True)     # the car's travel heading
        self.pose_smoother = PoseSmoother()
        self._los = {}
        from .vehcam import VehicleCam, ZOOMS
        self.model = self._make_model() if camera else None      # 3D map: walls pull the camera in
        self.vcam = VehicleCam(ZOOMS.get(zoom, ZOOMS["normal"]), cast=self.model.cast if self.model else None)
        self._hist = []              # recent (t, fix)
        self.fix = None              # last position
        self.vel = np.zeros(3)       # studs/s, from the last positions
        self.still = False
        self.arrived = False
        self.draw = None             # camera pose snapshot the arrows are drawn with
        self._replans = 0

    @staticmethod
    def _make_model():
        import json
        from .render3d import MazeModel
        parts = json.loads((ROOT / "data" / "world_parts.json").read_text())
        return MazeModel(parts=parts, include_blockades=True, open_door=door_state(), skip_tops={"Ferry"},
                         min_size=1.0)

    def set_zoom(self, zoom):
        from .vehcam import ZOOMS
        self.vcam.zoom = ZOOMS.get(zoom, ZOOMS["normal"])

    # ------------------------------------------------------------------ helpers
    @property
    def door(self):
        return door_state() if self.door_override is None else self.door_override

    def los(self):
        d = self.door
        if d not in self._los:
            # Prefer the 3D ray-cast model (no voxel occupancy in RAM).
            if self.model is not None:
                self._los[d] = LineOfSight(model=self.model)
            else:
                self._los[d] = LineOfSight(occ=occupancy(d))
        return self._los[d]

    def set_destination(self, dest):
        self.dest = dest
        self.arrived = False
        self.anchor.reset()

    def reset_tracking(self):
        self.anchor.reset()
        self.show.reset()
        self.heading.reset()
        self.pose_smoother.reset()
        self._hist.clear()
        self.fix = None
        self.draw = None
        self.arrived = False
        self.vcam.reset()

    def in_cave(self):
        from .worldroute import in_cave
        return self.fix is not None and in_cave(self.fix)

    def remaining_on_route(self):
        a = self.anchor
        if a.full is None:
            return None
        seg = np.linalg.norm(np.diff(a.full, axis=0), axis=1)
        return float(seg[a.idx:].sum())

    def ferry_ahead(self):
        """(i0, i1) indices of the ferry crossing in the route ahead (anchor.full[anchor.idx:]), if any."""
        fa = getattr(self.anchor, "ferry_at", None)
        if fa is None:
            return None
        i0, i1 = fa[0] - self.anchor.idx, fa[1] - self.anchor.idx
        return None if i1 <= 0 else (max(i0, 0), i1)

    # ------------------------------------------------------------------ motion from the positions
    def _raycast_ground_y(self, fix):
        """Raycast down from player coords using the 3D world model to confirm ground contact."""
        if self.model is None:
            return None
        o = np.array([fix[0], fix[1] + 60.0, fix[2]], dtype=np.float32)
        d = np.array([[0.0, -1.0, 0.0]], dtype=np.float32)
        hit = self.model.cast(o, d, max_d=200.0)
        if np.isfinite(hit[0]):
            return float(o[1] - hit[0])
        return None

    def _stabilize_fix(self, fix, t):
        """Keep position on-track: reject tiny read noise, snap to raycast ground when plausible."""
        fix = np.asarray(fix, float).copy()
        gy = self._raycast_ground_y(fix)
        if gy is not None and abs((fix[1] - 3.0) - gy) < 20.0:
            # keep player-height relation stable (character root is ~3 studs above ground)
            fix[1] = 0.7 * fix[1] + 0.3 * (gy + 3.0)
        # If we have a previous fix, reject impossible lateral jumps and damp micro-jitter.
        # (PanelFeed already filters, but keep engine-side guard too.)
        if self.fix is not None:
            dt = max(t - getattr(self, "_last_fix_t", t), 0.03)
            max_d = 140.0 * dt + 8.0
            d = float(np.linalg.norm(fix - self.fix))
            if d > max_d:
                # pull toward new reading but clamp to plausible movement
                fix = self.fix + (fix - self.fix) * (max_d / d)
            elif d < 0.35:
                # sub-stud jitter from panel read / character idle bob: hold steady
                fix = 0.85 * self.fix + 0.15 * fix
        return fix

    def _motion(self, fix, t):
        self._hist.append((t, fix))
        self._hist = [(tt, p) for tt, p in self._hist if t - tt <= 1.0]
        old = [(tt, p) for tt, p in self._hist if t - tt >= 0.25]
        if old:
            t0, p0 = old[-1]
            self.vel = (fix - p0) / max(t - t0, 1e-3)
        else:
            self.vel = np.zeros(3)
        sp = float(np.hypot(self.vel[0], self.vel[2]))
        self.still = sp < 1.0
        if sp > 4.0:
            self.heading(math.atan2(-self.vel[0], -self.vel[2]), t)      # yaw convention: forward = (-sin, -cos)

    # ------------------------------------------------------------------ per frame
    def step(self, frame, t=None, keys=None, fix=None):
        """frame: BGR game-content image. fix: exact character position (x, y, z) from Roblox's debug stats, or None.
        Returns a state dict for drawing; st["render"] (when the arrows are on) holds the world-space route and the
        camera pose: render_shapes(st["render"], now, W, H) draws it at any time, extrapolating the pose."""
        H, W = frame.shape[:2]
        t = time.time() if t is None else t
        self.last_keys = keys
        st = {"W": W, "H": H, "dest": self.dest, "dest_label": DESTINATIONS[self.dest]["label"], "door": self.door,
              "shapes": [], "route": None, "pin": None, "remaining": None, "status": "", "render": None,
              "showing": False, "fix": fix is not None, "confidence": 0.0, "inside": 0.0, "pose": None}
        st["door_until"] = datetime.datetime.fromtimestamp(door_schedule()[0][1])
        if fix is None:
            # Keep last known position alive briefly so a momentary read miss (camera move/blur)
            # doesn't drop the whole overlay.
            last_t = getattr(self, "_last_read_t", None)          # last real reading (not a held one)
            if self.fix is not None and last_t is not None and (t - last_t) < 2.5:
                fix = self.fix
                st["fix"] = True
                st["status"] = "Position lost for a moment… (keep debug stats visible)"
            else:
                self.show(False, force_off=True)
                st["status"] = "Open Roblox's debug stats (Shift+F3) so the app can see where you are"
                return st
        else:
            fix = np.asarray(fix[:3], float)
            self._last_read_t = t
        if self.fix is not None and np.linalg.norm(fix - self.fix) > 300:
            self.reset_tracking()                 # respawned / teleported
        fix = self._stabilize_fix(fix, t)
        self._motion(fix, t)
        self.fix = fix
        self._last_fix_t = t
        st["inside"] = 1.0 if self.in_cave() else 0.0

        # camera: Roblox's vehicle camera, from the car's motion
        self.vcam.update(fix, t, thr=None if not keys else keys.get("thr"))
        ok = self.vcam.ready
        st["confidence"] = 1.0 if ok else 0.0
        showing = self.show(ok)
        st["showing"] = showing

        # route from the exact position
        route = self.anchor.update(fix, self.door, self.dest)
        if self.anchor.replans != self._replans:              # a new route: where its ferry crossing is
            self._replans = self.anchor.replans
            self.anchor.ferry_at = self.planner.ferry_at
        if route is None:
            st["status"] = self._no_route_status(st["dest_label"])
            return st
        st["route"] = route
        st["start"] = fix
        st["remaining"] = self.remaining_on_route()
        if st["remaining"] is not None:
            if st["remaining"] < ARRIVE_STUDS:
                self.arrived = True
            elif st["remaining"] > 3 * ARRIVE_STUDS:
                self.arrived = False
        if self.arrived:
            st["status"], st["arrived"] = f"Arrived: {st['dest_label']}", True
        if showing:
            self.draw = self._snapshot(fix, t)
            st["render"] = {"route": route, "snap": self.draw, "t": t}
            st["shapes"], st["pin"] = self.render_shapes(st["render"], t, W, H)
        else:
            self.draw = None
        return st

    def _no_route_status(self, label):
        d = DESTINATIONS.get(self.dest)
        from .worldroute import in_cave
        if d is not None and (in_cave(d["pos"]) or self.in_cave()):
            ok_today = self.router.route(np.array(ENTRANCE, float), self.door,
                                         self.dest if in_cave(d["pos"]) else "entrance", max_len=50) is not None
            if not ok_today:
                nxt = next(((a, b, dd) for a, b, dd in door_schedule(n=9)
                            if self.router.route(np.array(ENTRANCE, float), dd, self.dest, max_len=50) is not None),
                           None)
                when = datetime.datetime.fromtimestamp(nxt[0]).strftime("%a %b %d %I:%M %p") if nxt else "?"
                return f"No open route to {label} today (door slot {self.door}). Next opening: {when}"
        return f"No route to {label} from here"

    def _snapshot(self, fix_now, t):
        """Camera pose (smoothed) for drawing, with rates to carry it on between positions."""
        yaw, pitch, c = self.vcam.pose(fix_now)
        v = np.array(self.vel, float)
        sp = float(np.hypot(v[0], v[2]))
        # Kill bob: when nearly still or moving slowly, don't predict/extrapolate camera motion.
        if sp < 4.0:
            vx = vz = vy = 0.0
            yr = 0.0
        else:
            vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
            yr = float(self.vcam.yaw_rate)
        # Smooth camera pose in world space to kill bob/jitter (player/camera micro motion, read noise).
        sm = self.pose_smoother.update(yaw, pitch, 0.0, float(c[0]), float(c[2]), float(c[1]), t)
        # Use smoothed position; only predict when actually moving.
        return {"yaw": (sm["yaw"], yr, t), "pitch": (sm["pitch"], 0.0, t), "height": (0.0, 0.0, t),
                "x": (sm["x"], vx, t), "z": (sm["z"], vz, t), "floor": (sm["floor"], vy, t)}

    # ------------------------------------------------------------------ drawing pose
    BLEND = 0.25     # s: fade each new pose correction in instead of snapping (a jump of a few px looks like stutter)

    def display_pose(self, snap, now, max_ahead=0.25):
        """Pose to draw at `now`: the latest snapshot extrapolated, with the step between the previously drawn
        pose and the new estimate faded out over BLEND seconds."""
        # Don't run prediction far ahead when stationary/low-speed; that causes visible bob.
        v = np.array(getattr(self, "vel", [0, 0, 0]), float)
        if float(np.hypot(v[0], v[2])) < 4.0:
            max_ahead = 0.0
        p = PoseSmoother.predict_snapshot(snap, now, max_ahead)
        if p is None:
            self._disp = None
            return None
        d = getattr(self, "_disp", None)
        if d is None or d["snap"] is not snap:
            off = None
            if d is not None and d["last"] is not None and now - d["t_last"] < 0.5:
                last = d["last"]
                off = {k: last[k] - p[k] for k in ("x", "z", "pitch", "height", "floor")}
                off["yaw"] = (last["yaw"] - p["yaw"] + math.pi) % (2 * math.pi) - math.pi
                if abs(off["yaw"]) > 0.35 or math.hypot(off["x"], off["z"]) > 15:
                    off = None                       # a real jump: show it at once
            d = self._disp = {"snap": snap, "off": off, "t0": now, "last": None, "t_last": now}
        if d["off"] is not None:
            w = math.exp(-(now - d["t0"]) / self.BLEND)
            p = dict(p)
            for k, v in d["off"].items():
                p[k] = p[k] + v * w
        d["last"], d["t_last"] = p, now
        return p

    def render_shapes(self, render, now, W, H, max_ahead=0.25):
        """AR shapes for the anchored route, with the camera pose extrapolated to `now`."""
        p = self.display_pose(render["snap"], now, max_ahead)
        if p is None:
            return [], None
        R = R_from_yaw_pitch(p["yaw"], p["pitch"])
        tcam = np.array([p["x"], p["floor"] + p["height"], p["z"]])
        los = self.los() if self.in_cave() else None
        shapes = build_shapes(render["route"], R, tcam, W, H, los=los, vfov=CANON_VFOV)
        pin = None
        pos = np.array(DESTINATIONS[self.dest]["pos"])
        if np.linalg.norm(pos - tcam) < 250 and (los is None or los.visible(tcam, (pos + [0, 3, 0])[None])[0]):
            pin = destination_pin(pos, R, tcam, W, H)
        return shapes, pin

    def car_heading(self):
        """(yaw, yaw rate) the car faces (from its motion; held while it stands still), or None."""
        vc = self.vcam
        return None if vc.yaw is None else (float(vc.yaw), float(vc.yaw_rate))

    def car_pose(self, now=None):
        """(x, z, yaw) of the car for the maps: the newest position carried on by its velocity, and the way it faces."""
        if self.fix is None:
            return None
        now = time.time() if now is None else now
        t_last = self._hist[-1][0] if self._hist else now
        dt = float(np.clip(now - t_last, 0.0, 0.3))
        p = self.fix + self.vel * dt
        yaw = self.vcam.yaw if self.vcam.yaw is not None else 0.0
        return float(p[0]), float(p[2]), float(yaw)


# ---------------------------------------------------------------------- OpenCV rendering (offline demo / debugging)
def draw_cv(img, st):
    import cv2   # debug drawing for the tools (OpenCV isn't in the packaged apps)
    out = img.copy()
    for sh in st["shapes"]:
        poly = np.round(sh["poly"]).astype(np.int32)
        r, g, b, a = sh["fill"]
        ov = out.copy()
        cv2.fillPoly(ov, [poly], (int(b * 255), int(g * 255), int(r * 255)), lineType=cv2.LINE_AA)
        if "stroke" in sh:
            cv2.polylines(ov, [poly], True, (0, 0, 0), 2, cv2.LINE_AA)
        out = cv2.addWeighted(ov, a, out, 1 - a, 0)
    if st.get("pin"):
        p = st["pin"]; x, y = map(int, p["top"]); bx, by = map(int, p["base"])
        cv2.line(out, (x, y), (bx, by), (40, 200, 255), 2, cv2.LINE_AA)
        cv2.circle(out, (x, y), 12, (40, 200, 255), -1, cv2.LINE_AA)
    txt = st["status"] or f"{st['dest_label']}  {st['remaining'] or 0:.0f} studs  | door {st['door']} open"
    cv2.rectangle(out, (8, 8), (16 + 9 * len(txt), 36), (0, 0, 0), -1)
    cv2.putText(out, txt, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out
