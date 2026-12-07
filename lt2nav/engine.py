"""Per-frame navigation pipeline (UI-agnostic): frame -> pose -> route -> AR shapes + HUD info."""
import datetime
import math
import os
import time
from pathlib import Path

import numpy as np

from .imgops import bgr2gray, pad_lr, resize_area
from .camera import CANON_W, CANON_H, CANON_VFOV, R_from_yaw_pitch, project
from .cells import load_cells
from .netio import load_net, preprocess, softmax, sigmoid, yaw_from_bins
from .router import Router
from .tracker import PoseTracker
from .bevmatch import GridTracker
from .gate import GuidanceGate
from .graphtrack import GraphTracker
from .stabilize import PoseSmoother, MotionFilter, RouteAnchor, ShowHysteresis
from .ar import build_shapes, destination_pin, LineOfSight
from .world import DESTINATIONS, ENTRANCE, door_state, door_schedule, occupancy, ROOT


STILL_CHANGE = 0.1      # mean abs change of a 64x36 grey thumbnail below which the camera hasn't moved
EVIDENCE_STILL = 2.0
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


# Trained networks the overlay can switch between (menu bar > Model): see modelstore.py.
from .modelstore import MODELS, DEFAULT_MODEL, active_model, set_active_model  # noqa: E402,F401


def model_path(k):
    from .modelstore import find
    return find(k)


class NavEngine:
    def __init__(self, model_path, dest="fineart", door_override=None, device=None,
                 tracker_beta=0.035, min_confidence=0.5, use_vo=False, use_align=False, use_bevref=True,
                 use_motion=True):
        self.net = load_net(model_path, device)
        self.model_path = Path(model_path)
        self.router = Router()
        self.has_bev = self.net.has_bev
        # layout-matching tracker when the model predicts the top-down layout; appearance-only tracker otherwise
        if self.has_bev and os.environ.get("LT2_TRACKER", "graph") == "hybrid":
            from .pftrack import HybridTracker
            self.tracker = HybridTracker(beta=0.012, cell_alpha=0.3)
        else:
            self.tracker = GraphTracker(beta=tracker_beta, cell_alpha=0.3) if self.has_bev else PoseTracker(self.router)
        self._thumb = None          # last frame that was used as evidence (tiny grey), to spot unchanged frames
        self._t_ev = None
        self.gate = GuidanceGate(self.router) if self.has_bev else None
        self.key, self.centers = load_cells()
        self.dest = dest
        self.door_override = door_override
        self.min_confidence = min_confidence
        self._los = {}
        self.last = {}
        self.smoother = MotionFilter() if use_motion else PoseSmoother()
        self.vo = None
        if use_vo:
            try:
                from .vo import VisualOdometry
                self.vo = VisualOdometry()
            except Exception:  # noqa: BLE001  (no model geometry: draw with the smoothed tracker pose)
                self.vo = None
        self.refiner = None
        if use_bevref and self.has_bev and os.environ.get("LT2_BEVREF", "1") == "1":
            from .bevrefine import BevRefiner, FastBevRefiner
            self.refiner = BevRefiner() if os.environ.get("LT2_REFINER") == "old" else FastBevRefiner()
        self.ref_info = None
        self.aligner = None
        if use_align:
            from .align import Aligner
            self.aligner = Aligner(model=self.vo.m if self.vo is not None else None)
            self.align_free = (True, True, True, True, True)
        self.draw = None              # pose the arrows are drawn with: VO-fused when available
        self.anchor = RouteAnchor(self.router)
        self.show = ShowHysteresis(on=2, off=4)
        self._blocked_door = None
        self.was_outside = False      # unknown at start-up (the app may start mid-maze): uniform belief
        self.robust_yaw = None
        # heading gate: with the driving keys known, the motion model predicts turns and the key-aware gate is best;
        # without them (offline, or no key capture) the network's own heading history is the better reference
        self.yaw_mode = os.environ.get("LT2_YAW", "auto")
        if self.yaw_mode in ("auto", "robust"):
            from .yawfilter import RobustYaw
            self.robust_yaw = RobustYaw()

    # ------------------------------------------------------------------ helpers
    @property
    def door(self):
        return door_state() if self.door_override is None else self.door_override

    def los(self):
        d = self.door
        if d not in self._los:
            self._los[d] = LineOfSight(occupancy(d))
        return self._los[d]

    def set_destination(self, dest):
        self.dest = dest
        self.arrived = False
        if getattr(self, "gate", None) is not None:
            self.gate.reset()
        self.anchor.reset()
        self.show.reset()

    def reset_tracking(self):
        self.tracker.reset()
        self.arrived = False
        if self.gate is not None:
            self.gate.reset()
        self.smoother.reset()
        self.anchor.reset()
        self.show.reset()
        self.draw = None
        if self.vo is not None:
            self.vo.reset()
        if self.robust_yaw is not None:
            self.robust_yaw.reset()
        self.was_outside = False

    def _sync_doors(self):
        """Closed maze doors block the tracker's surface graph too."""
        d = self.door
        if d != self._blocked_door and hasattr(self.tracker, "set_blocked"):
            bn = self.router.block_nodes
            closed = [v for k, v in bn.items() if k != d]
            self.tracker.set_blocked(np.concatenate(closed) if closed else None)
            self._blocked_door = d

    def load_weights(self, path):
        """Swap the network for another checkpoint of the same architecture and restart localization."""
        self.net = load_net(path, getattr(self.net, "dev", None))
        self.model_path = Path(path)
        self.reset_tracking()

    def infer(self, canon_bgr):
        o = self.net(preprocess(canon_bgr))
        cell = softmax(o["cell"][0]).astype(np.float32)
        yaw = yaw_from_bins(softmax(o["yaw"][0]))
        bev = o["bev"][0].astype(np.float32) if "bev" in o else None
        return cell, yaw, float(o["pitch"][0]), float(o["height"][0]) * 10.0, sigmoid(o["inside"][0]), bev

    # ------------------------------------------------------------------ main step
    def step(self, frame, t=None, keys=None):
        """frame: BGR game-content image (window minus title bar). Returns a state dict for drawing.
        st["render"] (when guidance is on) holds the world-space route and the smoothed pose; call
        render_shapes(st["render"], now, W, H) to draw it at any time, extrapolating the pose."""
        H, W = frame.shape[:2]
        canon = to_canonical(frame)
        cell, yaw, pitch, height, inside, bev = self.infer(canon)
        self.last_keys = keys               # driving-key duty since the previous frame (None offline / unknown)
        self.last_bev = bev                 # local floor map (camera frame): the autopilot explores with it when lost
        t = time.time() if t is None else t
        if hasattr(self.tracker, "yr"):          # the hybrid tracker filters the heading itself
            pass
        elif self.robust_yaw is not None and not (self.yaw_mode == "auto" and keys is not None):
            tr = self.tracker
            fix = None
            if bev is not None and tr.pos is not None and tr.confidence >= 0.7 and tr.n >= 4 and tr.floor is not None:
                fix = (float(tr.pos[0]), float(tr.pos[2]), float(tr.floor))
            yaw = self.robust_yaw(yaw, t, bev=bev, fix=fix)
            self.yaw_held = self.robust_yaw.held
        else:
            yaw = self._gate_yaw(yaw, t)
        self._zoom_check(canon, t)
        informative = self.frame_informative(canon)
        weight = self.evidence_weight(canon, t) if informative else 0.0
        if self.has_bev:
            self._sync_doors()
            tr = self.tracker
            if self.was_outside and inside > 0.5 and hasattr(tr, "entrance_prior"):
                # just drove in from outside: the car can only have come through the entrance
                tr.reset(prior=tr.entrance_prior(share=0.7))
                self.smoother.reset(); self.anchor.reset(); self.show.reset()
                self.draw = None
                if self.vo is not None:
                    self.vo.reset()
                self.was_outside = False
            tr.parked = self._parked(keys, t) and bool(getattr(tr, "still", False))
            pose = tr.update(cell, yaw, pitch, height, inside, bev, t, informative=informative, weight=weight)
        else:
            pose = self.tracker.update(cell, yaw, pitch, height, inside, t)
        tr = self.tracker
        st = {"W": W, "H": H, "inside": tr.inside, "confidence": tr.confidence,
              "dest": self.dest, "dest_label": DESTINATIONS[self.dest]["label"], "door": self.door, "shapes": [], "route": None,
              "pose": pose, "pin": None, "remaining": None, "status": "", "render": None, "showing": False}
        sched = door_schedule()
        st["door_until"] = datetime.datetime.fromtimestamp(sched[0][1])
        if pose is None:
            st["status"] = "Localizing…"
            return st
        if tr.inside < 0.5:
            self.show(False, force_off=True)
            self.anchor.reset()
            if tr.inside < 0.2:
                self.was_outside = True     # seen outside: the next way in is through the entrance
            st["status"] = ("You're outside the maze" if self.dest == "entrance"
                            else "Not in the maze area – drive to the cave entrance on the Tropics island")
            return st
        relocalized = getattr(tr, "relocalized", False)
        if relocalized:
            self.relocks = getattr(self, "relocks", 0) + 1
            self.smoother.reset()
            self.anchor.reset()
        ok = tr.confidence >= self.min_confidence and tr.n >= 4
        st["why"] = "" if ok else ("low confidence" if tr.n >= 4 else "starting")
        if ok and self.gate is not None:
            ok, why, st["consensus"] = self.gate.check(tr, self.door, self.dest)
            st["why"] = why
            if why == "no route":
                ok = True       # handled below with a proper message
        keys = getattr(self, "last_keys", None)
        # Dead reckoning: tracking dropped (open slopes and halls show no walls to match) shortly after a confident
        # fix, and the driving keys are known: carry the pose with the motion model for a few seconds so guidance
        # and the autopilot keep going until the walls are back in view. The tracker's unsure guesses stay out.
        coasting = (not ok and not relocalized and keys is not None and isinstance(self.smoother, MotionFilter)
                    and self.show.showing and t - getattr(self, "t_good", -1e9) < self.COAST_TIME
                    and getattr(self, "coast_dist", 0.0) < self.COAST_DIST)
        if coasting and self.COAST_VETO > 0:
            # the tracker is not just unsure but sure of somewhere else: carrying on would be guidance it disowns
            snap = self.smoother.snapshot()
            md = tr.modes(k=1) if hasattr(tr, "modes") else []
            if snap is not None and md and md[0][3] >= self.COAST_VETO and math.hypot(
                    md[0][0] - snap["x"][0], md[0][1] - snap["z"][0]) > self.COAST_VETO_DIST:
                coasting = False
        if coasting:
            sm, d = self.smoother.coast(t, keys)
            coasting = sm is not None
            self.coast_dist = getattr(self, "coast_dist", 0.0) + d
        if not coasting:
            px, pz, pyaw = tr.pos[0], tr.pos[2], tr.yaw
            if self.refiner is not None and informative and bev is not None and not getattr(tr, "fine", False):
                # line the network's local floor layout up with the map: a pose consistent with the walls it sees
                px, pz, pyaw, self.ref_info = self.refiner.refine(bev, px, pz, pyaw, tr.floor)
            if isinstance(self.smoother, MotionFilter):
                sm = self.smoother.update(pyaw, tr.pitch, tr.height, px, pz, tr.floor, t, keys=keys,
                                          still=bool(getattr(tr, "still", False)))
            else:
                sm = self.smoother.update(pyaw, tr.pitch, tr.height, px, pz, tr.floor, t)
        if ok:
            self.t_good, self.coast_dist = t, 0.0
        self._fuse(canon, sm, t, reset=relocalized)
        showing = self.show(ok or coasting, force_off=relocalized or (getattr(tr, "lost", False) and not coasting))
        st["showing"] = showing
        st["coasting"] = coasting
        st["yaw_held"] = self.yaw_held
        if not showing:
            if getattr(self, "arrived", False):
                # the destination's lit interior looks nothing like the maze, so tracking there is weak: keep the result
                st["status"], st["arrived"] = f"Arrived: {st['dest_label']}", True
                return st
            st["status"] = "Localizing… (keep driving)" if tr.n >= 4 else "Localizing… (look around / keep driving)"
            if self.zoomed_out:
                st["status"] = "Camera too far out to see the corridor – zoom in (I key / scroll)"
            return st
        fwd = np.array([-math.sin(sm["yaw"]), 0.0, -math.cos(sm["yaw"])])
        car = np.array([sm["x"], sm["floor"], sm["z"]]) + fwd * 12.0   # the car is ahead of a third-person camera
        car[1] = sm["floor"]
        route = self.anchor.update(car, self.door, self.dest)
        if coasting and route is not None:
            # no floor height from tracking: take it from the route under the car (ramps keep climbing)
            self.smoother.floor.x = float(route[0][1])
        if route is None and self.router.route(np.array(ENTRANCE, float), self.door, self.dest, max_len=50) is not None:
            st["status"] = "Localizing… (keep driving)"     # the estimate sits somewhere cut off; the day is fine
            st["why"] = "no route from estimate"
            return st
        if route is None:
            nxt = next(((a, b, d) for a, b, d in door_schedule(n=9) if self.router.route(np.array(ENTRANCE, float), d, self.dest, max_len=50) is not None), None)
            when = datetime.datetime.fromtimestamp(nxt[0]).strftime("%a %b %d %I:%M %p") if nxt else "?"
            st["status"] = f"No open route to {st['dest_label']} today (door slot {self.door}). Next opening: {when}"
            return st
        st["route"] = route
        st["start"] = car
        st["remaining"] = self.remaining_on_route()
        if st["remaining"] is not None:
            if st["remaining"] < ARRIVE_STUDS:
                self.arrived = True
            elif st["remaining"] > 3 * ARRIVE_STUDS:
                self.arrived = False
        if getattr(self, "arrived", False):
            st["status"], st["arrived"] = f"Arrived: {st['dest_label']}", True
        st["render"] = {"route": route, "snap": self.draw_snapshot(), "t": t}
        st["shapes"], st["pin"] = self.render_shapes(st["render"], t, W, H)
        return st

    def evidence_weight(self, canon_bgr, t, ref_dt=0.15, still=EVIDENCE_STILL):
        """How much new information this frame carries, relative to one frame of the 7/s test drives."""
        th = resize_area(bgr2gray(canon_bgr), 64, 36).astype(np.float32)
        if self._thumb is None or self._t_ev is None:
            self._thumb, self._t_ev = th, t
            return 1.0
        dt = t - self._t_ev
        change = float(np.abs(th - self._thumb).mean())
        self.tracker.still = change < STILL_CHANGE      # the picture isn't changing: the car is standing still
        w = float(np.clip(dt / ref_dt, 0.1, 1.0))
        if change < still:          # same picture as last time (parked, or the game froze): hardly any new evidence
            w *= 0.1
        self._thumb, self._t_ev = th, t
        return w

    def reset_at_entrance(self):
        """The player says they're at the maze entrance."""
        self.arrived = False
        tr = self.tracker
        if hasattr(tr, "entrance_prior"):
            tr.reset(prior=tr.entrance_prior(share=0.95))
        self.smoother.reset(); self.anchor.reset(); self.show.reset()
        self.draw = None
        if self.vo is not None:
            self.vo.reset()
        if self.gate is not None:
            self.gate.reset()

    zoomed_out = False
    YAW_GATE = math.radians(40)   # a heading reading this far from the motion model's is physically implausible...
    YAW_TRUST = float(os.environ.get("LT2_YAW_TRUST", 2.5))   # ...unless the network keeps insisting this long (s)
    yaw_held = False

    def _gate_yaw(self, yaw, t):
        """The network sometimes flips its heading reading by ~100 degrees for a second or two in places it saw
        little of in training (e.g. the corridor up to the entrance ramp) while the picture hardly changes. The camera
        can't swing like that between frames, and a wrong heading makes the tracker match walls the wrong way round
        and the autopilot reverse. Shortly after a confident fix, hold the motion model's heading instead."""
        sm = self.smoother
        Y = getattr(sm, "Y", None)
        self.yaw_held = False
        if self.YAW_TRUST <= 0:
            return yaw
        if (Y is None or not isinstance(sm, MotionFilter) or t - getattr(self, "t_good", -1e9) > 2.0):
            self._yaw_bad_since = None
            return yaw
        ref = float(Y[0] + Y[1] * np.clip(t - sm.t, 0.0, 0.5))
        if abs((yaw - ref + math.pi) % (2 * math.pi) - math.pi) <= self.YAW_GATE:
            self._yaw_bad_since = None
            return yaw
        if getattr(self, "_yaw_bad_since", None) is None:
            self._yaw_bad_since = t
        if t - self._yaw_bad_since >= self.YAW_TRUST:
            self._yaw_bad_since = None          # it has persisted: believe the network (the filter re-converges)
            return yaw
        self.yaw_held = True
        return (ref + math.pi) % (2 * math.pi) - math.pi

    COAST_TIME = 6.0    # s of dead reckoning after the last confident fix
    COAST_DIST = 60.0   # studs
    COAST_VETO = 0.4    # stop coasting once the tracker puts this much weight on one place ...
    COAST_VETO_DIST = 30.0  # ... this far (studs) from the coasted pose
    PARK_AFTER = 0.5    # s without any driving key (and, at the call site, an unchanging picture): stopped

    def _parked(self, keys, t):
        """True once no driving key has been held for PARK_AFTER s (needs live key input; False offline)."""
        if keys is None:
            self._keys_idle_since = None
            return False
        if abs(keys["thr"]) > 0.02 or abs(keys["steer"]) > 0.02:
            self._keys_idle_since = None
            return False
        if getattr(self, "_keys_idle_since", None) is None:
            self._keys_idle_since = t
        return t - self._keys_idle_since >= self.PARK_AFTER

    def _zoom_check(self, canon_bgr, t, level=17.0, hold=2.0):
        """Zoomed far out behind the car, the headlit patch shrinks to a dot and the lower middle of the picture is
        black; the network was trained close behind the car (car fills the lower middle) and sees nothing useful."""
        H, W = canon_bgr.shape[:2]
        v = float(canon_bgr[int(0.72 * H):, int(0.35 * W):int(0.65 * W)].mean())
        ema = getattr(self, "_zoom_ema", v)
        self._zoom_ema = ema = 0.85 * ema + 0.15 * v
        if ema >= level:
            self._dark_since = None
        elif getattr(self, "_dark_since", None) is None:
            self._dark_since = t
        self.zoomed_out = self._dark_since is not None and t - self._dark_since > hold

    @staticmethod
    def frame_informative(canon_bgr):
        """False for flat frames (loading/fade screens, camera clipped into a wall): nothing to localise from."""
        return float(bgr2gray(canon_bgr).std()) >= 2.0

    def remaining_on_route(self):
        a = self.anchor
        if a.full is None:
            return None
        seg = np.linalg.norm(np.diff(a.full, axis=0), axis=1)
        return float(seg[a.idx:].sum())

    # ------------------------------------------------------------------ drawing pose
    def _fuse(self, canon, sm, t, reset=False):
        """Drawing pose: the smoothed tracker pose, carried frame to frame by visual odometry when available."""
        if self.vo is None and self.aligner is None:
            self.draw = None
            return
        cam = np.array([sm["x"], sm["floor"] + sm["height"], sm["z"]])
        if self.aligner is not None:
            fy, fp, fc, self.align_info = self.aligner.align(canon, sm["yaw"], sm["pitch"], cam, free=self.align_free)
        else:
            fy, fp, fc = self.vo.update(canon, sm["yaw"], sm["pitch"], cam, t, reset=reset)
        prev = self.draw
        d = {"yaw": fy, "pitch": fp, "x": fc[0], "z": fc[2], "floor": sm["floor"], "height": fc[1] - sm["floor"]}
        vel = {k: 0.0 for k in d}
        if prev is not None and not reset and t > prev["t"]:
            dt = t - prev["t"]
            for k in ("yaw", "pitch", "x", "z"):
                dv = d[k] - prev[k]
                if k == "yaw":
                    dv = (dv + math.pi) % (2 * math.pi) - math.pi
                vel[k] = 0.6 * prev["vel"][k] + 0.4 * dv / dt
        d["vel"], d["t"] = vel, t
        self.draw = d

    def draw_snapshot(self):
        if self.draw is None:
            return self.smoother.snapshot()
        d = self.draw
        return {k: (d[k], d["vel"].get(k, 0.0), d["t"]) for k in PoseSmoother.NAMES}

    def draw_predict(self, t, max_ahead=0.25):
        return PoseSmoother.predict_snapshot(self.draw_snapshot(), t, max_ahead)

    BLEND = 0.25     # s: fade each new pose correction in instead of snapping (a jump of a few px looks like stutter)

    def display_pose(self, snap, now, max_ahead=0.25):
        """Pose to draw at `now`: the latest filter state extrapolated, with the step between the previously drawn
        pose and the new estimate faded out over BLEND seconds."""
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
                    off = None                       # a real re-localisation: show it at once
            d = self._disp = {"snap": snap, "off": off, "t0": now, "last": None, "t_last": now}
        if d["off"] is not None:
            w = math.exp(-(now - d["t0"]) / self.BLEND)
            p = dict(p)
            for k, v in d["off"].items():
                p[k] = p[k] + v * w
        d["last"], d["t_last"] = p, now
        return p

    def render_shapes(self, render, now, W, H, max_ahead=0.25):
        """AR shapes for the anchored route, with the smoothed pose extrapolated to `now`."""
        p = self.display_pose(render["snap"], now, max_ahead)
        if p is None:
            return [], None
        R = R_from_yaw_pitch(p["yaw"], p["pitch"])
        tcam = np.array([p["x"], p["floor"] + p["height"], p["z"]])
        shapes = build_shapes(render["route"], R, tcam, W, H, los=self.los(), vfov=CANON_VFOV)
        pin = None
        pos = np.array(DESTINATIONS[self.dest]["pos"])
        if np.linalg.norm(pos - tcam) < 250 and self.los().visible(tcam, (pos + [0, 3, 0])[None])[0]:
            pin = destination_pin(pos, R, tcam, W, H)
        return shapes, pin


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
