"""Autopilot: drive the car along the anchored route by pressing W/A/S/D in the Roblox window.

Controller (called once per position update, ~10-15 Hz)
  - pure pursuit: aim at the route point `lookahead` studs ahead of the car; the heading error sets the steering.
    The car's heading comes from its exact positions (Roblox's debug stats) over the last ~0.25 s, so it trails
    the car a little: it is led by (lag x turn rate).
  - speed: slow target speed, lower when the error is large or a sharp bend is coming. The car's response to W
    differs a lot between machines (LT2 car acceleration depends on the game's framerate), so the controller
    LEARNS it while driving: acceleration per unit of throttle duty is measured from the tracked speed and the
    throttle is sized from that (+ an integral term that finds the duty that holds the cruise speed). Too fast
    -> release W (S is never used to brake: at low speed it means reverse).
  - speed is measured as progress along the anchored route over ~0.6 s (robust to sideways position noise)
  - recovery: route behind the car -> reverse with opposite lock; no progress while throttling -> back up
Keys (100 Hz thread)
  - steering/throttle amounts are turned into key-press duty cycles over a 0.15 s period
  - key events go through the OS backend (lt2nav/backends); the app tells them from the player's own presses
Safety
  - every key is released when Roblox isn't the front app, when there's no position (debug stats closed), when
    commands go stale (>0.6 s), on arrival, and when the player presses a driving key themselves (that also
    disengages).
"""
import collections
import math
import threading
import time

import numpy as np

KEYCODES = {"w": 13, "a": 0, "s": 1, "d": 2, "i": 34}   # macOS virtual key codes (tools/drive.py, keepalive.py)
TAG = 0x4C5432          # 'LT2' marks our own synthetic key events (macOS kCGEventSourceUserData)
PERIOD = 0.15


def _default_keys():
    from .backends import current
    return current().Keys()


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _point_at(route, dist):
    seg = np.linalg.norm(np.diff(route, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if dist >= s[-1]:
        return route[-1], s
    j = int(np.searchsorted(s, dist))
    f = (dist - s[j - 1]) / max(seg[j - 1], 1e-9)
    return route[j - 1] + f * (route[j] - route[j - 1]), s


def bend_ahead(route, within=25.0):
    """Largest heading change (rad) of the route within the next `within` studs."""
    seg = np.linalg.norm(np.diff(route[:, [0, 2]], axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = int(np.searchsorted(s, within)) + 1
    d = np.diff(route[: max(n, 3), [0, 2]], axis=0)
    if len(d) < 2:
        return 0.0
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return float(np.max(np.abs(h - h[0])))


class Autopilot:
    def __init__(self, frontmost=lambda: True, cruise=16.0, slow=9.0, max_steer_err=math.radians(30), keys=True,
                 heading_lag=0.12):
        """keys: True = this OS's synthetic keyboard (backends), False = none (simulation), or a Keys object."""
        self.frontmost = frontmost
        self.cruise, self.slow, self.max_steer_err, self.heading_lag = cruise, slow, max_steer_err, heading_lag
        self.keys = (_default_keys() if keys is True else keys) if keys else None
        self.lock = threading.Lock()
        self.enabled = False
        self.status = ""
        self.t_status = 0.0
        self.steer = 0.0
        self.throttle = 0.0
        self.t_cmd = 0.0
        self.mode = "drive"
        self.mode_until = 0.0
        self.stuck_since = None
        self.last_pos = None
        self.acc_gain = 14.0         # learned: studs/s^2 per unit throttle duty (framerate-dependent in LT2)
        self.gain_n = 0
        self.i_term = 0.25           # learned: duty that holds speed against drag
        self._prev = None            # (t, speed, throttle applied since then)
        self._prog = collections.deque()   # (t, arc length of the car along the anchored route)
        self._prog_key = None
        self._stop = False
        if keys:
            threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------------ engage / disengage
    def engage(self):
        with self.lock:
            self.enabled = True
            self.mode, self.stuck_since, self.last_pos = "drive", None, None
            self._prev = None
            self._prog.clear()
            self.t_seen = time.time()
            self.search_back_until, self.still_since = 0.0, None
            self.status = "Autopilot on"

    def disengage(self, why="Autopilot off"):
        with self.lock:
            self.enabled = False
            self.steer = self.throttle = 0.0
            self.status = why
            self.t_status = time.time()

    def toggle(self):
        (self.disengage if self.enabled else self.engage)()

    # ------------------------------------------------------------------ controller
    def control(self, st, engine, now):
        """Update steering/throttle from an engine state dict (call after every engine.step)."""
        if not self.enabled:
            return
        rem = st.get("remaining")
        if st.get("arrived") or (rem is not None and rem < 25):
            self.disengage("Autopilot: arrived")
            return
        hd = engine.car_heading() if st.get("route") is not None else None
        if hd is None:
            self._search(engine, now)
            return
        self.t_seen = now
        yaw, rate = hd
        # the heading comes from the last ~0.25 s of positions: lead it by what the car turned since
        yaw += float(np.clip(self.heading_lag * rate, -math.radians(45), math.radians(45)))
        fwd = np.array([-math.sin(yaw), -math.cos(yaw)])
        right = np.array([math.cos(yaw), -math.sin(yaw)])
        route = st["route"]
        speed = self.progress_speed(engine.anchor, route, now)
        car = route[0]
        look = float(np.clip(10.0 + 0.5 * speed, 12.0, 24.0))
        tgt, _ = _point_at(route, look)
        v = (tgt - car)[[0, 2]]
        err = math.atan2(float(v @ right), float(v @ fwd))     # + = target to the right
        bend = bend_ahead(route)

        # progress watchdog (pushing against a wall / stuck on a ledge): no route progress while throttling
        arc = self._prog[-1][1] if self._prog else 0.0
        if self.mode == "drive":
            if self.last_pos is None or abs(arc - self.last_pos) > 3.0 or self.throttle < 0.2:
                self.last_pos, self.stuck_since = arc, now
            elif now - self.stuck_since > 2.5:
                self.mode, self.mode_until = "unstick", now + 1.2
                self.unstick_steer = -1.0 if err > 0 else 1.0
                self.stuck_since, self.last_pos = now, None

        if self.mode == "drive" and abs(err) > math.radians(105):
            self.mode, self.mode_until = "reverse", now + 2.5
        if self.mode in ("reverse", "unstick") and (now > self.mode_until or (self.mode == "reverse" and abs(err) < math.radians(50))):
            self.mode = "drive"
            self.stuck_since, self.last_pos = now, None

        if self.mode == "reverse":
            steer = -math.copysign(1.0, err)          # reversing: opposite lock swings the nose toward the route
            thr = -0.7
        elif self.mode == "unstick":
            steer = self.unstick_steer
            thr = -0.8
        else:
            steer = 0.0 if abs(err) < math.radians(3) else float(np.clip(err / self.max_steer_err, -1, 1))
            target = self.cruise * float(np.clip(1 - abs(err) / math.radians(70), 0.35, 1.0))
            if bend > math.radians(45):
                target = min(target, self.slow)
            thr = self.speed_control(target, speed, now)
        with self.lock:
            self.steer, self.throttle, self.t_cmd = steer, thr, now
            self.status = {"drive": "Autopilot on", "reverse": "Autopilot: reversing to turn", "unstick": "Autopilot: backing up"}[self.mode]

    def _search(self, engine, now, coast=1.0):
        """No position (the debug stats closed or unreadable) or no route: keep the last steering for a moment (most
        drop-outs are a frame or two), then stop and wait."""
        lost = now - getattr(self, "t_seen", now)
        if lost < coast:
            steer, thr, status = 0.5 * self.steer, 0.3, "Autopilot: waiting for your position…"
        else:
            steer, thr, status = 0.0, 0.0, "Autopilot waiting (open Roblox's debug stats: Shift+F3)"
        with self.lock:
            self.steer, self.throttle, self.t_cmd = steer, thr, now
            self.status = status

    def progress_speed(self, anchor, route, now, window=0.6):
        """Speed (studs/s, signed) from the car's arc-length progress along the anchored route."""
        full = getattr(anchor, "full", None)
        if full is None:
            return 0.0
        key = (id(full), getattr(anchor, "replans", 0))
        if key != self._prog_key:
            self._prog_key = key
            self._prog.clear()
            self._cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))])
        i = anchor.idx
        arc = float(self._cum[i] + np.linalg.norm(route[0] - full[i]))
        self._prog.append((now, arc))
        while len(self._prog) > 2 and now - self._prog[0][0] > window:
            self._prog.popleft()
        t0, a0 = self._prog[0]
        return (arc - a0) / (now - t0) if now - t0 > 0.15 else 0.0

    def speed_control(self, target, speed, now):
        """Throttle duty in [-0.8, 1] for a target speed, adapting to how hard this car accelerates."""
        if self._prev is not None:
            t0, v0, th0 = self._prev
            dt = now - t0
            # learn acceleration per unit duty while clearly accelerating and far below the cruise speed
            if 0.05 < dt < 0.6 and th0 > 0.3 and speed < 0.7 * self.cruise and self.mode == "drive":
                g = (speed - v0) / dt / th0
                if 1.0 < g < 150.0:
                    k = 0.3 if self.gain_n < 5 else 0.1
                    self.acc_gain = (1 - k) * self.acc_gain + k * g
                    self.gain_n += 1
            if 0.0 < dt < 0.6:
                self.i_term = float(np.clip(self.i_term + 0.02 * (target - speed) * dt, 0.0, 0.8))
        a_des = float(np.clip(1.5 * (target - speed), -20.0, 10.0))
        thr = self.i_term + a_des / max(self.acc_gain, 1.0)
        if speed > target + 3:
            thr = 0.0
        thr = float(np.clip(thr, 0.0, 1.0))      # never brake with S (it reverses at low speed)
        self._prev = (now, speed, max(thr, 0.0))
        return thr

    # ------------------------------------------------------------------ key thread
    def _loop(self):
        while not self._stop:
            now = time.time()
            with self.lock:
                en, steer, thr, fresh = self.enabled, self.steer, self.throttle, now - self.t_cmd < 0.6
            if not en or not fresh or not self.frontmost():
                self.keys.release_all()
                time.sleep(0.02)
                continue
            ph = (now % PERIOD) / PERIOD
            self.keys.set("d", steer > 0 and ph < steer)
            self.keys.set("a", steer < 0 and ph < -steer)
            self.keys.set("w", thr > 0 and ph < thr)
            self.keys.set("s", thr < 0 and ph < -thr)
            time.sleep(0.01)

    def shutdown(self):
        self._stop = True
        self.disengage()
        time.sleep(0.05)
        if self.keys:
            self.keys.release_all()
