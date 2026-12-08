"""Where Roblox's camera is, from the car's motion alone: a copy of Roblox's own vehicle camera.

Lumber Tycoon 2 has no camera scripts of its own, and its cars are driven from a VehicleSeat, so the player sees
Roblox's standard VehicleCamera (PlayerModule/CameraModule/VehicleCamera, shipped with the Roblox app):

- heading: follows the car's own heading through a stiff spring (2.5 Hz). An angle the player drags in is pulled back
  behind the car within a couple of seconds once it drives faster than 16 studs/s;
- pitch: 18 degrees below the car's own pitch, which it follows through a slow spring (0.5 Hz);
- focus: the centre of the car's bounding sphere, raised by a third of its radius;
- distance: 3 x the car's radius when you get in, then the scroll-wheel zoom; anything between the focus and the camera
  pulls it in (Poppercam).

The car's heading comes from its positions (the debug stats): the direction it moves in, turned round while it
reverses. A car doesn't turn round on the spot, so when it pulls away (or its direction of travel flips) it is
going forward if that keeps it facing the way it last faced, else reversing; a brief jump in direction while it keeps
moving is a bad reading. The only thing the picture can't tell us
cheaply is the zoom, so it's a setting. No image analysis: nothing to mis-match.
"""
import math

import numpy as np

from .camera import R_from_yaw_pitch

PITCH_BASE = math.radians(18)        # VehicleCameraConfig.pitchBaseAngle
PITCH_HZ = 0.5                       # VehicleCameraConfig.pitchStiffness
# starter trucks (UtilityTruck / UtilityTruck2, radius 10.6-11.5 studs): bounding-sphere centre relative to the
# driver's seat (x right, y up, z back), measured in the place; the reported position is the character's root,
# about 2 studs above the seat.
CAR_RADIUS = 11.0
FOCUS_OFFSET = np.array([1.8, 0.3 + CAR_RADIUS * 0.33 - 2.0, 3.5])
ZOOMS = {"close": 14.0, "normal": 20.0, "far": 3 * CAR_RADIUS}
JUMP_ANGLE = math.radians(100)       # direction change between readings while moving that we don't believe...
JUMP_HOLD = 0.3                      # ...until it has lasted this long (s)
REVERSE_KEY_GRACE = 1.0              # s: "reversing" with no S / down key held for this long is wrong (on foot, a spin)
REVERSE_MAX = 4.0                    # s: without key info, the longest we believe a reverse
MIN_SPEED = 3.0                      # studs/s: slower than this, the heading is held
STOP_SPEED = 1.5                     # studs/s: slower than this counts as stopped (may change forward / reverse)
WINDOW = 0.25                        # s of positions the travel direction is measured over


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _spring(dt, f, g, p, v):
    """Roblox's critically damped angular spring step (VehicleCameraCore.stepSpringAxis), f in rad/s."""
    off = _wrap(p - g)
    decay = math.exp(-f * dt)
    return _wrap((off * (1 + f * dt) + v * dt) * decay + g), (v * (1 - f * dt) - off * (f * f * dt)) * decay


class VehicleCam:
    def __init__(self, zoom=ZOOMS["normal"], cast=None):
        self.zoom = zoom
        self.cast = cast                     # cast(origin, dirs (N,3), max_d) -> distances (inf = clear), or None
        self.reset()

    def reset(self):
        self.hist = []                       # (t, position)
        self.yaw = None                      # the car's heading (yaw convention: forward = (-sin, -cos))
        self.yaw_rate = 0.0
        self.car_pitch = 0.0
        self.pitch_p, self.pitch_v = 0.0, 0.0
        self.reversing = False
        self.stopped = True
        self.t_jump = None                   # since when the direction has disagreed with the heading by a jump
        self.t_brake = -1e9                  # last time S / down was held
        self.t_rev = None                    # since when reversing
        self.t = None
        self.speed = 0.0

    @property
    def ready(self):
        return self.yaw is not None

    def update(self, fix, t, thr=None):
        """thr: throttle key (-1 S/down .. 1 W/up) if known."""
        fix = np.asarray(fix, float)
        self.hist.append((t, fix))
        while len(self.hist) > 2 and t - self.hist[0][0] > 1.0:
            self.hist.pop(0)
        if thr is not None and thr < -0.1:
            self.t_brake = t
        old = [(tt, p) for tt, p in self.hist if t - tt >= WINDOW]
        dt = 0.0 if self.t is None else max(0.0, min(t - self.t, 0.5))
        self.t = t
        if not old:
            return
        t0, p0 = old[-1]
        v = (fix - p0) / max(t - t0, 1e-3)
        sp = float(math.hypot(v[0], v[2]))
        self.speed = sp
        if sp < STOP_SPEED:
            self.stopped = True
        if sp >= MIN_SPEED:
            move = math.atan2(-v[0], -v[2])
            if self.stopped:                                 # pulling away: forward or reverse?
                self.reversing = self._reverse_from(move, thr)
                self.stopped = False
            if self.reversing:
                if self.t_rev is None:
                    self.t_rev = t
                no_key = thr is not None and t - self.t_brake > REVERSE_KEY_GRACE
                if no_key or (thr is None and t - self.t_rev > REVERSE_MAX):
                    self.reversing = False                   # it was facing the way it moves after all
                    self.yaw = None
            if not self.reversing:
                self.t_rev = None
            new = _wrap(move + math.pi) if self.reversing else move
            if self.yaw is not None and abs(_wrap(new - self.yaw)) > JUMP_ANGLE:
                # a bad reading keeps the heading; a jump that lasts is real: a change between forward and reverse
                # too quick to see the car stop (or the car turned round while we weren't looking)
                if self.t_jump is None:
                    self.t_jump = t
                if t - self.t_jump < JUMP_HOLD:
                    return
                self.reversing = self._reverse_from(move, thr)
                new = _wrap(move + math.pi) if self.reversing else move
                self.yaw = None                              # no turn rate from the jump
            self.t_jump = None
            slope = math.atan2(v[1], sp) * (-1 if self.reversing else 1)
            if self.yaw is not None and dt > 0:
                rate = _wrap(new - self.yaw) / dt
                # Dampen yaw jitter at low speed (idle bob / small read noise).
                blend = 0.25 if sp < 8.0 else 0.45
                target = _wrap(self.yaw + _wrap(new - self.yaw) * blend)
                rate2 = _wrap(target - self.yaw) / dt
                self.yaw_rate = 0.7 * self.yaw_rate + 0.3 * rate2
                self.yaw = target
            else:
                self.yaw = new
            self.car_pitch = 0.8 * self.car_pitch + 0.2 * slope
        else:
            self.yaw_rate *= 0.35
            if abs(self.yaw_rate) < 0.01:
                self.yaw_rate = 0.0
            # settle pitch when stopped to avoid idle bob
            self.pitch_p = 0.92 * self.pitch_p + 0.08 * self.car_pitch
            self.pitch_v *= 0.4
        if dt > 0:
            self.pitch_p, self.pitch_v = _spring(dt, 2 * math.pi * PITCH_HZ, self.car_pitch, self.pitch_p, self.pitch_v)

    def _reverse_from(self, move, thr):
        """Moving along `move`: reversing? A car doesn't turn round on the spot, so whichever keeps it facing the way
        it last faced. The throttle key only decides when there's no heading yet."""
        if self.yaw is not None:
            return abs(_wrap(move - self.yaw)) > math.pi / 2
        return thr is not None and thr < -0.1

    def pose(self, fix):
        """(yaw, pitch, camera position) for the car at `fix` (the newest position)."""
        yaw = self.yaw
        pitch = self.pitch_p - PITCH_BASE
        focus = np.asarray(fix, float) + R_from_yaw_pitch(yaw, 0.0) @ FOCUS_OFFSET
        R = R_from_yaw_pitch(yaw, pitch)
        back = R[:, 2]
        d = self.zoom
        if self.cast is not None:
            hit = float(self.cast(focus, back[None], max_d=d + 2.0)[0])
            if math.isfinite(hit):
                d = max(1.0, min(d, hit - 0.8))
        return yaw, pitch, focus + back * d
