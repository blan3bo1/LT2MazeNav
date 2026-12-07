"""Decide when the overlay may draw guidance: only when the tracker is sure *which way to go*.

1. consensus - the route direction from the tracker's top candidate positions must agree (within 30 deg) for
   at least `min_consensus` of the belief mass; in an open hall the position can be vague but the direction
   still agrees, at a fork it doesn't.
2. jump hysteresis - if the estimate jumps far from where it was, wait until the new place has held for a few
   frames before drawing from it (one-frame jumps to look-alike corridors are the main failure).
"""
import math
import numpy as np


def route_direction(router, cam_pos, yaw, floor_y, door, dest, ahead=30.0):
    """Unit xz direction of the route over the next `ahead` studs, starting 12 studs in front of the camera."""
    f = np.array([-math.sin(yaw), 0.0, -math.cos(yaw)])
    st = np.array(cam_pos, float) + f * 12.0
    st[1] = floor_y
    rt = router.route(st, door, dest, max_len=ahead + 10)
    if rt is None or len(rt) < 2:
        return None
    seg = np.linalg.norm(np.diff(rt, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    j = min(int(np.searchsorted(s, ahead)), len(rt) - 1)
    v = (rt[j] - rt[0])[[0, 2]]
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


class GuidanceGate:
    def __init__(self, router, min_consensus=0.9, jump=40.0, hold=3, modes=4):
        self.router, self.min_consensus, self.jump, self.hold, self.k = router, min_consensus, jump, hold, modes
        self.reset()

    def reset(self):
        self.shown_pos = None
        self.pending = 0

    def check(self, tracker, door, dest):
        """Returns (ok, reason, consensus)."""
        pos = tracker.pos
        main = route_direction(self.router, pos, tracker.yaw, tracker.floor, door, dest)
        agree = tot = 0.0
        for (mx, mz, mf, w) in tracker.modes(k=self.k):
            g = route_direction(self.router, np.array([mx, mf + tracker.height, mz]), tracker.yaw, mf, door, dest)
            tot += w
            if g is not None and main is not None and g @ main > math.cos(math.radians(30)):
                agree += w
        cons = agree / max(tot, 1e-9)
        if main is None:
            return False, "no route", cons
        if cons < self.min_consensus:
            return False, "ambiguous", cons
        if self.shown_pos is not None and np.linalg.norm((pos - self.shown_pos)[[0, 2]]) > self.jump:
            self.pending += 1
            if self.pending < self.hold:
                return False, "jump", cons
        self.pending = 0
        self.shown_pos = pos.copy()
        return True, "", cons
