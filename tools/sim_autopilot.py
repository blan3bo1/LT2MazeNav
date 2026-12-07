"""Closed-loop test of the autopilot controller on real maze routes with a simple car model.

The 'game' is a kinematic bicycle car driven by the same W/A/S/D duty cycles the autopilot would press; the
controller sees what it would see live: a smoothed camera pose (camera ~12 studs behind, heading lagging the
car like Roblox's vehicle camera) arriving ~6 times a second, 0.2 s late, with noise.

  python tools/sim_autopilot.py [--trials 6] [--noise 3]
Reports per trial: reached destination?, time, mean/max distance from the route, closest approach to a wall.
"""
import argparse, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.autopilot import Autopilot, PERIOD  # noqa: E402
from lt2nav.router import Router  # noqa: E402
from lt2nav.stabilize import PoseSmoother, RouteAnchor  # noqa: E402
from lt2nav.world import ENTRANCE, DESTINATIONS  # noqa: E402

ap_ = argparse.ArgumentParser()
ap_.add_argument("--trials", type=int, default=6)
ap_.add_argument("--noise", type=float, default=3.0, help="position noise (studs, 1 sigma)")
ap_.add_argument("--yaw_noise", type=float, default=2.0)
ap_.add_argument("--latency", type=float, default=0.2)
ap_.add_argument("--rate", type=float, default=6.0)
ap_.add_argument("--max_time", type=float, default=150.0)
ap_.add_argument("--seed", type=int, default=0)
ap_.add_argument("--trace", action="store_true")
ap_.add_argument("--only", type=int, default=-1)
ap_.add_argument("--cam_lag", type=float, default=0.35, help="vehicle-camera heading time constant (s)")
ap_.add_argument("--accel", type=str, default="1.0", help="car acceleration scale(s), e.g. 0.4,1,2.5 (LT2: framerate-dependent)")
a = ap_.parse_args()
rng = np.random.default_rng(a.seed)
router = Router()
g = router.g
clear = g.clearance
from scipy.spatial import cKDTree  # noqa: E402
_tree = cKDTree(router.xyz * [1, 0.85, 1])   # ~3.5 studs of vertical reach: steps and ramps


class FakeEngine:
    def __init__(self):
        self.smoother = PoseSmoother()
        self.anchor = RouteAnchor(router)


def nearest_clear(p):
    """Best wall clearance of the drivable cells right under the car (steps/ramps: several levels nearby)."""
    q = np.asarray(p) * [1, 0.85, 1]
    idx = _tree.query_ball_point(q, 3.0)
    if not idx:
        d, n = _tree.query(q)
        return (clear[n], router.xyz[n]) if d < 30 else (0.0, p)
    idx = np.asarray(idx)
    j = idx[int(np.argmax(clear[idx]))]
    return clear[j], router.xyz[j]


def trial(start, door, dest, accel=1.0):
    eng = FakeEngine()
    ap = Autopilot(keys=False)
    ap.engage()
    full = router.route(start, door, dest)
    if full is None:
        return None
    # car state: start on the route, facing along it
    x, z = full[0][0], full[0][2]
    y = full[0][1]
    d0 = full[min(5, len(full) - 1)] - full[0]
    head = math.atan2(-d0[0], -d0[2])          # Roblox yaw: 0 looks down -Z
    v, cam_yaw = 0.0, head
    t, dt = 0.0, 0.01
    hist = []                                  # (t, camera pose) for latency
    next_obs = 0.0
    xte, min_clear, hits, modes = [], 99.0, 0, {}
    while t < a.max_time:
        # --- keys from the autopilot's duty cycles (same PWM rule as the key thread)
        ph = (t % PERIOD) / PERIOD
        st_, th_ = ap.steer, ap.throttle
        steer = (1 if (st_ > 0 and ph < st_) else 0) - (1 if (st_ < 0 and ph < -st_) else 0)
        thr = (1 if (th_ > 0 and ph < th_) else 0) - (1 if (th_ < 0 and ph < -th_) else 0)
        if not ap.enabled:
            steer = thr = 0
        # --- car (VehicleSeat-like): accelerate toward max speed, reverse with S, bicycle steering
        acc = accel * (14.0 * thr - 0.6 * v)
        if thr < 0 and v > 0:
            acc = -25.0 * accel
        v = float(np.clip(v + acc * dt, -10.0, 28.0))
        head += -steer * (v / 8.0) * math.tan(math.radians(30)) * dt     # D = steer right = yaw decreasing
        fwd = np.array([-math.sin(head), -math.cos(head)])
        nx, nz = x + fwd[0] * v * dt, z + fwd[1] * v * dt
        c, node = nearest_clear(np.array([nx, y, nz]))
        if c < 2.0:            # hit a wall: stop dead
            if abs(v) > 1:
                hits += 1
            v = 0.0
        else:
            x, z, y = nx, nz, node[1]
        cam_yaw += math.atan2(math.sin(head - cam_yaw), math.cos(head - cam_yaw)) * min(1.0, dt / max(a.cam_lag, dt))
        cf = np.array([-math.sin(cam_yaw), -math.cos(cam_yaw)])
        hist.append((t, x - cf[0] * 12, z - cf[1] * 12, y, cam_yaw))
        # --- observation (latency + noise) -> controller
        if t >= next_obs and t > a.latency:
            next_obs = t + 1.0 / a.rate
            k = max(0, int((t - a.latency) / dt) - 1)
            _, ox, oz, oy, oyaw = hist[min(k, len(hist) - 1)]
            ox += rng.normal(0, a.noise); oz += rng.normal(0, a.noise)
            oyaw += math.radians(rng.normal(0, a.yaw_noise))
            sm = eng.smoother.update(oyaw, math.radians(-15), 9.0, ox, oz, oy, t)
            f3 = np.array([-math.sin(sm["yaw"]), 0, -math.cos(sm["yaw"])])
            car = np.array([sm["x"], sm["floor"], sm["z"]]) + f3 * 12
            route = eng.anchor.update(car, door, dest)
            seg = np.linalg.norm(np.diff(eng.anchor.full, axis=0), axis=1) if eng.anchor.full is not None else None
            rem = float(seg[eng.anchor.idx:].sum()) if seg is not None else None
            st = {"render": {} if route is not None else None, "route": route, "remaining": rem}
            ap.control(st, eng, t)
        # metrics
        if int(t / dt) % 10 == 0:
            dd = np.linalg.norm(full[:, [0, 2]] - [x, z], axis=1)
            xte.append(dd.min())
        min_clear = min(min_clear, c)
        modes[ap.mode] = modes.get(ap.mode, 0) + dt
        if a.trace and int(t / dt) % 100 == 0:
            print(f"   t={t:5.1f} v={v:5.1f} xte={xte[-1]:5.1f} clr={c:4.1f} mode={ap.mode} steer={ap.steer:+.2f} thr={ap.throttle:+.2f} gain={ap.acc_gain:.1f} i={ap.i_term:.2f}")
        if not ap.enabled:
            break
        t += dt
    end_d = float(np.linalg.norm(np.array([x, z]) - np.array(DESTINATIONS[dest]["pos"])[[0, 2]]))
    return dict(arrived=ap.status == "Autopilot: arrived", t=t, xte_mean=float(np.mean(xte)), xte_max=float(np.max(xte)),
                min_clear=float(min_clear), end=end_d, status=ap.status, hits=hits,
                modes={k: round(v_, 1) for k, v_ in modes.items()})


cases = []
# start inside the maze: points along entrance->dest routes, then drive the rest
for door, dest in [(0, "fineart"), (3, "cavern"), (6, "fineart"), (1, "cavern"), (4, "entrance"), (7, "fineart")][: a.trials]:
    base = router.route(np.array(ENTRANCE, float), door, dest if dest != "entrance" else "fineart")
    s0 = base[int(rng.integers(len(base) // 4, len(base) // 2))]
    cases.append((s0, door, dest))
for acc in [float(x) for x in a.accel.split(",")]:
  print(f"--- acceleration x{acc}")
  for ci, (s0, door, dest) in enumerate(cases):
    if a.only >= 0 and ci != a.only:
        continue
    r = trial(s0, door, dest, acc)
    print(f"door {door} -> {dest:8s}: " + ("no route" if r is None else
          f"{'ARRIVED' if r['arrived'] else 'stopped'} t={r['t']:.0f}s  off-route mean {r['xte_mean']:.1f} max {r['xte_max']:.1f}  "
          f"wall clearance min {r['min_clear']:.1f}  end {r['end']:.0f} studs from dest  wall hits {r['hits']} modes {r['modes']}"))
    sys.stdout.flush()
