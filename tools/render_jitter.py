"""On-screen stability from a live debug session's logs/render_debug.jsonl (the pose actually drawn at ~30 Hz):
  python tools/render_jitter.py [t0 t1]
Per redraw: change of the screen position of a point 25 studs ahead (px, 960x540 view), split by whether a
driving key was held (from live_debug.jsonl)."""
import json, math, sys
import numpy as np
F = 270 / math.tan(math.radians(35))
R = [json.loads(l) for l in open("logs/render_debug.jsonl")]
L = [json.loads(l) for l in open("logs/live_debug.jsonl")]
t0 = float(sys.argv[1]) if len(sys.argv) > 1 else -1e18
t1 = float(sys.argv[2]) if len(sys.argv) > 2 else 1e18
R = [r for r in R if t0 <= r["t"] <= t1]
t = np.array([r["t"] for r in R]); x = np.array([r["x"] for r in R]); z = np.array([r["z"] for r in R])
y = np.array([r["yaw"] for r in R]); p = np.array([r["pitch"] for r in R])
dy = (np.diff(y) + np.pi) % (2 * np.pi) - np.pi
lat = np.diff(x) * np.cos(y[1:]) - np.diff(z) * np.sin(y[1:])
sp = F * dy + F * lat / 25.0                      # signed screen motion per redraw
px = np.abs(sp)
acc = np.abs(np.diff(sp, prepend=sp[0]))            # change of that motion: stutter (true camera motion is smooth)
vp = np.abs(F * np.diff(p))
lt = np.array([l["t"] for l in L]); act = np.array([abs(l["keys"][0]) + abs(l["keys"][1]) > 0.02 for l in L])
a = act[np.clip(np.searchsorted(lt, t[1:]) - 1, 0, len(lt) - 1)]
ok = np.diff(t) < 0.1
for name, m in (("keys held", a & ok), ("no keys", ~a & ok)):
    if m.sum():
        print(f"{name:10s} n={m.sum():5d}  horizontal px/redraw med {np.median(px[m]):.2f} p90 {np.percentile(px[m], 90):.2f} "
              f"p99 {np.percentile(px[m], 99):.1f}  | stutter med {np.median(acc[m]):.2f} p90 {np.percentile(acc[m], 90):.2f} p99 {np.percentile(acc[m], 99):.1f} |  vertical med {np.median(vp[m]):.2f} p90 {np.percentile(vp[m], 90):.2f}")
