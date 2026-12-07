"""Replay the recorded real sessions (logs/run*) through the engine, in parallel, and measure what the player sees.

  python tools/eval_real.py [--set engine.attr=v ...] [--env K=V ...] [--runs run1,run2] [--save out/real.npz]

No ground truth in real sessions, so the measures are about consistency:
  shown      share of in-maze frames with guidance on
  wobble     how far the drawn pose strays from a hindsight-smoothed (centred, 1 s) version of itself, while shown:
             position (studs) and heading (deg), median and p90. Real motion is smooth; the rest is jitter
  jumps      consecutive shown frames whose drawn position moves faster than a car can (teleports on screen)
  retract    shown frames followed within 3 s by a re-localisation more than 30 studs away (guidance that was
             probably wrong: a false positive the tracker itself later corrected)
  cpu        engine CPU per frame (single process)
Uses each run's cached network outputs (written by tools/replay_live.py).
"""
import argparse, glob, json, math, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ap = argparse.ArgumentParser()
ap.add_argument("--set", action="append", default=[])
ap.add_argument("--env", action="append", default=[])
ap.add_argument("--runs", default="run1,run2,run3,run4,run5,run6,run6pre,run7_oneeuro,run8a,run8b,run9,run10")
ap.add_argument("--cache", default="_net_bev_v2_f16_onnx.npz")
ap.add_argument("--save", default="")
ap.add_argument("--jobs", type=int, default=12)
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
for kv in a.env:
    k_, v_ = kv.split("=", 1)
    os.environ[k_] = v_


def _set(obj, path, val):
    parts = path.split(".")
    for p in parts[:-1]:
        obj = getattr(obj, p)
    cur = getattr(obj, parts[-1])
    if isinstance(cur, bool):
        val = val in ("1", "true", "True")
    elif isinstance(cur, int):
        val = int(float(val))
    else:
        val = float(val)
    setattr(obj, parts[-1], val)


def run_one(name):
    import warnings
    warnings.filterwarnings("ignore")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from lt2nav.engine import NavEngine
    run = Path("logs") / name
    files = sorted(glob.glob(str(run / "frames" / "*.jpg")) + glob.glob(str(run / "frames" / "*.png")),
                   key=lambda f: int(Path(f).stem))
    ts = np.array([int(Path(f).stem) / 1000.0 for f in files])
    z = dict(np.load(run / a.cache))
    log = [json.loads(l) for l in open(run / "live_debug.jsonl")]
    dest = "entrance" if any(x.get("rem") and x["rem"] > 1500 for x in log) else "fineart"
    lt = np.array([r["t"] for r in log])
    has_keys = any("keys" in r for r in log)
    eng = NavEngine(Path("models/bev_v2.f16.onnx"), device="cpu", door_override=5)
    for kv in a.set:
        k_, v_ = kv.split("=")
        _set(eng, k_, v_)
    eng.set_destination(dest)
    eng.reset_tracking()
    cur = {}
    eng.infer = lambda canon: (z["cell"][cur["i"]], float(z["yaw"][cur["i"]]), float(z["pitch"][cur["i"]]),
                               float(z["height"][cur["i"]]), float(z["inside"][cur["i"]]), z["bev"][cur["i"]])
    eng.frame_informative = lambda canon: bool(z["info"][cur["i"]])
    ew = eng.evidence_weight
    # evidence_weight only looks at a 64x36 grey thumbnail: the cached 128x72 picture gives the same one
    eng.evidence_weight = lambda canon, t: ew(z["canon_small"][cur["i"]], t)
    dummy = np.zeros((540, 960, 3), np.uint8)
    rec = {k: [] for k in ("t", "shown", "drawn", "reloc", "inside", "conf", "trk")}
    cpu = 0.0
    for i in range(len(files)):
        cur["i"] = i
        keys = None
        if has_keys:
            r = log[int(np.argmin(np.abs(lt - ts[i])))]
            k = r.get("keys")
            keys = None if k is None else {"thr": k[0], "steer": k[1], "dt": 0.08, "t": ts[i]}
        c0 = time.process_time()
        st = eng.step(dummy, t=ts[i], keys=keys)
        cpu += time.process_time() - c0
        tr = eng.tracker
        rec["t"].append(ts[i])
        rec["shown"].append(st["render"] is not None)
        p = eng.draw_predict(ts[i]) if st["render"] is not None else None
        rec["drawn"].append([np.nan] * 4 if p is None else [p["x"], p["z"], p["yaw"], p["floor"] + p["height"]])
        rec["reloc"].append(bool(getattr(tr, "relocalized", False)))
        rec["inside"].append(float(tr.inside))
        rec["conf"].append(float(tr.confidence))
        rec["trk"].append([np.nan] * 2 if tr.pos is None else [tr.pos[0], tr.pos[2]])
    out = {k: np.array(v, float) for k, v in rec.items()}
    out["cpu"] = np.array([cpu / max(len(files), 1)])
    out["run"] = np.full(len(files), hash(name) % 100000)
    return name, out


def wrapd(x):
    return (x + 180) % 360 - 180


def metrics(out):
    t, sh, dr = out["t"], out["shown"] > 0, out["drawn"]
    n = len(t)
    ins = out["inside"] >= 0.5
    # hindsight reference: centred moving average over +-0.5 s of shown frames, per contiguous shown segment
    wp, wy = [], []
    seg_start = None
    segs = []
    for i in range(n + 1):
        if i < n and sh[i] and seg_start is None:
            seg_start = i
        elif seg_start is not None and (i == n or not sh[i] or t[i] - t[i - 1] >= 0.6):
            segs.append((seg_start, i))
            seg_start = i if (i < n and sh[i]) else None
    for s0, s1 in segs:
        if s1 - s0 < 5:
            continue
        tt = t[s0:s1]
        P = dr[s0:s1]
        yy = np.unwrap(P[:, 2])
        for j in range(len(tt)):
            k = np.abs(tt - tt[j]) <= 0.5
            if k.sum() < 3:
                continue
            wp.append(math.hypot(P[j, 0] - P[k, 0].mean(), P[j, 1] - P[k, 1].mean()))
            wy.append(abs(math.degrees(yy[j] - yy[k].mean())))
    jumps = 0
    for i in range(1, n):
        if sh[i] and sh[i - 1]:
            d = math.hypot(dr[i, 0] - dr[i - 1, 0], dr[i, 1] - dr[i - 1, 1])
            if d > 70 * 1.5 * max(t[i] - t[i - 1], 0.05) + 3:
                jumps += 1
    # retractions: shown frames followed within 3 s by a relocalisation >30 studs away
    retract = 0
    rel = np.flatnonzero(out["reloc"] > 0)
    for r in rel:
        if r == 0 or not np.isfinite(out["trk"][r, 0]):
            continue
        prev = np.flatnonzero(sh[:r] & (t[:r] >= t[r] - 3.0))
        if len(prev):
            d = np.hypot(dr[prev, 0] - out["trk"][r, 0], dr[prev, 1] - out["trk"][r, 1])
            retract += int((d > 30).sum())
    return {"n": n, "shown": float(sh[ins].mean()) if ins.any() else 0.0, "wp": wp, "wy": wy, "jumps": jumps,
            "retract": retract, "nshown": int(sh.sum()), "cpu": float(out["cpu"][0])}


if __name__ == "__main__":
    runs = a.runs.split(",")
    t0 = time.time()
    with Pool(min(a.jobs, len(runs))) as pool:
        res = pool.map(run_one, runs)
    tot = {"wp": [], "wy": [], "jumps": 0, "retract": 0, "nshown": 0, "n": 0, "shown_w": 0.0, "cpu": []}
    for name, out in res:
        m = metrics(out)
        if not a.quiet:
            print(f"  {name:13s} shown {m['shown']:4.0%}  wobble pos {np.median(m['wp']) if m['wp'] else 0:.2f}/{np.percentile(m['wp'], 90) if m['wp'] else 0:.2f}"
                  f"  yaw {np.median(m['wy']) if m['wy'] else 0:.2f}/{np.percentile(m['wy'], 90) if m['wy'] else 0:.2f}  jumps {m['jumps']}"
                  f"  retract {m['retract']}  cpu {1000 * m['cpu']:.0f}ms")
        tot["wp"] += m["wp"]; tot["wy"] += m["wy"]; tot["jumps"] += m["jumps"]; tot["retract"] += m["retract"]
        tot["nshown"] += m["nshown"]; tot["n"] += m["n"]; tot["shown_w"] += m["shown"] * m["n"]; tot["cpu"].append(m["cpu"])
    wp, wy = np.array(tot["wp"]), np.array(tot["wy"])
    print(f"[{' '.join(a.set + a.env)}] {time.time() - t0:.0f}s")
    print(f"  REAL shown {tot['shown_w'] / tot['n']:.1%}  wobble pos med {np.median(wp):.2f} p90 {np.percentile(wp, 90):.2f} studs"
          f"  yaw med {np.median(wy):.2f} p90 {np.percentile(wy, 90):.2f} deg  jumps {tot['jumps']}"
          f"  retract {tot['retract']} ({tot['retract'] / max(tot['nshown'], 1):.1%} of shown)  cpu {1000 * np.mean(tot['cpu']):.0f} ms/frame")
    if a.save:
        np.savez_compressed(a.save, **{f"{name}__{k}": v for name, out in res for k, v in out.items()})
