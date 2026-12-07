"""Compare drawing-pose filters on a live run's measurements (tools/extract_meas.py):
  python tools/eval_filter.py logs/run5 [--nokeys] [--set k=v ...]
Reference = non-causal robust smoothing of the measurements (+-win s), i.e. the slow true motion the filter should
follow. Reports, over frames where guidance is shown: error vs reference (yaw deg, lateral / along studs) and the
frame-to-frame jitter of that error in screen px (960x540 view; yaw + lateral offset of a point 25 studs ahead),
plus pose wander while parked (no driving keys for > 1 s)."""
import argparse, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.stabilize import PoseSmoother, MotionFilter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--nokeys", action="store_true")
ap.add_argument("--set", action="append", default=[])
ap.add_argument("--win", type=float, default=0.5)
ap.add_argument("--ahead", type=float, default=0.4, help="render-loop extrapolation limit (s)")
ap.add_argument("--hz", type=float, default=30.0)
ap.add_argument("--blend", type=float, default=0.0, help="fade corrections in over this time constant (s)")
a = ap.parse_args()
F = 270 / math.tan(math.radians(35))
wrap = lambda d: (d + np.pi) % (2 * np.pi) - np.pi


def reference(t, x, z, yaw, seg):
    """Robust centered local smoothing, per continuous segment."""
    rx, rz, ry = np.full_like(x, np.nan), np.full_like(x, np.nan), np.full_like(x, np.nan)
    uy = yaw.copy()
    for sid in np.unique(seg[seg >= 0]):
        idx = np.flatnonzero(seg == sid)
        uy[idx] = np.unwrap(yaw[idx])
        for i in idx:
            w = idx[np.abs(t[idx] - t[i]) <= a.win]
            if len(w) < 3:
                continue
            for src, dst in ((x, rx), (z, rz), (uy, ry)):
                v = src[w]; m = np.median(v); d = np.abs(v - m); s = 1.4826 * np.median(d) + 1e-6
                keep = d <= 2.5 * s
                tt = t[w][keep] - t[i]
                if keep.sum() >= 3:
                    A = np.vstack([np.ones_like(tt), tt]).T
                    dst[i] = np.linalg.lstsq(A, v[keep], rcond=None)[0][0]
                else:
                    dst[i] = m
    return rx, rz, wrap(ry)


def run_one(path, kind):
    M = np.load(Path(path) / "_meas.npz")["M"]
    t, x, z, yaw, pitch, hgt, flo, ok, thr, steer, conf, reloc = M.T
    has = ~np.isnan(x)
    # continuous segments (split at relocalisations / gaps)
    seg = np.full(len(t), -1); sid = 0; prev = None
    for i in range(len(t)):
        if not has[i]:
            prev = None; continue
        if prev is None or reloc[i] or t[i] - t[prev] > 0.6:
            sid += 1
        seg[i] = sid; prev = i
    rx, rz, ry = reference(t, x, z, yaw, seg)
    keys_known = np.abs(thr).sum() + np.abs(steer).sum() > 0 and not a.nokeys
    if kind == "oneeuro":
        f = PoseSmoother()
    else:
        f = MotionFilter()
        for kv in a.set:
            k, v = kv.split("="); setattr(f, k, float(v))
    out = np.full((len(t), 3), np.nan); cur = None; snaps = [None] * len(t)
    import json
    lg = [json.loads(l) for l in open(Path(path) / "live_debug.jsonl")]
    lt = np.array([r["t"] for r in lg]); lp = np.array([(r.get("keys") or [0, 0, r["t"] + 0.05])[2] for r in lg])
    proc = lp[np.clip(np.searchsorted(lt, t), 0, len(lt) - 1)]
    proc = np.where(np.abs(proc - t) < 0.5, proc, t + 0.05)
    for i in range(len(t)):
        if not has[i]:
            continue
        if seg[i] != cur:
            f.reset(); cur = seg[i]
        keys = {"thr": thr[i], "steer": steer[i]} if keys_known else None
        if kind == "oneeuro":
            d = f.update(yaw[i], pitch[i], hgt[i], x[i], z[i], flo[i], t[i])
        else:
            d = f.update(yaw[i], pitch[i], hgt[i], x[i], z[i], flo[i], t[i], keys=keys)
        out[i] = d["x"], d["z"], d["yaw"]
        snaps[i] = f.snapshot()
    sel = (ok > 0) & ~np.isnan(rx) & ~np.isnan(out[:, 0])
    ey = wrap(out[:, 2] - ry)
    fwd = np.stack([-np.sin(ry), -np.cos(ry)], 1); rgt = np.stack([np.cos(ry), -np.sin(ry)], 1)
    dp = np.stack([out[:, 0] - rx, out[:, 1] - rz], 1)
    lat = (dp * rgt).sum(1); along = (dp * fwd).sum(1)
    px = F * ey + F * lat / 25.0                                # screen offset of a point 25 studs ahead
    jit = np.abs(np.diff(px)); js = sel[1:] & sel[:-1] & (seg[1:] == seg[:-1])
    # parked: no keys for > 1 s
    quiet = (np.abs(thr) < 0.02) & (np.abs(steer) < 0.02)
    qs = np.zeros(len(t), bool); since = None
    for i in range(len(t)):
        since = (since if since is not None else t[i]) if quiet[i] else None
        qs[i] = since is not None and t[i] - since > 1.0
    pk = js & qs[1:] & qs[:-1]
    stepd = np.hypot(np.diff(out[:, 0]), np.diff(out[:, 1])); stepy = np.degrees(np.abs(wrap(np.diff(out[:, 2]))))
    # what the overlay draws: from each update's processing time until the next, redrawn at hz with extrapolation
    ok_i = np.flatnonzero(sel)
    rp, rprev = [], None
    st_, dprev, sprev = [], None, None
    off = None; last = None
    for a_, b_ in zip(ok_i[:-1], ok_i[1:]):
        if seg[a_] != seg[b_] or b_ != a_ + 1:
            rprev = None; off = None; last = None; dprev = sprev = None; continue
        t0 = proc[a_]
        if a.blend > 0 and last is not None:
            newp = PoseSmoother.predict_snapshot(snaps[a_], t0, a.ahead)
            off = {k: (wrap(last[k] - newp[k]) if k == "yaw" else last[k] - newp[k]) for k in ("x", "z", "yaw")}
        for tau in np.arange(proc[a_], proc[b_], 1.0 / a.hz):
            p = PoseSmoother.predict_snapshot(snaps[a_], tau, a.ahead)
            if off is not None:
                w_ = math.exp(-(tau - t0) / a.blend)
                p = dict(p); p["x"] += off["x"] * w_; p["z"] += off["z"] * w_; p["yaw"] = wrap(p["yaw"] + off["yaw"] * w_)
            last = p
            # reference at tau (linear, within the segment)
            j = np.searchsorted(t, tau); j = int(np.clip(j, 1, len(t) - 1))
            if seg[j] != seg[a_] or np.isnan(rx[j]) or np.isnan(rx[j - 1]):
                continue
            u = (tau - t[j - 1]) / (t[j] - t[j - 1])
            qx = rx[j - 1] + u * (rx[j] - rx[j - 1]); qz = rz[j - 1] + u * (rz[j] - rz[j - 1])
            qy = ry[j - 1] + u * wrap(ry[j] - ry[j - 1])
            e_y = wrap(p["yaw"] - qy)
            l_ = (p["x"] - qx) * math.cos(qy) - (p["z"] - qz) * math.sin(qy)
            v = F * e_y + F * l_ / 25.0
            if rprev is not None:
                rp.append(abs(v - rprev))
            rprev = v
            # drawn screen motion per redraw, and its change (stutter), as tools/render_jitter.py measures live
            if dprev is not None:
                m_ = F * wrap(p["yaw"] - dprev["yaw"]) + F * ((p["x"] - dprev["x"]) * math.cos(p["yaw"]) - (p["z"] - dprev["z"]) * math.sin(p["yaw"])) / 25.0
                if sprev is not None:
                    st_.append(abs(m_ - sprev))
                sprev = m_
            dprev = p
    rp = np.array(rp)
    return dict(stut=np.array(st_), rjit=rp, n=int(sel.sum()), yaw=np.degrees(np.abs(ey[sel])), lat=np.abs(lat[sel]), along=np.abs(along[sel]),
                px=np.abs(px[sel]), jit=jit[js], park_n=int(pk.sum()), park_pos=stepd[pk], park_yaw=stepy[pk],
                keys=keys_known)


for kind in ("oneeuro", "motion"):
    R = [run_one(r, kind) for r in a.runs]
    cat = lambda k: np.concatenate([r[k] for r in R])
    print(f"{kind:8s} keys={[r['keys'] for r in R]} n={sum(r['n'] for r in R)}  "
          f"err yaw {np.median(cat('yaw')):.2f}deg lat {np.median(cat('lat')):.2f} along {np.median(cat('along')):.2f}  "
          f"offset px med {np.median(cat('px')):.1f} p90 {np.percentile(cat('px'), 90):.1f}  "
          f"JITTER px med {np.median(cat('jit')):.2f} p90 {np.percentile(cat('jit'), 90):.1f}  "
          f"| STUTTER med {np.median(cat('stut')):.2f} p90 {np.percentile(cat('stut'), 90):.1f} p99 {np.percentile(cat('stut'), 99):.1f} "
          f"| DISPLAY jitter px med {np.median(cat('rjit')):.2f} p90 {np.percentile(cat('rjit'), 90):.1f} p99 {np.percentile(cat('rjit'), 99):.1f}  "
          f"parked({sum(r['park_n'] for r in R)}) step {np.median(cat('park_pos')) if sum(r['park_n'] for r in R) else 0:.3f}st "
          f"{np.median(cat('park_yaw')) if sum(r['park_n'] for r in R) else 0:.3f}deg")
