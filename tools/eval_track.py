"""Tracking accuracy on the rendered test drives (ground-truth camera poses), one process per drive.

  python tools/eval_track.py [--model models/bev_v2.f16.onnx] [--save out/track_base.npz] [--set engine.attr=v ...]

Uses the network outputs cached by tools/cache_drive_preds.py. Reports, over frames where a route is defined:
  shown      share of frames with guidance on
  error      camera position / heading error of the drawn pose while shown (median, p90)
  false      share of shown frames whose drawn position is >10 studs off (guidance confidently wrong)
  wobble     frame-to-frame change of the drawn pose's error (what reads as arrows swimming): position, heading
  reg        pixel registration of the drawn route 8-60 studs ahead (960x540), as tools/eval_engine.py
Per-frame arrays are saved with --save for analysis.
"""
import argparse, json, os, sys, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/bev_v2.f16.onnx")
ap.add_argument("--save", default="")
ap.add_argument("--pred", default="", help="network-output cache to use instead of the model's")
ap.add_argument("--set", action="append", default=[], help="override, e.g. tracker.beta=0.05 or refiner.sd_pos=2")
ap.add_argument("--drives", type=int, default=20)
ap.add_argument("--dt", type=float, default=4.0 / 28.0)
ap.add_argument("--jobs", type=int, default=10)
ap.add_argument("--env", action="append", default=[], help="environment variable for the engine, K=V")
a = ap.parse_args()
for kv in a.env:
    k_, v_ = kv.split("=", 1)
    os.environ[k_] = v_

ROOT = Path("data/drives")
W, H = 960, 540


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


def run_drive(d):
    import warnings
    warnings.filterwarnings("ignore")
    from lt2nav.camera import cf_to_Rt, yaw_pitch_from_R, project, CANON_VFOV, R_from_yaw_pitch
    from lt2nav.engine import NavEngine
    from lt2nav.gate import route_direction
    rows = sorted([json.loads(l) for l in open(ROOT / "labels.jsonl")], key=lambda r: r["id"])
    stem = Path(a.model).name.split(".")[0]
    z = dict(np.load(a.pred or ROOT / f"_pred2_{stem}.npz"))
    meta = {m_["drive"]: m_ for m_ in json.load(open("data/drives_meta.json"))}
    info = np.load(ROOT / "_informative.npy")
    idx = [i for i, r in enumerate(rows) if r["id"] // 1000 == d]
    eng = NavEngine(a.model, device="cpu")
    for kv in a.set:
        k_, v_ = kv.split("=")
        _set(eng, k_, v_)
    cur = {}
    eng.frame_informative = lambda canon: bool(info[cur["i"]])
    eng.evidence_weight = lambda canon, t: 1.0
    eng.infer = lambda canon: (z["cell"][cur["i"]], float(z["yaw"][cur["i"]]), float(z["pitch"][cur["i"]]),
                               float(z["height"][cur["i"]]), float(z["inside"][cur["i"]]), z["bev"][cur["i"]])
    mt = meta[d]
    eng.door_override = mt["door"]
    eng.set_destination(mt["dest"])
    eng.reset_tracking()
    dummy = np.zeros((H, W, 3), np.uint8)
    rec = defaultdict(list)
    t_cpu = 0.0
    for k, i in enumerate(idx):
        cur["i"] = i
        r = rows[i]
        Rg, tg = cf_to_Rt(r["cam"])
        gy, gp = yaw_pitch_from_R(Rg)
        c0 = time.process_time()
        st = eng.step(dummy, t=k * a.dt)
        t_cpu += time.process_time() - c0
        tr = eng.tracker
        g_true = route_direction(eng.router, tg, gy, r["car"][1], mt["door"], mt["dest"]) if info[i] else None
        rec["valid"].append(g_true is not None)
        rec["gt"].append([tg[0], tg[1], tg[2], gy])
        rec["trk"].append([*(tr.pos if tr.pos is not None else [np.nan] * 3), tr.yaw if tr.yaw is not None else np.nan])
        rec["conf"].append(tr.confidence)
        rec["reloc"].append(bool(getattr(tr, "relocalized", False)))
        rec["shown"].append(st["render"] is not None)
        p = eng.draw_predict(k * a.dt) if st["render"] is not None else None
        if p is None:
            rec["drawn"].append([np.nan] * 5)
            rec["reg"].append(np.nan)
            continue
        Re = R_from_yaw_pitch(p["yaw"], p["pitch"])
        te = np.array([p["x"], p["floor"] + p["height"], p["z"]])
        rec["drawn"].append([te[0], te[1], te[2], p["yaw"], p["pitch"]])
        reg = np.nan
        route = st["route"]
        seg = np.linalg.norm(np.diff(route, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        sel = (s >= 8) & (s <= 60)
        if sel.sum() >= 2 and g_true is not None:
            pts = route[sel] + [0, 0.35, 0]
            ue, de = project(pts, Re, te, W, H, CANON_VFOV)
            ug, dg = project(pts, Rg, tg, W, H, CANON_VFOV)
            ok = (de > 1) & (dg > 1)
            if ok.any():
                reg = float(np.median(np.linalg.norm(ue[ok] - ug[ok], axis=1)))
        rec["reg"].append(reg)
    out = {k: np.array(v, float) for k, v in rec.items()}
    out["drive"] = np.full(len(idx), d)
    out["cpu"] = np.array([t_cpu / max(len(idx), 1)])
    return out


def wrapd(x):
    return (x + 180) % 360 - 180


def summarise(R):
    valid = R["valid"] > 0
    shown = R["shown"] > 0
    m = valid & shown
    gt, dr = R["gt"], R["drawn"]
    pe = np.linalg.norm((dr[:, [0, 2]] - gt[:, [0, 2]]), axis=1)
    ye = np.abs(wrapd(np.degrees(dr[:, 3] - gt[:, 3])))
    # wobble: change of the error vector between consecutive shown frames of the same drive
    ev = np.c_[dr[:, 0] - gt[:, 0], dr[:, 2] - gt[:, 2]]
    yv = wrapd(np.degrees(dr[:, 3] - gt[:, 3]))
    same = (R["drive"][1:] == R["drive"][:-1]) & m[1:] & m[:-1]
    wp = np.linalg.norm(ev[1:] - ev[:-1], axis=1)[same]
    wy = np.abs(wrapd(yv[1:] - yv[:-1]))[same]
    reg = R["reg"][m]
    reg = reg[np.isfinite(reg)]
    res = {
        "shown": float(shown[valid].mean()),
        "pos_med": float(np.median(pe[m])), "pos_p90": float(np.percentile(pe[m], 90)),
        "yaw_med": float(np.median(ye[m])), "yaw_p90": float(np.percentile(ye[m], 90)),
        "false10": float((pe[m] > 10).mean()), "false20": float((pe[m] > 20).mean()),
        "good_avail": float(((pe < 6) & m).sum() / valid.sum()),
        "wob_pos": float(np.median(wp)), "wob_pos90": float(np.percentile(wp, 90)),
        "wob_yaw": float(np.median(wy)), "wob_yaw90": float(np.percentile(wy, 90)),
        "reg_med": float(np.median(reg)), "reg_p90": float(np.percentile(reg, 90)),
        "relocs": int(R["reloc"].sum()), "cpu_ms": float(1000 * R["cpu"].mean()),
    }
    return res


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(ROOT / "labels.jsonl")]
    drives = sorted({r["id"] // 1000 for r in rows})[: a.drives]
    t0 = time.time()
    with Pool(a.jobs) as pool:
        outs = pool.map(run_drive, drives)
    R = {k: np.concatenate([o[k] for o in outs]) for k in outs[0] if k != "cpu"}
    R["cpu"] = np.array([o["cpu"][0] for o in outs])
    res = summarise(R)
    print(f"[{' '.join(a.set + a.env)}] {time.time() - t0:.0f}s")
    print("  shown {shown:.1%}  good(<6 studs) {good_avail:.1%}  false>10 {false10:.1%}  >20 {false20:.1%}  relocs {relocs}".format(**res))
    print("  pos med {pos_med:.2f} p90 {pos_p90:.1f} studs   yaw med {yaw_med:.2f} p90 {yaw_p90:.1f} deg".format(**res))
    print("  wobble pos med {wob_pos:.2f} p90 {wob_pos90:.2f} studs  yaw med {wob_yaw:.2f} p90 {wob_yaw90:.2f} deg".format(**res))
    print("  reg med {reg_med:.0f}px p90 {reg_p90:.0f}px   cpu {cpu_ms:.1f} ms/frame".format(**res))
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.save, **R)
