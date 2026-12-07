"""Local HTTP server that Roblox Studio talks to while rendering the training set.

Studio (tools/studio_capture.luau) fetches pose samples from here, poses the camera, then POSTs /shot;
this server grabs the Studio window, crops the 3D viewport to the canonical 16:9 view and saves it.

    .venv/bin/python tools/capture_server.py --samples data/samples_0.json --out data/renders
"""
import argparse, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lt2nav.capture import find_window, WindowGrabber  # noqa: E402
_GRABBER = WindowGrabber(half=False)


def grab(wid):
    # Quartz window capture returns nothing in some processes on newer macOS; WindowGrabber falls back to screencapture
    return _GRABBER.grab(wid)
from lt2nav.camera import CANON_W, CANON_H  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--samples", default="data/samples_0.json")
ap.add_argument("--out", default="data/renders")
ap.add_argument("--port", type=int, default=8766)
ap.add_argument("--no-surface", action="store_true", help="skip on-foot/driving shots outside the cave region (keep negatives)")
args = ap.parse_args()

SAMPLES = json.load(open(args.samples))


def spatial_order(samples, band=48.0):
    """Order shots so Studio rarely has to rebuild lighting: all cave shots (one lighting setup) in a serpentine
    path through space, then outdoor shots grouped by 3-hour clock bucket (matches studio_capture.luau).
    Grouped by vehicle too: a vehicle switch costs ~1 s while its lamps relight."""
    def is_cave(s):  # same test as inCave() in studio_capture.luau (Region_CaveMaze box, car position + 4 up)
        if s["kind"] == "neg":
            return False
        return (abs(s["x"] - 4173.2) <= 1024 and abs(s["y"] + 4 + 161.6) <= 102.8 + 2 and abs(s["z"] - 615.5) <= 714.5)
    def serp(s, b):
        row = int(s["z"] // b)
        return (row, s["x"] if row % 2 == 0 else -s["x"])
    cave = sorted([s for s in samples if is_cave(s)], key=lambda s: (s["cam"]["vehicle"], serp(s, band)))
    out = [s for s in samples if not is_cave(s)]
    out.sort(key=lambda s: ((int(s["cam"]["clock"] / 3 + 0.5) * 3) % 24, s["cam"]["vehicle"], s["kind"] == "neg", serp(s, 400 if s["kind"] == "neg" else band)))
    return cave + out


SAMPLES = spatial_order(SAMPLES)
if args.no_surface:
    _c = lambda s: abs(s["x"] - 4173.2) <= 1024 and abs(s["y"] + 4 + 161.6) <= 102.8 + 2 and abs(s["z"] - 615.5) <= 714.5
    SAMPLES = [s for s in SAMPLES if s["kind"] == "neg" or _c(s)]
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
LABELS = open(OUT / "labels.jsonl", "a")
done = set()
if (OUT / "labels.jsonl").exists():
    for line in open(OUT / "labels.jsonl"):
        try:
            done.add(json.loads(line)["id"])
        except Exception:
            pass
state = {"viewport": None, "win": None, "count": 0, "t0": time.time(), "checked": None, "rejects": 0}


def marker_code(img):
    """Decode the 3-bit frame marker near the viewport's top-left corner (see studio_capture.luau)."""
    x0, y0, x1, y1 = state["viewport"]
    vw, vh = x1 - x0, y1 - y0
    cx, cy = x0 + int(vw * 0.035), y0 + int(vh * 0.035)
    patch = img[max(cy - 3, 0):cy + 4, max(cx - 3, 0):cx + 4].reshape(-1, 3).astype(int)
    b, g, r = np.median(patch, axis=0)
    return int(r > 128) | (int(g > 128) << 1) | (int(b > 128) << 2)
lock = threading.Lock()


def studio_window():
    w = find_window("Roblox Studio", ".rbxl")
    if w is None:
        w = find_window("Roblox Studio")
    return w


def calibrate(img):
    """Find the 3D viewport: Studio shows a full-screen magenta part during calibration."""
    b, g, r = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
    m = (r > 200) & (b > 200) & (g < 60)
    ys, xs = np.nonzero(m)
    if len(xs) < 1000:
        return None
    # largest axis-aligned rectangle: use robust percentiles
    x0, x1 = np.percentile(xs, [0.2, 99.8]).astype(int)
    y0, y1 = np.percentile(ys, [0.2, 99.8]).astype(int)
    return [int(x0) + 2, int(y0) + 2, int(x1) - 2, int(y1) - 2]


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/samples":
            start = int(q.get("start", [0])[0]); n = int(q.get("n", [100])[0])
            batch = [s for s in SAMPLES[start:start + n] if s["id"] not in done]
            return self._send(200, {"samples": batch, "next": start + n, "total": len(SAMPLES)})
        if u.path == "/script":
            src = (Path(__file__).resolve().parent / "studio_capture.luau").read_text()
            return self._send(200, src, "text/plain")
        if u.path == "/status":
            el = time.time() - state["t0"]
            return self._send(200, {"count": state["count"], "done": len(done), "rate": state["count"] / max(el, 1e-3), "viewport": state["viewport"], "rejects": state["rejects"]})
        self._send(404, "no")

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0)); body = json.loads(self.rfile.read(n) or b"{}")
        if u.path == "/calibrate":
            w = studio_window()
            if w is None:
                return self._send(500, {"error": "studio window not found"})
            img = grab(w[0])
            if img is None or img.mean() < 1:
                return self._send(503, {"error": "window not capturable (screen locked or off-space)"})
            vp = calibrate(img)
            state["viewport"], state["win"] = vp, w[0]
            cv2.imwrite(str(OUT / "_calib.jpg"), img)
            if vp is None:
                return self._send(500, {"error": "viewport not found"})
            x0, y0, x1, y1 = vp
            return self._send(200, {"viewport": vp, "w": x1 - x0, "h": y1 - y0})
        if u.path == "/grab":  # debug: save the full window as data/<out>/_grab_<name>.jpg
            w = studio_window(); img = grab(w[0])
            cv2.imwrite(str(OUT / f"_grab_{body.get('name', 'x')}.jpg"), img)
            return self._send(200, {"ok": True, "mean": float(img.mean())})
        if u.path == "/check":  # grab now; accept only if the frame marker matches this shot id
            if state["viewport"] is None:
                return self._send(500, {"error": "not calibrated"})
            img = grab(state["win"])
            if img is None or img.mean() < 1:
                return self._send(503, {"error": "window not capturable (screen locked or off-space)"})
            code = marker_code(img)
            ok = code == body["id"] % 8
            if ok:
                state["checked"] = (body["id"], img)
            else:
                state["rejects"] += 1
            return self._send(200, {"ok": ok, "code": code})
        if u.path == "/shot":
            if state["viewport"] is None:
                return self._send(500, {"error": "not calibrated"})
            if state["checked"] is None or state["checked"][0] != body["id"]:
                return self._send(409, {"error": "shot not checked"})
            img = state["checked"][1]
            x0, y0, x1, y1 = state["viewport"]
            vp = img[y0:y1, x0:x1]
            vw, vh = x1 - x0, y1 - y0
            # crop to canonical 16:9 (Studio sets its FOV so this crop matches the game's 70 deg vertical FOV)
            if vw / vh < 16 / 9:
                ch = int(round(vw * 9 / 16)); cy = (vh - ch) // 2
                crop = vp[cy:cy + ch]
            else:
                cw = int(round(vh * 16 / 9)); cx = (vw - cw) // 2
                crop = vp[:, cx:cx + cw]
            crop = cv2.resize(crop, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)
            sid = body["id"]
            if state["count"] < 4:
                cv2.imwrite(str(OUT / f"_full_{sid}.jpg"), img)
            cv2.imwrite(str(OUT / f"{sid:06d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            with lock:
                LABELS.write(json.dumps(body) + "\n"); LABELS.flush()
                done.add(sid); state["count"] += 1
            return self._send(200, {"ok": True})
        self._send(404, "no")


print(f"capture server on :{args.port}, {len(SAMPLES)} samples, {len(done)} already done", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
