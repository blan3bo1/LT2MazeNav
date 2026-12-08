"""Summary of the last N seconds of logs/live_debug.jsonl:  python tools/live_status.py [seconds]"""
import json, math, sys, collections
from pathlib import Path
sec = float(sys.argv[1]) if len(sys.argv) > 1 else 60
L = [json.loads(l) for l in open(Path(__file__).parent.parent / "logs" / "live_debug.jsonl")]
t1 = L[-1]["t"]; L = [d for d in L if d["t"] > t1 - sec]
for d in L:
    if "event" in d:                                   # capture changes, slow ticks, stalls, errors
        print(round(d["t"] - t1, 1), "EVENT", {k: v for k, v in d.items() if k != "t"})
L = [d for d in L if "event" not in d]
n = max(len(L), 1)
print(len(L), "frames; position", round(100 * sum(d["fix"] is not None for d in L) / n), "%; arrows shown",
      round(100 * sum(bool(d["showing"]) for d in L) / n), "%")
print(collections.Counter(d["ap"][:34] for d in L).most_common(6))
step = max(1, len(L) // 12)
for d in L[::step]:
    cam = d.get("cam")
    c = "-" if cam is None else f"car yaw {math.degrees(cam[0]):6.1f} slope {math.degrees(cam[1]):5.1f} zoom {cam[2]:4.1f}" \
                                f"{' reversing' if cam[3] else ''}"
    h = "-" if d.get("heading") is None else f"{math.degrees(d['heading']):6.1f}"
    print(round(d["t"] - t1, 1), d["fix"] and [round(v) for v in d["fix"]], "head", h, "|", c, "|", int(bool(d["showing"])),
          d["status"][:24], d["rem"] and round(d["rem"]), d["ap"][:30])
