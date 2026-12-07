"""Summary of the last N seconds of logs/live_debug.jsonl:  python tools/live_status.py [seconds]"""
import json, sys, collections
from pathlib import Path
sec = float(sys.argv[1]) if len(sys.argv) > 1 else 60
L = [json.loads(l) for l in open(Path(__file__).parent.parent / "logs" / "live_debug.jsonl")]
t1 = L[-1]["t"]; L = [d for d in L if d["t"] > t1 - sec]
print(len(L), "frames; shown", round(100 * sum(d["showing"] for d in L) / max(len(L), 1)), "%")
print(collections.Counter(d["ap"][:34] for d in L).most_common(6))
step = max(1, len(L) // 12)
for d in L[::step]:
    print(round(d["t"] - t1, 1), [round(v) for v in d["pos"]], round(d["conf"], 2), int(d["showing"]), d["why"][:14],
          d["rem"] and round(d["rem"]), d["ap"][:30])
