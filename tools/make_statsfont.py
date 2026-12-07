"""Build lt2nav/statsfont.npz (glyphs of Roblox's debug-stats font) from a Retina screenshot of the Streaming panel.

  python tools/make_statsfont.py shot.png X0 Y_LABEL

X0, Y_LABEL: capture pixels of the top-left of the "Player Replication Focus:" label's first cell (16 px advance,
34 px lines). Glyphs come from lines whose text is known: the coordinate line below the label (its text is passed
with --coords), the "Last Known Server Stream Center" line (2147483647 three times), and the "----- Streaming -----"
header eight lines above.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lt2nav.statspanel import CELLH, LABEL, LINE, PITCH, ink  # noqa: E402
from lt2nav.capture import read_image  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("shot"); ap.add_argument("x0", type=int); ap.add_argument("y", type=int)
ap.add_argument("--coords", required=True, help='text of the coordinate line, e.g. "(x: 192.94, y: 4.50, z: 55.93)"')
a = ap.parse_args()
img = read_image(str(Path(a.shot).resolve()))
m = ink(img)


def line(row, text, indent=0):
    y = a.y + row * LINE
    out = []
    for k, ch in enumerate(text):
        x = a.x0 + (indent + k) * PITCH
        out.append((ch, m[y: y + CELLH, x: x + PITCH]))
    return out


cells = []
cells += line(1, a.coords, 4)
cells += line(5, "(x: 2147483647, y: 2147483647, z: 2147483647)", 4)
cells += line(-7, "-----")
label = np.concatenate([c for _, c in line(0, LABEL)], 1)
glyphs = {}
for ch, c in cells:
    glyphs.setdefault(ch, []).append(c.astype(np.float32))       # " " too: a blank cell must beat "." and "-"
chars = "".join(sorted(glyphs))
G = np.stack([(np.mean(glyphs[ch], 0) > 0.5) for ch in chars])
out = Path(__file__).resolve().parents[1] / "lt2nav" / "statsfont.npz"
np.savez_compressed(out, chars=np.array(chars), glyphs=G, label=label)
print(f"{out}: {len(chars)} glyphs {chars!r}, label {label.shape}, ink {label.mean():.2f}")
