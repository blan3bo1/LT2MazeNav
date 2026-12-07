"""Read the player's exact position from Roblox's own debug stats panel (Shift+F3, "Streaming" page).

The panel prints "Player Replication Focus:" followed by "(x: 192.94, y: 4.50, z: 55.93)": the character's world
position, two decimals. It is drawn in a fixed-width font, white on a dark box anchored to the bottom right of the
game window, so reading it is a matter of cutting the line into character cells and matching each against a stored
glyph. No OCR library, a fraction of a millisecond per frame.

Everything is done at a canonical scale (16 px character advance, 34 px line pitch: macOS Retina); a capture at
another scale is resized first. The label is found once by template correlation, after which only the coordinate
line is read; the label is re-checked each read and searched for again when it moves.
"""
import re
from pathlib import Path

import numpy as np

PITCH = 16          # canonical character advance (px)
LINE = 34           # canonical line pitch (px)
CELLH = 32          # canonical cell height (px)
LABEL = "Player Replication Focus:"
FONT = Path(__file__).with_name("statsfont.npz")
INK = 150           # text is white; min(B, G, R) above this is ink (the box behind it is darkened game picture)
_COORD = re.compile(r"\(x:(-?\d+\.\d+),y:(-?\d+\.\d+),z:(-?\d+\.\d+)\)")


def ink(bgr):
    return np.asarray(bgr).min(2) > INK


INK_UP = 120        # threshold after upscaling a low-resolution capture: thin strokes (the minus sign) spread over two
                    # pixel rows at half intensity


def ink_at(bgr, s):
    """Ink mask of a capture brought to canonical scale (s = canonical px per capture px)."""
    if abs(s - 1.0) < 1e-3:
        return ink(bgr)
    from .imgops import resize_area
    g = np.asarray(bgr).min(2)
    h, w = g.shape
    g = resize_area(g, max(1, int(round(w * s))), max(1, int(round(h * s))))
    return g > (INK_UP if s > 1 else INK)


def resize_mask(m, s):
    """Area-resize a boolean mask by factor s (canonical = capture * s), re-thresholded at half coverage."""
    if abs(s - 1.0) < 1e-3:
        return m
    from .imgops import resize_area
    h, w = m.shape
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    return resize_area((m * 255).astype(np.uint8), nw, nh) > 127


class StatsPanel:
    RELOCATE_AFTER = 3

    def __init__(self, font=FONT):
        z = np.load(font)
        self.chars = str(z["chars"])
        self.glyphs = z["glyphs"].astype(np.float32)          # (n, CELLH, PITCH) 0/1
        self.label = z["label"].astype(np.float32)            # (CELLH, len(LABEL) * PITCH)
        self.loc = None                                       # (x0, y0, scale): label cell origin in the capture
        self.misses = 0

    # ---------------------------------------------------------------- locating
    def locate(self, bgr, scales=(2.0, 1.0, 1.5, 1.25, 1.75, 2.5, 0.75), template=None, accept=0.75, need=0.5):
        """Find the label in a capture of (part of) the game window. scale = canonical px per capture px; the
        scales are tried in turn until one matches clearly. Returns (x0, y0, scale) in capture pixels, or None."""
        from scipy.signal import fftconvolve
        g = np.asarray(bgr).min(2)
        best = None
        for s in scales:
            # the template brought to the capture's scale (cheaper than bringing the capture to the template's);
            # in a low-resolution capture thin strokes are fainter and the template's are thinner: lower thresholds
            lo = s > 1.2
            m = (g > (INK_UP if lo else INK)).astype(np.float32)
            T = (self.label if template is None else template) > 0.5
            if abs(s - 1.0) >= 1e-3:
                from .imgops import resize_area
                h0, w0 = T.shape
                T = resize_area((T * 255).astype(np.uint8), max(1, round(w0 / s)), max(1, round(h0 / s))) > (64 if lo else 127)
            T = T.astype(np.float32)
            h, w = T.shape
            if m.shape[0] < h or m.shape[1] < w or T.sum() < 20:
                continue
            # score = ink where the template has ink, minus ink where it has none, over the template's ink
            pos = fftconvolve(m, T[::-1, ::-1], mode="valid")
            c = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            box = c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]       # all ink under the template
            sc = (2 * pos - box) / T.sum()
            k = int(np.argmax(sc))
            y, x = divmod(k, sc.shape[1])
            if best is None or sc[y, x] > best[0]:
                best = (float(sc[y, x]), float(x), float(y), s)
            if best[0] > accept:
                break
        if best is None or best[0] < need:
            return None
        return best[1], best[2], best[3]

    def any_page(self, bgr):
        """Is some page of the debug stats showing? Every page has "----- Title -----" header lines. Looks for a
        header's "----- " (dashes then a gap) at the scale the coordinates were last read at, or the usual ones."""
        if getattr(self, "_dash", None) is None:
            d = self.glyphs[self.chars.index("-")]
            self._dash = np.concatenate([d] * 5 + [np.zeros_like(d)], 1)
        scales = (self.loc[2],) if self.loc else (2.0, 1.0)
        # at half resolution the dashes come out one pixel row thick against the template's two: lower bar
        return any(self.locate(bgr, scales=(s,), template=self._dash, accept=9, need=0.45 if s > 1.2 else 0.8)
                   is not None for s in scales)

    # ---------------------------------------------------------------- reading
    def read_line(self, m):
        """Text of a canonical-scale ink mask of one line (CELLH tall, starting at a cell boundary)."""
        out = []
        G = self.glyphs
        n = m.shape[1] // PITCH
        for k in range(n):
            c = m[:, k * PITCH:(k + 1) * PITCH].astype(np.float32)
            if c.sum() < 4:
                out.append(" ")
                continue
            best, bd = "?", 1e9
            for dx in (-1, 0, 1):            # tolerate a pixel of misalignment
                cc = np.roll(c, dx, 1)
                d = np.abs(G - cc[None]).sum((1, 2))
                j = int(np.argmin(d))
                if d[j] < bd:
                    best, bd = self.chars[j], float(d[j])
            out.append(best if bd <= 0.12 * CELLH * PITCH else "?")
        return "".join(out)

    def label_score(self, mlab):
        """Fit of the label template to an ink mask (CELLH + 4 tall, 4 wider: the label +-2 px), best shift."""
        T = self.label
        h, w = T.shape
        best = -1.0
        for dy in range(mlab.shape[0] - h + 1):
            for dx in range(mlab.shape[1] - w + 1):
                m = mlab[dy:dy + h, dx:dx + w]
                best = max(best, float((m * T).sum() - (m * (1 - T)).sum()) / T.sum())
        return best

    def boxes(self, loc=None):
        """Capture-pixel boxes (x, y, w, h) of the label and of the coordinate line, for a located panel."""
        x0, y0, s = loc or self.loc
        w = len(LABEL) * PITCH / s
        lab = (x0, y0, w, CELLH / s)
        # "    (x: -1234.56, y: -1234.56, z: -1234.56)" is at most 4 + 42 cells
        line = (x0, y0 + LINE / s, 48 * PITCH / s, CELLH / s)
        return lab, line

    def read(self, bgr, origin=(0, 0)):
        """(x, y, z) from a capture holding the panel (bgr; origin = its top-left in the located frame), or None.
        Locates the panel first if needed."""
        if self.loc is None:
            self.loc = self.locate(bgr)
            if self.loc is None:
                return None
            origin = (0, 0)
        x0, y0, s = self.loc
        ox, oy = origin
        _, line = self.boxes()

        def crop(b, pad=0):
            """Canonical-scale ink mask of box b, widened by pad canonical px on every side (zeros off the edge)."""
            x, y, w, h = b
            p = pad / s
            xa, ya = int(round(x - ox - p)), int(round(y - oy - p))
            wa, ha = int(round(w + 2 * p)), int(round(h + 2 * p))
            c = bgr[max(ya, 0): ya + ha, max(xa, 0): xa + wa]
            m = ink_at(c, s)
            H, W = CELLH + 2 * pad, int(round(w * s)) + 2 * pad
            out = np.zeros((H, W), bool)
            y1, x1 = max(-ya, 0), max(-xa, 0)          # rows / columns cut off above / left of the capture
            hh, ww = min(H - y1, m.shape[0]), min(W - x1, m.shape[1])
            out[y1:y1 + hh, x1:x1 + ww] = m[:hh, :ww]
            return out
        ml = crop(line, 1)
        mt = None
        for dy in (1, 0, 2):                         # the line can sit a pixel off the label's grid
            mt = _COORD.search(self.read_line(ml[dy:dy + CELLH, 1:]).replace(" ", ""))
            if mt is not None:
                break
        if mt is None:
            # the strict "(x: ., y: ., z: .)" pattern is the check; after a few misses in a row the panel has moved
            # (or closed): look for it again on the next full capture
            self.misses += 1
            if self.misses >= self.RELOCATE_AFTER:
                self.loc = None
            return None
        self.misses = 0
        return tuple(float(v) for v in mt.groups())


class PanelFeed:
    """Per-frame position source for the worker: finds the panel in the game frame (bottom right), reads it, and
    holds back a reading that jumps further than the car can move until the next one confirms it (a misread digit
    must not teleport the guidance)."""
    LOCATE_EVERY = 2.0      # s between searches while the panel isn't found (a search costs ~0.1 s)
    MAX_SPEED = 120.0       # studs/s: faster than any car

    def __init__(self):
        self.sp = StatsPanel()
        self.t_try = -1e9
        self.last = None        # (t, (x, y, z)) last accepted reading
        self.cand = None        # a far reading waiting for confirmation
        self.t_seen = None      # when the panel was last read

    @staticmethod
    def region(frame):
        H, W = frame.shape[:2]
        return frame[H // 3:, W // 2:]

    def __call__(self, frame, t):
        q = self.region(frame)
        if self.sp.loc is None:
            if t - self.t_try < self.LOCATE_EVERY:
                return None
            self.t_try = t
            self.sp.loc = self.sp.locate(q)
            if self.sp.loc is None:
                return None
        r = self.sp.read(q)
        if r is None:
            return None
        self.t_seen = t
        if self.last is not None:
            t0, p0 = self.last
            d = float(np.hypot(r[0] - p0[0], r[2] - p0[2]))
            if d > self.MAX_SPEED * max(t - t0, 0.03) + 5.0:
                c = self.cand
                if c is None or float(np.hypot(r[0] - c[0], r[2] - c[2])) > 10.0:
                    self.cand = r
                    return None
        self.cand = None
        self.last = (t, r)
        return r

    def visible(self, t, within=1.0):
        return self.t_seen is not None and t - self.t_seen < within
