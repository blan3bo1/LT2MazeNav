"""Read the player's exact position from Roblox's own debug stats panel (Shift+F3, "Streaming" page).

The panel prints "Player Replication Focus:" followed by "(x: 192.94, y: 4.50, z: 55.93)": the character's world
position, two decimals. It is drawn in a fixed-width font, white on a dark box anchored to the bottom right of the
game window, so reading it is a matter of cutting the line into character cells and matching each against a stored
glyph. No OCR library, a fraction of a millisecond per frame.

Everything is done at a canonical scale (16 px character advance, 34 px line pitch: macOS Retina); a capture at
another scale is resampled first. The text size depends on the display (Windows display scaling of 100/125/150/175 %,
Retina or not), so the scale is measured from the picture: in a fixed-width font the text repeats every character
advance, which shows as peaks in its horizontal autocorrelation. The label is then found by template correlation at
that scale, after which only the coordinate line is read. Characters are matched with blurred, normalised templates
(Windows and macOS anti-alias the same font a little differently), each cell re-aligned by a pixel or two, against
only the characters the coordinate line can hold; the strict "(x: .., y: .., z: ..)" pattern is the check.
"""
import re
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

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


def char_advance(bgr, lo=5.0, hi=30.0):
    """Character advance (capture px) of the debug stats text in bgr, measured from the horizontal autocorrelation
    of its ink (white strokes next to the panel's darkened box), or None when there's no such text."""
    b = np.asarray(bgr)
    mx = b.max(2)
    dark = ndi.uniform_filter((mx < 120).astype(np.float32), 9) > 0.4      # the panel's darkened box
    m = ((b.min(2) > INK) & dark).astype(np.float32)
    m = m[m.sum(1) > 3]
    if m.shape[0] < 4 or m.sum() < 200:
        return None
    n = 224
    F = np.fft.rfft(m, n=2 * m.shape[1], axis=1)
    A = np.fft.irfft(F * np.conj(F), axis=1)[:, :n].sum(0)
    A = A / max(A[0], 1e-6)
    lags = np.arange(n)

    def score(adv, kmax):
        d = adv * np.arange(1, kmax + 1)
        d = d[d < n - 1]
        if len(d) < 2:
            return -1.0
        # peaks at whole advances, troughs half way between
        return float(np.interp(d, lags, A).mean() - np.interp(d - adv / 2, lags, A).mean())
    cand = [(score(a, 5), float(a)) for a in np.arange(lo, hi + 1e-6, 0.05)]
    best = max(c[0] for c in cand)
    if best < 0.04:
        return None
    # a multiple of the advance scores about as well (every 2nd / 3rd peak): take the smallest that nearly ties
    adv = next(a for v, a in cand if v >= 0.8 * best)
    # then pin it down with every peak out to n px (the error shrinks with the number of advances)
    fine = np.arange(adv - 0.15, adv + 0.15 + 1e-6, 0.005)
    return float(fine[int(np.argmax([score(a, 40) for a in fine]))])


ALLOWED = "0123456789.-,:()xyz"     # what the coordinate line can hold
BLUR = 1.3                          # canonical px: template / cell blur before comparing


def _norm(a):
    """Zero-mean, unit-norm cells over the last two axes."""
    a = a - a.mean((-2, -1), keepdims=True)
    n = np.sqrt((a * a).sum((-2, -1), keepdims=True))
    return a / np.maximum(n, 1e-6)


class StatsPanel:
    RELOCATE_AFTER = 3
    MIN_MATCH = 0.75                # mean template fit of an accepted line
    PAGE_NCC = 0.42                 # header dashes "----- " correlation for "a stats page is showing"

    def __init__(self, font=FONT):
        z = np.load(font)
        self.chars = str(z["chars"])
        self.glyphs = z["glyphs"].astype(np.float32)          # (n, CELLH, PITCH) 0/1
        self.label = z["label"].astype(np.float32)            # (CELLH, len(LABEL) * PITCH)
        self.loc = None                                       # (x0, y0, scale): label cell origin in the capture
        self.misses = 0
        self.dy = None                                        # the coordinate line's row offset last read at
        self.idx = [self.chars.index(c) for c in ALLOWED if c in self.chars]
        self.rchars = [self.chars[i] for i in self.idx]
        self.G = _norm(ndi.gaussian_filter(self.glyphs[self.idx], (0, BLUR, BLUR))).reshape(len(self.idx), -1)

    # ---------------------------------------------------------------- locating
    FALLBACK_SCALES = (2.0, 1.0, 1.6, 4 / 3, 8 / 7)

    def scales_for(self, bgr, fallback=True):
        """Scales to try: the one measured from the text first, then the usual ones (8 px advance: 100 % Windows /
        non-Retina Mac; 16 px: Retina / 200 %; 10, 12, 14 px: 125, 150, 175 % Windows display scaling). With a
        measured scale only the two commonest back it up (each try costs ~0.1 s, more on a 4K screen); with no
        stats text found, all of them only if fallback."""
        adv = char_advance(bgr)
        if adv is None:
            return self.FALLBACK_SCALES if fallback else ()
        first = PITCH / adv
        return (first,) + tuple(f for f in self.FALLBACK_SCALES[:2] if abs(f / first - 1) > 0.02)

    def locate(self, bgr, scales=None, template=None, accept=0.75, need=0.5, refine=True):
        """Find the label in a capture of (part of) the game window. scale = canonical px per capture px; the
        scales are tried in turn until one matches clearly. Returns (x0, y0, scale) in capture pixels, or None."""
        from scipy.signal import fftconvolve
        if scales is None:
            scales = self.scales_for(bgr)
        if not len(scales):
            self._last_score = -1.0
            return None
        g = np.asarray(bgr).min(2)
        if template is None:
            return self._locate_label(g, scales, accept=0.8 if accept == 0.75 else accept,
                                      need=0.55 if need == 0.5 else need, refine=refine)
        if isinstance(template, str):          # "ncc": the header dashes, grey correlation
            return self._locate_label(g, scales, accept=accept, need=need, refine=False, template=self._dash)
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
        self._last_score = -1.0 if best is None else best[0]
        if best is None or best[0] < need:
            return None
        return best[1], best[2], best[3]

    def _label_template(self, s, T=None):
        """The label (or template T) as a grey template at capture scale s (canonical px per capture px), zero
        mean."""
        T = self.label if T is None else T
        if abs(s - 1.0) >= 1e-3:
            from .imgops import resize_area
            h0, w0 = T.shape
            T = resize_area((T * 255).astype(np.uint8), max(1, round(w0 / s)), max(1, round(h0 / s))).astype(np.float32)
        T = ndi.gaussian_filter(T.astype(np.float32), 0.6)
        return T - T.mean()

    def _ncc(self, g, T):
        """Normalised cross-correlation of zero-mean template T over grey image g ('valid' positions)."""
        from scipy.signal import fftconvolve
        h, w = T.shape
        num = fftconvolve(g, T[::-1, ::-1], mode="valid")
        c1 = np.pad(g.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        c2 = np.pad((g * g).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        s1 = c1[h:, w:] - c1[:-h, w:] - c1[h:, :-w] + c1[:-h, :-w]
        s2 = c2[h:, w:] - c2[:-h, w:] - c2[h:, :-w] + c2[:-h, :-w]
        var = np.maximum(s2 - s1 * s1 / (h * w), 30.0 ** 2 * h * w)      # flat areas: no text, no score
        return num / (np.sqrt(var) * np.sqrt((T * T).sum()) + 1e-6)

    def _locate_label(self, g, scales, accept, need, refine, template=None):
        g = ndi.gaussian_filter(g.astype(np.float32), 0.6)
        best = None
        for s in scales:
            T = self._label_template(s, template)
            if g.shape[0] < T.shape[0] or g.shape[1] < T.shape[1]:
                continue
            sc = self._ncc(g, T)
            y, x = divmod(int(np.argmax(sc)), sc.shape[1])
            if best is None or sc[y, x] > best[0]:
                best = (float(sc[y, x]), float(x), float(y), s)
            if best[0] > accept:
                break
        self._last_score = -1.0 if best is None else best[0]
        if best is None or best[0] < need:
            return None
        sc0, x, y, s0 = best
        if refine and template is None:
            # the scale is never exact: nudge it around the found label (a small crop, cheap)
            w0, h0 = self.label.shape[1] / s0, self.label.shape[0] / s0
            xa, ya = max(int(x - 0.04 * w0) - 4, 0), max(int(y) - 4, 0)
            crop = g[ya:ya + int(h0) + 8, xa:xa + int(w0 * 1.08) + 8]
            for f in np.arange(0.97, 1.0301, 0.0025):
                T = self._label_template(s0 * f)
                if crop.shape[0] < T.shape[0] or crop.shape[1] < T.shape[1]:
                    continue
                c = self._ncc(crop, T)
                yy, xx = divmod(int(np.argmax(c)), c.shape[1])
                if c[yy, xx] > sc0:
                    sc0, x, y, s1 = float(c[yy, xx]), float(xa + xx), float(ya + yy), s0 * f
                    best = (sc0, x, y, s1)
            x, y, s0 = best[1], best[2], best[3]
            self._last_score = sc0
        return x, y, s0

    def any_page(self, bgr):
        """Is some page of the debug stats showing? Every page has "----- Title -----" header lines. Looks for a
        header's "----- " (dashes then a gap) at the scale the coordinates were last read at, or the usual ones."""
        if getattr(self, "_dash", None) is None:
            d = self.glyphs[self.chars.index("-")]
            self._dash = np.concatenate([d] * 5 + [np.zeros_like(d)], 1)
        if self.loc:
            scales = (self.loc[2],)
        else:
            adv = char_advance(bgr)
            scales = (PITCH / adv,) if adv else (2.0, 1.0)
        return any(self.locate(bgr, scales=(s,), template="ncc", accept=self.PAGE_NCC, need=self.PAGE_NCC)
                   is not None for s in scales)

    # ---------------------------------------------------------------- reading
    def read_line(self, m, x_first, n=48):
        """Text and mean fit of a canonical-scale grey line (CELLH rows, 0..1 ink) whose first cell starts at column
        x_first. Each cell may sit a couple of pixels off the grid (the scale is never exact); the offset carries on
        to the next cell."""
        Hm, Wm = m.shape
        mb = ndi.gaussian_filter(m, BLUR)
        # every window position at once: (Wm - PITCH + 1, CELLH * PITCH) -> fit with every glyph
        win = np.lib.stride_tricks.sliding_window_view(mb, (Hm, PITCH))[0]
        sc = _norm(win).reshape(win.shape[0], -1) @ self.G.T
        bj = sc.argmax(1)
        bv = sc[np.arange(len(bj)), bj]
        out, fits, off = [], [], 0
        for k in range(n):
            x = x_first + k * PITCH + off
            if x + PITCH > Wm or x < 0:
                break
            if (m[:, x + 3:x + PITCH - 3] > 0.5).sum() < 5:
                out.append(" ")
                continue
            xs = [xx for xx in range(x - 2, x + 3) if 0 <= xx < len(bv)]
            xb = max(xs, key=lambda xx: bv[xx])
            out.append(self.rchars[bj[xb]])
            fits.append(float(bv[xb]))
            if bv[xb] > 0.6:
                off += int(np.clip(xb - x, -1, 1))
        return "".join(out), (float(np.mean(fits)) if fits else 0.0)

    def grey(self, bgr, box, s, pad, origin=(0, 0)):
        """Canonical-scale grey (0..1, ink = 1) of capture box b, padded by pad canonical px on every side."""
        x, y, w, h = box
        x, y = x - origin[0], y - origin[1]
        p = pad / s
        xa, ya = int(np.floor(x - p)) - 1, int(np.floor(y - p)) - 1
        xb, yb = int(np.ceil(x + w + p)) + 2, int(np.ceil(y + h + p)) + 2
        b = np.asarray(bgr)
        x0c, y0c = max(xa, 0), max(ya, 0)
        g = b[y0c:max(yb, 0), x0c:max(xb, 0)].min(2).astype(np.float32)
        H, W = CELLH + 2 * pad, int(round(w * s)) + 2 * pad
        if g.shape[0] < 2 or g.shape[1] < 2:
            return np.zeros((H, W), np.float32)
        if s < 1:
            g = ndi.uniform_filter(g, max(2, int(round(1 / s))))      # shrinking: average, don't skip pixels
        u = (np.arange(W) + 0.5) / s - 0.5 + (x - p) - x0c
        v = (np.arange(H) + 0.5) / s - 0.5 + (y - p) - y0c
        out = ndi.map_coordinates(g, np.meshgrid(v, u, indexing="ij"), order=1, mode="constant", cval=0.0)
        bg = np.percentile(out, 30)
        return np.clip((out - bg) / max(float(out.max()) - bg, 40.0), 0, 1)

    def read(self, bgr, origin=(0, 0), relocate=True):
        """(x, y, z) from a capture holding the panel (bgr; origin = its top-left in the located frame), or None.
        Locates the panel first if needed; relocate: on a miss, look for it again nearby once."""
        if self.loc is None:
            self.loc = self.locate(bgr)
            self.dy = None
            if self.loc is None:
                return None
            origin = (0, 0)
        x0, y0, s = self.loc
        _, line = self.boxes()
        pad = 4
        m = self.grey(bgr, line, s, pad, origin)
        # the line can sit a few pixels off the label's line pitch (rounding at other text sizes): try rows around
        # it, starting with the one that worked last time
        rows = list(range(0, 2 * pad + 1))
        if self.dy is not None:
            rows = [self.dy] + [r for r in (self.dy - 1, self.dy + 1, self.dy - 2, self.dy + 2) if 0 <= r <= 2 * pad]
        best = None
        for dy in rows:
            t, fit = self.read_line(m[dy:dy + CELLH], pad)
            mt = _COORD.search(t.replace(" ", ""))
            if mt is not None and fit >= self.MIN_MATCH and (best is None or fit > best[0]):
                best = (fit, dy, mt)
                if self.dy is not None and dy == self.dy and fit > 0.9:
                    break                            # same row as last time and a clear fit: done
        if best is None and self.dy is not None:
            self.dy = None                           # look at every row next time
        if best is None:
            # Before giving up: the panel may have shifted a little (camera/UI scale change).
            # Try a local re-locate around the old position, then a full locate.
            self.misses += 1
            rel = self._relocate_near(bgr, origin) if relocate else None
            if rel is not None:
                self.loc = rel
                self.misses -= 1                               # the retry counts this miss again
                r = self.read(bgr, origin, relocate=False)     # one retry: the label may be there but not the numbers
                if r is not None:
                    self.misses = 0
                return r
            if self.misses >= self.RELOCATE_AFTER:
                self.loc = None
            return None
        self.misses = 0
        self.dy = best[1]
        return tuple(float(v) for v in best[2].groups())

    def _relocate_near(self, bgr, origin=(0, 0)):
        """Re-find the label near the last known location (cheaper and more stable during camera moves)."""
        if self.loc is None:
            return None
        x0, y0, s = self.loc
        b = np.asarray(bgr)
        H, W = b.shape[:2]
        # search a window around the previous label position
        pad_x = int(40 / s) + 30
        pad_y = int(60 / s) + 30
        xa = max(0, int(x0 - origin[0] - pad_x))
        ya = max(0, int(y0 - origin[1] - pad_y))
        xb = min(W, int(x0 - origin[0] + len(LABEL) * PITCH / s + pad_x))
        yb = min(H, int(y0 - origin[1] + LINE / s + CELLH / s + pad_y))
        crop = b[ya:yb, xa:xb]
        if crop.shape[0] < CELLH / max(s, 0.1) + 4 or crop.shape[1] < len(LABEL) * PITCH / max(s, 0.1) + 4:
            return None
        # try the known scale first, then neighbours (camera/zoom changes can alter scale slightly)
        scales = (s, s * 1.01, s * 0.99, s * 1.02, s * 0.98)
        loc = self.locate(crop, scales=scales, accept=0.7, need=0.45, refine=True)
        if loc is None:
            return None
        lx, ly, ls = loc
        return (lx + xa + origin[0], ly + ya + origin[1], ls)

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
        self.n_try = 0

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
            # no stats text measured: the panel is closed (cheap check); still try every usual scale now and then
            self.n_try += 1
            self.sp.loc = self.sp.locate(q, scales=self.sp.scales_for(q, fallback=self.n_try % 5 == 1))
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
