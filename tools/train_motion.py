"""Learn how the driving keys move the car (forward speed and turn rate) from recorded live runs.

    .venv/bin/python tools/extract_meas.py logs/run5      # once per run: refined pose per frame + logged keys
    .venv/bin/python tools/train_motion.py                 # -> models/motion.npz + a comparison table

Pseudo ground truth: each confident stretch of a run is smoothed with a robust local-linear fit (+-0.5 s), giving
heading, turn rate and velocity; everything is resampled onto a 0.1 s grid with the key duty per step.

Three models predict (forward speed, turn rate) 0.1 s ahead from the current ones and the keys:
  hand      - MotionFilter's built-in rules with its default constants (gain 1, top speed 16, tau 0.3 / 0.8 s)
  hand-fit  - the same rules with gain / top speed / time constants fitted to the training runs
  learned   - a small MLP (2 x 32) on the current state and the key history (now, last 0.3 s, last 1 s)
They're compared by open-loop dead reckoning on held-out runs: start from a smoothed state, drive with only the
logged keys for 1 / 2 / 3 s, and measure how far the predicted position and heading end up from where the car went.
That is exactly what coasting through a tracking dropout does.
"""
import argparse, math, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DT = 0.1
CAM_LAG = 0.35
FEATS = ("s", "w", "thr", "steer", "thr3", "steer3", "thr10", "steer10")


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def heading(yaw, w):
    return yaw + np.clip(CAM_LAG * w, -0.8, 0.8)


def segments(M, min_len=3.0):
    """Index ranges of confident, continuous stretches."""
    t, x, z, conf, reloc = M[:, 0], M[:, 1], M[:, 2], M[:, 10], M[:, 11]
    good = np.isfinite(x) & (conf > 0.6) & (reloc < 0.5)
    segs, i, n = [], 0, len(M)
    while i < n:
        if not good[i]:
            i += 1
            continue
        j = i + 1
        while j < n and good[j] and t[j] - t[j - 1] < 0.4 and math.hypot(x[j] - x[j - 1], z[j] - z[j - 1]) < 12:
            j += 1
        if t[j - 1] - t[i] >= min_len:
            segs.append((i, j))
        i = j
    return segs


def smooth_segment(t, x, z, yaw, half=0.5):
    """Robust local-linear fit at each sample: position, heading and their rates."""
    yu = np.unwrap(yaw)
    out = np.zeros((len(t), 6))          # x, z, yaw, vx, vz, w
    for k in range(len(t)):
        m = np.abs(t - t[k]) <= half
        tt = t[m] - t[k]
        A = np.stack([np.ones_like(tt), tt], 1)
        res = []
        for v in (x[m], z[m], yu[m]):
            w = np.ones_like(tt)
            for _ in range(3):                                   # Huber-ish reweighting
                c, *_ = np.linalg.lstsq(A * w[:, None], v * w, rcond=None)
                r = np.abs(v - A @ c)
                s = max(np.median(r) * 1.5, 1e-3)
                w = np.sqrt(np.minimum(1.0, 2 * s / np.maximum(r, 1e-9)))
            res.append(c)
        out[k] = [res[0][0], res[1][0], res[2][0], res[0][1], res[1][1], res[2][1]]
    return out


def resample(t, S, thr, steer):
    """0.1 s grid: smoothed state interpolated, key duty averaged over each step."""
    g = np.arange(t[0] + 0.5, t[-1] - 0.5, DT)                  # trim the edges, where the fit is one-sided
    if len(g) < 12:
        return None
    St = np.stack([np.interp(g, t, S[:, c]) for c in range(6)], 1)
    k_thr = np.array([thr[(t > a - DT) & (t <= a)].mean() if np.any((t > a - DT) & (t <= a)) else np.nan for a in g])
    k_str = np.array([steer[(t > a - DT) & (t <= a)].mean() if np.any((t > a - DT) & (t <= a)) else np.nan for a in g])
    k_thr = np.nan_to_num(k_thr, nan=0.0); k_str = np.nan_to_num(k_str, nan=0.0)
    hd = heading(St[:, 2], St[:, 5])
    fwd = np.stack([-np.sin(hd), -np.cos(hd)], 1)
    s = (St[:, 3:5] * fwd).sum(1)
    return {"t": g, "x": St[:, 0], "z": St[:, 1], "yaw": St[:, 2], "w": St[:, 5], "s": s, "thr": k_thr, "steer": k_str}


def history(u, n):
    """Mean of u over the previous n steps (including the current one)."""
    c = np.concatenate([[0.0], np.cumsum(u)])
    i = np.arange(len(u))
    lo = np.maximum(i + 1 - n, 0)
    return (c[i + 1] - c[lo]) / (i + 1 - lo)


def features(seg):
    return np.stack([seg["s"], seg["w"], seg["thr"], seg["steer"], history(seg["thr"], 3), history(seg["steer"], 3),
                     history(seg["thr"], 10), history(seg["steer"], 10)], 1)


# ----------------------------------------------------------------------------------------------- models
class Hand:
    """MotionFilter._predict's rules, one 0.1 s step of (speed, turn rate)."""

    def __init__(self, gain=1.0, top=16.0, tau_w=0.3, tau_v=0.8, coast=1.5):
        self.p = np.array([gain, top, tau_w, tau_v, coast], float)

    def step(self, s, w, thr, steer, **_):
        gain, top, tau_w, tau_v, coast = self.p
        sf = np.clip(np.abs(s) / 8.0, 0, 1) * np.where(s >= -0.5, 1.0, -1.0)
        w_t = gain * steer * sf
        w2 = w + (1 - np.exp(-DT / tau_w)) * (w_t - w)
        s_t = np.where(np.abs(thr) > 0.02, top * thr, s * np.exp(-DT / coast))
        s2 = s + (1 - np.exp(-DT / tau_v)) * (s_t - s)
        return s2, w2

    def fit(self, data):
        from scipy.optimize import least_squares
        F, Y = data
        def r(p):
            self.p = p
            s2, w2 = self.step(F[:, 0], F[:, 1], F[:, 2], F[:, 3])
            return np.concatenate([(s2 - Y[:, 0]) / 3.0, (w2 - Y[:, 1]) / 0.15])
        lo = [-5.0, 2.0, 0.03, 0.05, 0.2]; hi = [5.0, 80.0, 3.0, 5.0, 20.0]   # gain sign free: D (steer > 0) turns right = yaw decreasing
        self.p = least_squares(r, self.p, bounds=(lo, hi), loss="soft_l1").x
        return self


MIRROR = np.array([1, -1, 1, -1, 1, -1, 1, -1], float)     # left/right mirror: w and every steer feature flip sign
S_LIM, W_LIM = (-25.0, 45.0), 2.5                           # outside what was ever recorded


def windows(segs, L=16):
    """Overlapping L-step sequences: start state (s, w), keys features per step, true (s, w) per step."""
    X0, K, Yseq = [], [], []
    for seg in segs:
        F = features(seg)
        Y = np.stack([seg["s"], seg["w"]], 1)
        for k in range(0, len(F) - L, 2):
            X0.append(Y[k]); K.append(F[k:k + L, 2:]); Yseq.append(Y[k + 1:k + L + 1])
    return np.array(X0), np.array(K), np.array(Yseq)


class Learned:
    """Small MLP: (state, key history) -> change in (speed, turn rate) over 0.1 s. NumPy forward pass."""

    def __init__(self, W=None):
        self.W = W

    def fit(self, train, val, epochs=400, seed=0):
        torch.manual_seed(seed)
        F, Y = train
        mu, sd = F.mean(0), F.std(0) + 1e-6
        D = Y - F[:, :2]
        dsd = D.std(0) + 1e-6
        net = torch.nn.Sequential(torch.nn.Linear(F.shape[1], 32), torch.nn.Tanh(), torch.nn.Linear(32, 32),
                                  torch.nn.Tanh(), torch.nn.Linear(32, 2))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        Xt = torch.tensor((F - mu) / sd, dtype=torch.float32); Yt = torch.tensor(D / dsd, dtype=torch.float32)
        Fv, Yv = val
        Xv = torch.tensor((Fv - mu) / sd, dtype=torch.float32); Yv_ = torch.tensor((Yv - Fv[:, :2]) / dsd, dtype=torch.float32)
        best, best_state = 1e9, None
        for ep in range(epochs):
            perm = torch.randperm(len(Xt))
            for b in range(0, len(Xt), 256):
                i = perm[b:b + 256]
                loss = torch.nn.functional.huber_loss(net(Xt[i]), Yt[i], delta=1.0)
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                v = float(torch.nn.functional.huber_loss(net(Xv), Yv_, delta=1.0))
            if v < best:
                best, best_state = v, {k: x.clone() for k, x in net.state_dict().items()}
        net.load_state_dict(best_state)
        sdict = {k: v.numpy() for k, v in net.state_dict().items()}
        self.W = {"mu": mu, "sd": sd, "dsd": dsd, "W0": sdict["0.weight"], "b0": sdict["0.bias"],
                  "W1": sdict["2.weight"], "b1": sdict["2.bias"], "W2": sdict["4.weight"], "b2": sdict["4.bias"]}
        return self

    def fit_rollout(self, train_segs, val_segs, L=16, epochs=300, seed=0):
        """Mirror-symmetric MLP trained through L-step (1.6 s) open-loop rollouts, so errors can't compound."""
        torch.manual_seed(seed)
        F = np.concatenate([features(s) for s in train_segs])
        sd = F.std(0) + 1e-6
        mu = F.mean(0) * (MIRROR > 0)                         # mirrored features stay centred on 0
        D = np.concatenate([np.diff(np.stack([s["s"], s["w"]], 1), axis=0) for s in train_segs])
        dsd = D.std(0) + 1e-6
        net = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(),
                                  torch.nn.Linear(32, 2))
        T = lambda a: torch.tensor(a, dtype=torch.float32)
        mu_t, sd_t, dsd_t, M = T(mu), T(sd), T(dsd), T(MIRROR)
        def f(x):                                             # x (..., 8) -> (ds, dw), exactly mirror-symmetric
            a, b = net((x - mu_t) / sd_t), net((x * M - mu_t) / sd_t)
            return torch.stack([(a[..., 0] + b[..., 0]) / 2, (a[..., 1] - b[..., 1]) / 2], -1) * dsd_t
        def roll(x0, K):
            st, out = x0, []
            for k in range(K.shape[1]):
                st = st + f(torch.cat([st, K[:, k]], -1))
                st = torch.stack([st[:, 0].clamp(*S_LIM), st[:, 1].clamp(-W_LIM, W_LIM)], -1)
                out.append(st)
            return torch.stack(out, 1)
        X0, K, Ys = [T(a) for a in windows(train_segs, L)]
        V0, VK, VY = [T(a) for a in windows(val_segs, L)]
        scale = T([3.0, 0.15])                                # studs/s and rad/s that count as "one unit" of error
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        best, best_state = 1e9, None
        for ep in range(epochs):
            perm = torch.randperm(len(X0))
            for b0 in range(0, len(X0), 128):
                i = perm[b0:b0 + 128]
                loss = torch.nn.functional.huber_loss(roll(X0[i], K[i]) / scale, Ys[i] / scale, delta=1.0)
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                v = float(torch.nn.functional.huber_loss(roll(V0, VK) / scale, VY / scale, delta=1.0))
            if v < best:
                best, best_state = v, {k: x.clone() for k, x in net.state_dict().items()}
        net.load_state_dict(best_state)
        sdict = {k: v.numpy() for k, v in net.state_dict().items()}
        self.W = {"mu": mu, "sd": sd, "dsd": dsd, "W0": sdict["0.weight"], "b0": sdict["0.bias"],
                  "W1": sdict["2.weight"], "b1": sdict["2.bias"], "W2": sdict["4.weight"], "b2": sdict["4.bias"],
                  "mirror": MIRROR, "s_lim": np.array(S_LIM), "w_lim": np.array(W_LIM)}
        return self

    def delta(self, F):
        W = self.W
        def g(x):
            h = np.tanh(((x - W["mu"]) / W["sd"]) @ W["W0"].T + W["b0"])
            h = np.tanh(h @ W["W1"].T + W["b1"])
            return h @ W["W2"].T + W["b2"]
        if "mirror" in W:
            a, b = g(F), g(F * W["mirror"])
            d = np.stack([(a[..., 0] + b[..., 0]) / 2, (a[..., 1] - b[..., 1]) / 2], -1)
        else:
            d = g(F)
        return d * W["dsd"]

    def step(self, s, w, thr, steer, thr3, steer3, thr10, steer10):
        F = np.stack(np.broadcast_arrays(s, w, thr, steer, thr3, steer3, thr10, steer10), -1).astype(float)
        d = self.delta(F)
        s2, w2 = s + d[..., 0], w + d[..., 1]
        if "s_lim" in self.W:
            s2, w2 = np.clip(s2, *self.W["s_lim"]), np.clip(w2, -self.W["w_lim"], self.W["w_lim"])
        return s2, w2


# ----------------------------------------------------------------------------------------------- evaluation
def rollout_errors(model, segs, horizons=(1.0, 2.0, 3.0)):
    """Open-loop dead reckoning from every 0.5 s along each segment: position / heading error at each horizon."""
    errs = {h: ([], []) for h in horizons}
    H = int(round(max(horizons) / DT))
    for seg in segs:
        n = len(seg["t"])
        thr, steer = seg["thr"], seg["steer"]
        for k0 in range(0, n - H, 5):
            if np.abs(seg["s"][k0]) < 0.5 and np.all(np.abs(thr[k0:k0 + H]) < 0.02):
                continue                                         # standing still: nothing to predict
            s, w = seg["s"][k0], seg["w"][k0]
            yaw, x, z = seg["yaw"][k0], seg["x"][k0], seg["z"][k0]
            for k in range(k0, k0 + H):
                f = dict(thr=thr[k + 1], steer=steer[k + 1], thr3=history(thr[:k + 2], 3)[-1],
                         steer3=history(steer[:k + 2], 3)[-1], thr10=history(thr[:k + 2], 10)[-1],
                         steer10=history(steer[:k + 2], 10)[-1])
                s2, w2 = model.step(np.array(s), np.array(w), **f)
                s2, w2 = float(s2), float(w2)
                yaw2 = yaw + 0.5 * (w + w2) * DT
                hd = heading(0.5 * (yaw + yaw2), 0.5 * (w + w2))
                v = 0.5 * (s + s2)
                x, z = x - math.sin(hd) * v * DT, z - math.cos(hd) * v * DT
                s, w, yaw = s2, w2, yaw2
                h = round((k + 1 - k0) * DT, 1)
                if h in errs:
                    errs[h][0].append(math.hypot(x - seg["x"][k + 1], z - seg["z"][k + 1]))
                    errs[h][1].append(abs(math.degrees(wrap(yaw - seg["yaw"][k + 1]))))
    return {h: (np.median(a), np.percentile(a, 90), np.median(b), np.percentile(b, 90), len(a)) for h, (a, b) in errs.items()}


def load_run(run):
    M = np.load(Path(run) / "_meas.npz")["M"]
    segs = []
    for i, j in segments(M):
        S = smooth_segment(M[i:j, 0], M[i:j, 1], M[i:j, 2], M[i:j, 3])
        r = resample(M[i:j, 0], S, M[i:j, 8], M[i:j, 9])
        if r is not None:
            segs.append(r)
    return segs


def pairs(segs):
    F = np.concatenate([features(s)[:-1] for s in segs])
    Y = np.concatenate([np.stack([s["s"][1:], s["w"][1:]], 1) for s in segs])
    return F, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["run5", "run6", "run8a"])
    ap.add_argument("--val", nargs="+", default=["run7_oneeuro", "run8b"])
    ap.add_argument("--test", nargs="+", default=["run9", "run10"])
    ap.add_argument("--out", default="models/motion.npz")
    a = ap.parse_args()
    data = {r: load_run(f"logs/{r}") for r in sorted(set(a.train + a.val + a.test))}
    for r, segs in data.items():
        print(f"{r}: {len(segs)} confident stretches, {sum(len(s['t']) for s in segs) * DT:.0f} s")
    tr = pairs([s for r in a.train for s in data[r]]); va = pairs([s for r in a.val for s in data[r]])
    print(f"train {len(tr[0])} steps, val {len(va[0])} steps")
    trs = [s for r in a.train for s in data[r]]; vas = [s for r in a.val for s in data[r]]
    models = {"hand": Hand(), "hand-fit": Hand().fit(tr), "learned": Learned().fit_rollout(trs, vas)}
    print("hand-fit constants: gain %.2f  top %.1f  tau_w %.2f  tau_v %.2f  coast %.2f" % tuple(models["hand-fit"].p))
    for r in a.test:
        print(f"\n== held-out {r}: dead-reckoning error (position studs median/p90, heading deg median/p90)")
        for name, m in models.items():
            e = rollout_errors(m, data[r])
            print(f"  {name:9s}" + "".join(f"   {h:.0f}s: {p:5.1f}/{p9:5.1f} st {y:4.1f}/{y9:5.1f} deg" for h, (p, p9, y, y9, n) in e.items()) + f"   (n={e[1.0][4]})")
    print("\nprobe (full throttle 2 s from rest): turn rate / speed at 2 s")
    for st in (1.0, 0.0, -1.0):
        for name in ("hand-fit", "learned"):
            m, s_, w_ = models[name], np.array(0.0), np.array(0.0)
            for _ in range(20):
                s_, w_ = m.step(s_, w_, thr=1.0, steer=st, thr3=1.0, steer3=st, thr10=1.0, steer10=st)
            print(f"  steer {st:+.0f} {name:9s}: turn {float(w_):+.2f} rad/s  speed {float(s_):5.1f}")
    np.savez(a.out, **models["learned"].W, feats=np.array(FEATS), dt=DT)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()
