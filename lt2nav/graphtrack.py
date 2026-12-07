"""Track the camera on the maze's drivable surface graph, so the estimate can only move the way a car can.

The belief lives on 4-stud "surface nodes": clusters of the 2-stud nav-graph voxels a car can stand on. Two
nodes are linked only where the fine nav graph links them, so belief never leaks through a wall, up onto a
wall top, between stacked levels, or through a closed maze door.

Each frame:
  predict  - push the belief along graph edges: a forward-biased walk (the car drives roughly where the camera
             looks) mixed with an isotropic walk (reversing, looking sideways); the number of hops follows the
             car's possible travel distance since the last frame (uniform up to max speed + a bump at the
             current speed estimate).
  correct  - multiply by the layout-match likelihood of each node (the predicted top-down floor layout
             correlated with the floor map at the node's height) and, weakly, the network's position cells.
  track    - the reported position follows the belief peak among nodes reachable by road since the last frame,
             so it never teleports. Only when the evidence has clearly and persistently moved elsewhere does it
             switch, and that frame is flagged `relocalized` so the UI hides guidance instead of jumping.
"""
import math
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .bev import axes
from .bevmatch import LayoutMatcher, _wrap
from .camera import R_from_yaw_pitch
from .cells import load_cells, CELL, LEVEL_SPLIT_Y
from .voxel import X0, Z0, V
from .world import navgraph, ENTRANCE, CACHE

COARSE = 2   # fine voxels per surface-node side (2 x 2 studs = 4 studs)


class SurfaceGraph:
    def __init__(self):
        f = CACHE / "surface4.npz"
        if f.exists():
            z = np.load(f)
            self.pos, self.u, self.v, self.fine2node = z["pos"], z["u"], z["v"], z["fine2node"]
        else:
            self.pos, self.u, self.v, self.fine2node = self._build()
            CACHE.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, pos=self.pos, u=self.u, v=self.v, fine2node=self.fine2node)
        self.n = len(self.pos)
        d = self.pos[self.v] - self.pos[self.u]
        h = np.linalg.norm(d[:, [0, 2]], axis=1)
        self.dir = d[:, [0, 2]] / np.maximum(h, 1e-6)[:, None]   # unit xz direction of each directed edge
        self.hop = float(np.median(h))
        self.tree = cKDTree(np.c_[self.pos[:, 0], self.pos[:, 1] * 2.0, self.pos[:, 2]])

    @staticmethod
    def _build():
        g = navgraph("all")
        r, c, _ = g.edges
        n = len(g.coords)
        A = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
        _, lab = connected_components(A, directed=False)
        keep = lab == lab[g.nearest(*ENTRANCE)]
        co = g.coords
        blk = co[:, [0, 2]] // COARSE
        bkey = blk[:, 0] * 100000 + blk[:, 1]
        # supernodes: connected pieces of each 4x4-stud block, using only fine edges inside the block
        inb = keep[r] & keep[c] & (bkey[r] == bkey[c])
        B = sparse.coo_matrix((np.ones(inb.sum()), (r[inb], c[inb])), shape=(n, n))
        _, piece = connected_components(B, directed=False)
        piece = np.where(keep, piece, -1)
        uniq, fine2node = np.unique(piece, return_inverse=True)
        fine2node = fine2node.astype(np.int64)
        if uniq[0] == -1:
            fine2node -= 1                   # dropped (non-maze) fine nodes -> -1
        fine2node[~keep] = -1
        N = int(fine2node.max()) + 1
        from .voxel import world
        wx, wy, wz = world(co[:, 0].astype(float), co[:, 1].astype(float), co[:, 2].astype(float))
        wy = wy - V / 2
        m = fine2node >= 0
        cnt = np.bincount(fine2node[m], minlength=N)
        pos = np.stack([np.bincount(fine2node[m], weights=a[m], minlength=N) / cnt for a in (wx, wy, wz)], 1).astype(np.float32)
        # coarse edges wherever a fine edge crosses between two supernodes
        a, b = fine2node[r], fine2node[c]
        ok = (a >= 0) & (b >= 0) & (a != b)
        pairs = np.unique(np.stack([np.minimum(a[ok], b[ok]), np.maximum(a[ok], b[ok])], 1), axis=0)
        u = np.concatenate([pairs[:, 0], pairs[:, 1]])
        v = np.concatenate([pairs[:, 1], pairs[:, 0]])
        return pos, u.astype(np.int64), v.astype(np.int64), fine2node

    def nearest(self, p, k=1):
        p = np.asarray(p, float)
        d, i = self.tree.query([p[0], p[1] * 2.0, p[2]], k=k)
        return i, d

    def ball(self, p, r):
        p = np.asarray(p, float)
        return np.asarray(self.tree.query_ball_point([p[0], p[1] * 2.0, p[2]], r), dtype=np.int64)


class _Trans:
    """Sparse column-stochastic transition plus an optional 'stay' diagonal (b -> M @ b + stay * b)."""
    __slots__ = ("M", "stay")

    def __init__(self, M, stay):
        self.M, self.stay = M, stay

    def __matmul__(self, b):
        out = self.M @ b
        if self.stay is not None:
            out += self.stay * b
        return out


class GraphTracker:
    conf_pos, conf_t = None, None     # last confidently tracked node position and time
    far_reach, far_speed, far_hold = 40.0, 25.0, 2.0

    def __init__(self, matcher=None, graph=None, beta=0.035, cell_alpha=0.6, max_speed=70.0, kappa=3.0, iso=0.2,
                 eps=1e-4, switch_hold=3, fwd_eff=0.85, block_nodes=None, switch_time=1.0, novelty_scale=1.0,
                 novelty_floor=0.02, accel_margin=25.0, ll_cap=8.0, speed_trust=0.3):
        self.m = matcher or LayoutMatcher()
        self.g = graph or SurfaceGraph()
        self.beta, self.cell_alpha, self.max_speed, self.kappa, self.iso = beta, cell_alpha, max_speed, kappa, iso
        self.eps, self.switch_hold, self.fwd_eff = eps, switch_hold, fwd_eff
        self.switch_time, self.novelty_scale, self.novelty_floor = switch_time, novelty_scale, novelty_floor
        self.pending_t = 0.0
        self.accel_margin, self.ll_cap, self.speed_trust = accel_margin, ll_cap, speed_trust
        g, m = self.g, self.m
        # per node: match pixel, height band, position-cell index
        px = np.clip(((g.pos[:, 0] - X0) / 4.0).astype(int), 0, m.nx - 1)
        pz = np.clip(((g.pos[:, 2] - Z0) / 4.0).astype(int), 0, m.nz - 1)
        band = np.abs(g.pos[:, 1][:, None] - m.levels[None]).argmin(1)
        self.px, self.pz, self.band = px, pz, band
        self._groups = m.node_groups(band, px, pz)
        key, _ = load_cells()
        lut = {(int(a), int(b), int(c)): i for i, (a, b, c) in enumerate(key)}
        kx, kz = np.floor(g.pos[:, 0] / CELL).astype(int), np.floor(g.pos[:, 2] / CELL).astype(int)
        lv = (g.pos[:, 1] > LEVEL_SPLIT_Y).astype(int)
        self.cellidx = np.array([lut.get((a, b, c), -1) for a, b, c in zip(kx, kz, lv)], np.int64)
        # sparse transition structure: M[v, u] for edge u->v, data refilled each frame
        E = len(g.u)
        M0 = sparse.csr_matrix((np.arange(1, E + 1, dtype=np.float64), (g.v, g.u)), shape=(g.n, g.n))
        self._order = M0.data.astype(np.int64) - 1
        self._M = M0
        # edge attributes in the matrix's storage order, so a frame's transition is built without reordering
        self._u_o = g.u[self._order]
        self._dir_o = np.ascontiguousarray(g.dir[self._order])
        self._iso_w = None
        self.allowed = np.ones(g.n, bool)
        self.set_blocked(block_nodes)
        self.reset()

    # ------------------------------------------------------------------ setup
    def set_blocked(self, fine_nodes):
        """Close maze doors: fine nav-graph node ids that the car can't pass today."""
        self.allowed = np.ones(self.g.n, bool)
        if fine_nodes is not None and len(fine_nodes):
            sn = self.g.fine2node[np.asarray(fine_nodes)]
            self.allowed[sn[sn >= 0]] = False
        ok = self.allowed[self.g.u] & self.allowed[self.g.v]
        self._edge_ok = ok.astype(np.float64)
        self._edge_ok_o = self._edge_ok[self._order]
        w = self._edge_ok
        self._iso = self._transition(w)
        g = self.g
        self._adj = sparse.csr_matrix((ok.astype(np.float32), (g.v, g.u)), shape=(g.n, g.n)) + sparse.eye(g.n, dtype=np.float32, format="csr")

    def _transition(self, w):
        """Column-stochastic M (b_next = M @ b) from per-edge weights w (directed edges u->v)."""
        return self._transition_o(w[self._order])

    def _transition_o(self, w_o):
        """Same, from weights in the matrix's storage order. Dead-end nodes (no allowed edge) keep their mass."""
        g = self.g
        rs = np.bincount(self._u_o, weights=w_o, minlength=g.n)
        stay = (rs <= 0).astype(np.float64)
        M0 = self._M
        M = sparse.csr_matrix((w_o / np.maximum(rs[self._u_o], 1e-12), M0.indices, M0.indptr), shape=M0.shape,
                              copy=False)
        return _Trans(M, stay if stay.any() else None)

    def reset(self, prior=None):
        a = self.allowed.astype(np.float64)
        self.belief = a / a.sum() if prior is None else prior / prior.sum()
        self.t_last = None
        self.yaw = self.pitch = self.height = None
        self.pos = None
        self.floor = None
        self.node = None
        self.inside = 0.0
        self.confidence = 0.0
        self.n = 0
        self.speed = None
        self.fit = 1.0
        self.relocalized = False      # the tracked position switched to a different place this frame
        self.track = None             # surface node the reported position follows
        self.conf_pos = self.conf_t = None
        self.char = None              # last character position from the debug panel (set_fix)
        self.pending = 0
        self.lost = True
        self._last_band = None

    def entrance_prior(self, drive=700.0, share=0.8, radius=None):
        """Belief spread over everything within `drive` studs of driving from the surface entrance (the ramp down
        and the first part of the maze), for a car arriving from outside or a player who says they're there."""
        if getattr(self, "_ent_mask", None) is None or self._ent_drive != drive:
            start, _ = self.g.nearest(ENTRANCE)
            self._ent_mask = self._reach(int(start), int(drive / self.g.hop))
            self._ent_drive = drive
        idx = np.flatnonzero(self._ent_mask & self.allowed)
        p = np.full(self.g.n, (1 - share) / self.g.n) * self.allowed
        p[idx] += share / max(len(idx), 1)
        return p

    # ------------------------------------------------------------------ filter
    parked = False

    def _predict(self, b, dt):
        g = self.g
        L = self.max_speed * dt
        if self.speed is not None and self.confidence > 0.4:
            # a car can't go from crawling to full speed in one frame: bound travel by the speed it had plus what it
            # could gain, so a parked car's belief doesn't smear into neighbouring corridors
            L = min(L, (self.speed + self.accel_margin) * dt)
        step = g.hop * self.fwd_eff            # forward progress per hop of the biased walk
        K = int(np.ceil(1.2 * L / step)) + 1
        # travel distance this frame: uniform up to L, plus a bump at the current speed estimate. Split each distance
        # between the two neighbouring whole hop counts so the expected motion matches it (rounding to the nearest
        # hop made a parked car's estimate creep forward at ~a hop per frame).
        d = np.linspace(0.0, 1.2 * L, 64)
        wd = np.where(d <= L, 1.0, 0.0)
        wd /= wd.sum()
        if self.speed is not None and self.confidence > 0.4:
            e = self.speed * dt
            sp = max(0.15 * self.max_speed * dt, 0.5)
            bump = np.exp(-0.5 * ((d - e) / sp) ** 2)
            wd = (1 - self.speed_trust) * wd + self.speed_trust * bump / max(bump.sum(), 1e-12)
        q = d / step
        k0 = np.minimum(np.floor(q).astype(int), K)
        fr = q - k0
        pi = np.zeros(K + 2)
        np.add.at(pi, k0, wd * (1 - fr))
        np.add.at(pi, np.minimum(k0 + 1, K + 1), wd * fr)
        pi = pi[: K + 1] / pi[: K + 1].sum()
        # the forward-biased walk for this heading (rebuilt only when the heading or the open doors change)
        key = (float(self.yaw), self.kappa, id(self._edge_ok_o))
        if getattr(self, "_mf_key", None) != key:
            fwd, _ = axes(self.yaw)
            w = np.exp(self.kappa * (self._dir_o @ fwd - 1.0)) * self._edge_ok_o
            self._mf, self._mf_key = self._transition_o(w), key
        Mf = self._mf
        out = np.zeros_like(b)
        bf, bi = b.copy(), b.copy()
        for k in range(K + 1):
            if k:
                bf = Mf @ bf
                bi = self._iso @ bi
            out += pi[k] * ((1 - self.iso) * bf + self.iso * bi)
        return out

    def update(self, cell_prob, yaw, pitch, height, inside_prob, bev_logit, t, informative=True, weight=1.0):
        """informative=False (blank/loading/clipped frame): predict only, keep the last heading.
        weight scales this frame's evidence: consecutive frames are far from independent (a parked car sends the
        same picture 14 times a second), so the engine passes ~dt/0.15 s, and much less for unchanged frames."""
        dt = 0.15 if self.t_last is None else min(2.0, max(0.02, t - self.t_last))
        self.t_last = t
        if not informative:
            if self.n == 0:
                return None
            self.relocalized = False
            b = (self.belief if self.parked else self._predict(self.belief, dt)) * self.allowed
            self.belief = b / max(b.sum(), 1e-300)
            self._summarise(dt)
            return self.pose()
        self.inside = 0.7 * self.inside + 0.3 * inside_prob if self.n else inside_prob
        self.n += 1
        self.relocalized = False
        yaw0 = self.yaw
        if self.parked and self.speed is not None:
            self.speed = 0.0
        if getattr(self, "still", False) and self.speed is not None:
            self.speed *= 0.3          # an unchanging picture means a stopped car, whatever the track jitter says
        if self.yaw is None or abs(_wrap(yaw - self.yaw)) > math.radians(40):
            self.yaw = yaw
        else:
            self.yaw = _wrap(self.yaw + 0.6 * _wrap(yaw - self.yaw))
        if self.novelty_scale and self.speed is not None and yaw0 is not None:
            # Once locked on, a frame only counts as much as the viewpoint changed: a car crawling or parked sends the
            # same view over and over, and counting each copy lets small model biases outvote a correct track.
            nov = self.speed * dt / 3.0 + max(0.0, abs(_wrap(self.yaw - yaw0)) - 0.03) / 0.25   # deadband: heading noise
            weight = min(weight, float(np.clip(nov, self.novelty_floor, 1.0)))
        self.pitch = pitch if self.pitch is None else self.pitch + 0.5 * (pitch - self.pitch)
        self.height = height if self.height is None else self.height + 0.4 * (height - self.height)

        # parked (the engine knows no driving key has been held for a while): the car is where it was, so the belief
        # must not spread (spreading every frame made a parked car's estimate creep and its confidence decay)
        b = (self.belief if self.parked else self._predict(self.belief, dt)) * self.allowed
        b = b / max(b.sum(), 1e-300)
        a = self.allowed / self.allowed.sum()
        b = (1 - self.eps) * b + self.eps * a       # a sliver of "could be anywhere" keeps recovery possible
        # observation log-likelihood per node
        s = self.m.score_nodes(bev_logit, yaw, self._groups, self.g.n).astype(np.float64)
        ll = self.beta * s
        if self.cell_alpha > 0:
            cp = np.where(self.cellidx >= 0, cell_prob[np.maximum(self.cellidx, 0)] * len(cell_prob), 1e-3)
            ll = ll + self.cell_alpha * np.log(np.clip(cp, 1e-3, None))
        if self.ll_cap:
            # robust likelihood: one frame (a glitched heading, a wall filling the view) can't make any place more
            # than e^ll_cap times less likely than the best one
            fin = np.isfinite(ll)
            if fin.any():
                ll = np.where(fin, np.maximum(ll, ll[fin].max() - self.ll_cap), ll)
        ll = weight * ll
        ll = np.where(np.isfinite(ll) & self.allowed, ll, -np.inf)
        like = np.exp(ll - ll.max())
        self.fit = float((b * like).sum())
        post = b * like
        if not np.isfinite(post.sum()) or post.sum() <= 0:
            post = like * self.allowed + 1e-12
        self.belief = post / post.sum()
        self._summarise(dt)
        return self.pose()

    FIX_BACK = 12.0     # studs the third-person camera sits behind the character (the engine assumes the same)

    def set_fix(self, fix, yaw, pitch, height, t):
        """Exact character position (from Roblox's debug panel) instead of a map-matching update.

        fix = (x, y, z) of the character. Sets the camera pose the rest of the engine expects (FIX_BACK studs
        behind it along the camera heading, on the floor under the character) and keeps the belief on that spot,
        so map matching carries on from the right place if the panel goes away. Returns pose() or None when the
        character isn't over the maze's floor."""
        g = self.g
        cx, cy, cz = (float(v) for v in fix)
        dt = 0.15 if self.t_last is None else min(2.0, max(0.02, t - self.t_last))
        self.t_last = t
        # the floor under the character: the highest surface node close below it
        idx = g.ball((cx, cy - 4.0, cz), 8.0)
        if len(idx):
            p = g.pos[idx]
            dxz = np.hypot(p[:, 0] - cx, p[:, 2] - cz)
            ok = (dxz < 4.5) & (p[:, 1] <= cy - 0.5) & (p[:, 1] >= cy - 12.0)
            idx = idx[ok]
        if not len(idx):
            self.inside = 0.0           # not above the maze floor: outside (or somewhere the map doesn't cover)
            self.confidence = 0.0
            self.relocalized = False
            return None
        floor = float(g.pos[idx, 1].max())
        self.yaw = yaw if self.yaw is None else _wrap(self.yaw + 0.6 * _wrap(yaw - self.yaw))
        self.pitch = pitch if self.pitch is None else self.pitch + 0.5 * (pitch - self.pitch)
        self.height = height if self.height is None else self.height + 0.4 * (height - self.height)
        fwd, _ = axes(self.yaw)
        cam = np.array([cx - fwd[0] * self.FIX_BACK, floor + self.height, cz - fwd[1] * self.FIX_BACK])
        prev = None if self.char is None else self.char
        self.relocalized = self.pos is None or self.char is None or math.hypot(cx - prev[0], cz - prev[2]) > 30.0
        if prev is not None and not self.relocalized:
            v = math.hypot(cx - prev[0], cz - prev[2]) / dt
            self.speed = v if self.speed is None else 0.7 * self.speed + 0.3 * v
        else:
            self.speed = None
        self.char = (cx, cy, cz)
        # belief: a tight blob around the camera's spot, so a hand-over to map matching starts locked on
        near = g.ball((cam[0], floor, cam[2]), 10.0)
        if len(near):
            d2 = ((g.pos[near][:, [0, 2]] - cam[[0, 2]]) ** 2).sum(1)
            b = np.zeros(g.n)
            b[near] = np.exp(-0.5 * d2 / 9.0) * self.allowed[near]
            if b.sum() > 0:
                self.belief = b / b.sum()
                self.track = self.node = int(near[np.argmin(d2)])
                self.conf_pos, self.conf_t = g.pos[self.node].copy(), t
        self.pending = 0
        self.inside = 1.0
        self.n += 1
        self.confidence = 1.0
        self.lost = False
        self.fit = 1.0
        self.floor = floor
        self.pos = cam
        return self.pose()

    def _reach(self, node, hops):
        """Boolean mask of nodes within `hops` graph hops of `node`."""
        m = np.zeros(self.g.n, np.float32)
        m[node] = 1.0
        for _ in range(hops):
            m = (self._adj @ m > 0).astype(np.float32)
        return m > 0

    def _summarise(self, dt):
        g, b = self.g, self.belief
        top = int(np.argmax(b))
        top_mass = float(b[g.ball(g.pos[top], 24.0)].sum())
        self.relocalized = False
        if self.track is None:
            if top_mass > 0.5:
                self.track, self.relocalized = top, True
            else:
                self.track = top
        else:
            # follow the belief peak among places the car could have driven to since the last frame
            hops = int(np.ceil(self.max_speed * dt * 1.2 / g.hop)) + 1
            reach = self._reach(self.track, hops)
            local = int(np.argmax(np.where(reach, b, -1.0)))
            local_mass = float(b[g.ball(g.pos[local], 24.0)].sum())
            if np.linalg.norm(g.pos[top] - g.pos[local]) > 30 and local_mass < 0.05 and top_mass > 0.6:
                self.pending += 1          # the evidence has moved elsewhere; switch only if it stays there
            else:
                self.pending = 0
            self.pending_t = self.pending_t + dt if self.pending else 0.0
            # a switch to a place the car couldn't have reached since the last confident fix must persist longer:
            # where the network has seen little (the entrance ramp) a dropout otherwise relocks somewhere wrong
            hold = self.switch_time
            if self.pending and self.conf_pos is not None and self.t_last is not None:
                reach = self.far_reach + self.far_speed * max(0.0, self.t_last - self.conf_t)
                if np.linalg.norm((g.pos[top] - self.conf_pos)[[0, 2]]) > reach:
                    hold += self.far_hold
            if self.pending >= self.switch_hold and self.pending_t >= hold:
                self.track, self.relocalized, self.pending = top, True, 0
            else:
                self.track = local
        i = self.track
        near = g.ball(g.pos[i], 8.0)
        w = b[near]
        p = (g.pos[near] * w[:, None]).sum(0) / max(w.sum(), 1e-300) if w.sum() > 0 else g.pos[i]
        self.node = i
        self.confidence = float(b[g.ball(g.pos[i], 24.0)].sum())
        self.lost = self.confidence < 0.3
        if self.relocalized or self.confidence > 0.7:
            self.conf_pos, self.conf_t = g.pos[i].copy(), self.t_last
        self.floor = float(p[1])
        new = np.array([float(p[0]), self.floor + self.height, float(p[2])])
        if self.pos is not None and not self.relocalized:
            # hard cap: the reported position never moves faster than a car can drive
            step = (new - self.pos)[[0, 2]]
            lim = self.max_speed * dt * 1.1
            n = float(np.linalg.norm(step))
            if n > lim:
                new[[0, 2]] = self.pos[[0, 2]] + step * (lim / n)
        if self.pos is not None and self.confidence > 0.4 and not self.relocalized:
            fwd, _ = axes(self.yaw)
            step = (new - self.pos)[[0, 2]]
            v = float(np.clip((step @ fwd) / dt, 0, self.max_speed))
            self.speed = v if self.speed is None else 0.8 * self.speed + 0.2 * v
        if self.relocalized:
            self.speed = None
        self.pos = new
        self._last_band = None

    def modes(self, k=6, nms=20.0, min_frac=0.03):
        """Top-k separated belief peaks: (x, z, floor, weight); weight = belief mass within nms studs."""
        g = self.g
        b = self.belief.copy()
        total = b.sum()
        out = []
        for _ in range(k):
            i = int(np.argmax(b))
            idx = g.ball(g.pos[i], nms)
            w = float(b[idx].sum() / total)
            if w < min_frac and out:
                break
            out.append((float(g.pos[i, 0]), float(g.pos[i, 2]), float(g.pos[i, 1]), w))
            b[idx] = 0
        return out

    def pose(self):
        if self.pos is None:
            return None
        return R_from_yaw_pitch(self.yaw, self.pitch), self.pos.copy()
