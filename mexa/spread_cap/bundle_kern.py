"""Bundle moves of Phase 2: a bundle of a big-big pair (two large services with traffic between them) moves as a whole,
interleaved with the service exchanges in the master under a gain-rate time-share rule.

echx_kern.EchoX is subclassed; the traffic recipes are m_ref's tmatch variant.

A bundle of the big-big pair (s, t) is a (a containers of s, b containers of t) with a/d_s ~ b/d_t (shapes: all a, b >= 1
with a + b <= bd_rtot whose relative mismatch |a/d_s - b/d_t| / max(a/d_s, b/d_t) <= bd_tol, at most bd_shapes of them,
smallest first; if none qualifies, the single best-matched shape). A bundle move takes one bundle off a host p that
holds at least (a, b) and puts it on a host q; if q lacks room, a set of at most bd_rset resident items of q
(item = k <= 3 containers of one service u not in {s, t}) moves from q to p in exchange (the "matching set").
A is a sum of per-machine values, so the move's gain is L(p) + R(q) + (resident terms):
  L(p) = v_p(x_p - B) - v_p(x_p),  R(q) = v_q(x_q + B) - v_q(x_q)    (B = the bundle)
computed for every candidate host at once from the dense mirror MR.X (pair term w_st min(.,.) and the partner terms of
s and t), exactly as half_gain does for a unit swap. The pair term moves with the bundle, so the big-big value is kept
and the partner (big-other, big-third-party) terms decide.
One bundle try (EchoB.bundle_try):
  1. draw a big-big pair (s, t) by its partner loss (sum of the sampler's loss weights of the other pairs of s and t),
     times bd_decay ** (consecutive no-gain tries), excluding pairs tried less than bd_cool s ago; skip it (counted as
     low_a) if its realised share a_st < bd_amin (no bundle value worth preserving);
  2. P = unlocked hosts with >= (a, b); Q = unlocked, compatible hosts of the partners of s and t; L over P and R over Q
     per shape; candidate (p, q) = i-th best p with i-th best q (sorted matching, as Echo's sweep), pooled over the
     shapes, tried in decreasing L + R while L + R > eps (at most bd_pairs attempts, bd_apply commits, each machine
     used once per try);
  3. matching set: if q has room for B (both resources) none; else the best-valued combination (sum of exact
     per-item value changes on q after B arrives and on p after B leaves; interactions between items ignored) of at
     most bd_rset items with distinct services among q's bd_ritems best items, whose request lies in the window
     [B - room_q, B + room_p] (both resources); none fits -> next candidate;
  4. commit: State.add of every change, exact re-score of p and q (starrf_mip.loc_value), vent_kern.exact_ok on both
     (core.check order, tolerance 0); kept only if the exact gain > eps and both pass, otherwise undone. Mirror updated.
Scheduling (EchoB.slice): deficit scheduling on exponentially decayed (bd_tau) time; after bd_warm s of bundle tries,
phi = r_b^k / (r_b^k + r_sw^k) (k = bd_kappa) on decayed committed gain per second, clipped to [bd_min, bd_max].
"""
import math, time
from itertools import combinations
import numpy as np

from starrf_mip import loc_value
from vent_kern import exact_ok
from echx_kern import EchoX
import m_ref

BDDEF = dict(bd_share=0.1, bd_adaptive=1, bd_kappa=4.0, bd_min=0.02, bd_max=0.9, bd_tau=2.0, bd_warm=0.3,
             bd_amin=0.3, bd_rtot=4, bd_tol=0.5, bd_shapes=3, bd_pairs=8, bd_apply=4, bd_rset=3, bd_ritems=24,
             bd_cool=1.0, bd_cool_low=5.0, bd_decay=0.5, bd_zmax=6, bd_nbmax=64, bd_probe=1)

_COMB = {}


def big_mask(I):
    maxcap = I.cap.max(axis=0)
    return ((I.d[:, None] * I.req) > maxcap[None, :]).any(axis=1)


def shapes_for(ds, dt, rtot, tol, nmax):
    """Bundle shapes (a, b): a/ds ~ b/dt, smallest first."""
    cand = []
    for a in range(1, rtot):
        for b in range(1, rtot - a + 1):
            fa, fb = a / ds, b / dt
            mis = abs(fa - fb) / max(fa, fb)
            cand.append((mis, a + b, a, b))
    ok = sorted((n, mis, a, b) for mis, n, a, b in cand if mis <= tol)
    if not ok:
        mis, n, a, b = min(cand)
        return [(a, b)]
    return [(a, b) for n, mis, a, b in ok[:nmax]]


def unit_delta(I, loc, u, dc):
    """Value change of one machine with assignment dict loc when service u changes by dc containers."""
    adj = I.adj[u]
    if not adj:
        return 0.0
    d = I.d
    cu = loc.get(u, 0)
    du = float(d[u])
    f0 = cu / du
    f1 = (cu + dc) / du
    g = 0.0
    if len(adj) < len(loc):
        for v, w in adj.items():
            c = loc.get(v)
            if c:
                fv = c / d[v]
                g += w * ((f1 if f1 < fv else fv) - (f0 if f0 < fv else fv))
    else:
        for v, c in loc.items():
            if v == u:
                continue
            w = adj.get(v)
            if w:
                fv = c / d[v]
                g += w * ((f1 if f1 < fv else fv) - (f0 if f0 < fv else fv))
    return g


def bundle_delta(I, MR, s, t, da, db, M):
    """Value change on each machine of M (array) when s changes by da and t by db (the pair term and the partner
    terms of s and t; residents frozen). Counts are read from the mirror."""
    rs, rt = MR.row[s], MR.row[t]
    xs = MR.X[rs, M].astype(np.float64)
    xt = MR.X[rt, M].astype(np.float64)
    ds, dt = float(I.d[s]), float(I.d[t])
    fs0, fs1 = xs / ds, (xs + da) / ds
    ft0, ft1 = xt / dt, (xt + db) / dt
    g = np.zeros(len(M))
    wst = I.adj[s].get(t, 0.0)
    if wst:
        g += wst * (np.minimum(fs1, ft1) - np.minimum(fs0, ft0))
    for u, f0, f1, other in ((s, fs0, fs1, t), (t, ft0, ft1, s)):
        nb = MR.nb.get(int(u))
        if nb is None:
            continue
        ts, rows, w, dd = nb
        keep = ts != other
        if not keep.all():
            rows, w, dd = rows[keep], w[keep], dd[keep]
        if len(rows) == 0:
            continue
        F = MR.X[np.ix_(rows, M)] / dd[:, None]
        g += w @ (np.minimum(f1[None, :], F) - np.minimum(f0[None, :], F))
    return g


def _combos(n, k):
    key = (n, k)
    if key not in _COMB:
        _COMB[key] = np.array(list(combinations(range(n), k)), dtype=np.int64).reshape(-1, k)
    return _COMB[key]


class EchoB(EchoX):
    LAST = None
    traffic_recipes = m_ref._traffic_recipes_var  # R*'s recipes (tmatch option), identical RNG use

    def __init__(self, I, st, o, rng):
        super().__init__(I, st, o, rng)
        for kk, v in BDDEF.items():
            o.setdefault(kk, v)
        self.bd_on = float(o['bd_share']) > 0
        self.big = big_mask(I)
        # own generator derived from (not drawn from) Echo's rng: the random stream of the exchanges is left untouched
        self.bd_rng = np.random.default_rng(int(rng.bit_generator.state['state']['state']) % (1 << 62) + 7919)
        self.bd_cdf = None
        self.block_until = 0.0
        self.phi = float(o['bd_share'])
        self.acc = dict(g_bd=0.0, t_bd=0.0, g_sw=0.0, t_sw=0.0)
        self.bd = dict(tries=0, tries_gain=0, applied=0, low_a=0, no_cand=0, attempts=0, no_fit=0, rej_value=0,
                       rej_cap=0, res_cost=0, gain=0.0, time=0.0, moved=0, moved_bundle=0, moved_res=0, with_res=0, no_pair=0,
                       pred_gain=0.0, sw_n=0, sw_gain=0.0, sw_time=0.0, phi_traj=[], shape_hist={})
        self._last_phi_t = -1e9
        EchoB.LAST = self

    # ------------------------------------------------------------ pair weights (refreshed with the sampler, every 2 s)
    def sync(self, sampler):
        super().sync(sampler)
        if not (self.bd_on and self.ts is not None and self.ts.p is not None):
            return
        I = self.I
        ea, eb = self.ts.ea, self.ts.eb
        if not hasattr(self, 'bd_idx'):
            self.bd_idx = np.nonzero(self.big[ea] & self.big[eb])[0]
            self.cool_until = np.zeros(len(self.bd_idx))
            self.zeros = np.zeros(len(self.bd_idx))
            o = self.o
            self.shapes = [shapes_for(float(I.d[ea[e]]), float(I.d[eb[e]]), int(o['bd_rtot']), float(o['bd_tol']),
                                      int(o['bd_shapes'])) for e in self.bd_idx]
            self.edge_of = {}  # big service -> [(partner, edge index)]
            for e in range(len(ea)):
                u, v = int(ea[e]), int(eb[e])
                if self.big[u]:
                    self.edge_of.setdefault(u, []).append((v, e))
                if self.big[v]:
                    self.edge_of.setdefault(v, []).append((u, e))
        p = self.ts.p
        sl = np.bincount(ea, weights=p, minlength=I.S) + np.bincount(eb, weights=p, minlength=I.S)
        pe = p[self.bd_idx]
        s, t = ea[self.bd_idx], eb[self.bd_idx]
        self.bd_w = np.maximum(sl[s] + sl[t] - 2 * pe, 0.0)
        self.bd_cdf = True if len(self.bd_w) and self.bd_w.sum() > 0 else None

    def _pick_pair(self, now_w):
        if self.bd_cdf is None:
            return None
        elig = self.cool_until <= now_w
        w = np.where(elig, self.bd_w * float(self.o['bd_decay']) ** np.minimum(self.zeros, float(self.o['bd_zmax'])), 0.0)
        c = np.cumsum(w)
        if c[-1] <= 0:
            self.block_until = max(float(self.cool_until.min()), now_w + 0.02)
            return None
        j = min(int(np.searchsorted(c, self.bd_rng.random() * c[-1], side='right')), len(c) - 1)
        e = self.bd_idx[j]
        return int(self.ts.ea[e]), int(self.ts.eb[e]), j

    def _lossy_partners(self, u, other):
        """Partners v of u (v != other) whose pair (u, v) has loss weight > 0, largest loss first, at most bd_nbmax."""
        el = self.edge_of.get(int(u))
        if el is None:
            return []
        p = self.ts.p
        L = [(p[e], v) for v, e in el if v != other and p[e] > 0]
        L.sort(reverse=True)
        return [v for _, v in L[:int(self.o['bd_nbmax'])]]

    def _in_gain(self, s, t, shapes, lp):
        """R(q) per shape on the hosts q of the lossy partners: pair term + partner terms of s and t, computed sparsely
        over the partners' hosts (the partners left out only add terms >= 0, so this is a lower bound of the exact R).
        Returns (Q, [R per shape])."""
        I, st, MR = self.I, self.st, self.MR
        Hs, Fs, Ws, Ks = [], [], [], []
        for k, (u, vs) in enumerate(lp):
            adj = I.adj[u]
            for v in vs:
                sx = st.sx[v]
                n = len(sx)
                if n == 0:
                    continue
                Hs.append(np.fromiter(sx.keys(), dtype=np.int64, count=n))
                Fs.append(np.fromiter(sx.values(), dtype=np.float64, count=n) / float(I.d[v]))
                Ws.append(np.full(n, adj[v]))
                Ks.append(np.full(n, k, dtype=np.int8))
        if not Hs:
            return np.zeros(0, dtype=np.int64), []
        H = np.concatenate(Hs); F = np.concatenate(Fs); W = np.concatenate(Ws); K = np.concatenate(Ks) == 0
        Q, inv = np.unique(H, return_inverse=True)
        ds, dt = float(I.d[s]), float(I.d[t])
        xs = MR.X[MR.row[s], Q].astype(np.float64)
        xt = MR.X[MR.row[t], Q].astype(np.float64)
        f0 = np.where(K, xs[inv] / ds, xt[inv] / dt)
        m0 = np.minimum(f0, F)
        wst = I.adj[s].get(t, 0.0)
        out = []
        for a, b in shapes:
            f1 = f0 + np.where(K, a / ds, b / dt)
            R = np.bincount(inv, weights=W * (np.minimum(f1, F) - m0), minlength=len(Q))
            if wst:
                R += wst * (np.minimum((xs + a) / ds, (xt + b) / dt) - np.minimum(xs / ds, xt / dt))
            out.append(R)
        return Q, out

    # ------------------------------------------------------------ matching set of residents of q
    def _matching_set(self, s, t, a, b, p, q):
        """Residents of q to send to p so that B fits on q. Returns (items, est) with items [(u, k)], or (None, 0)."""
        I, st = self.I, self.st
        Breq = a * I.req[s] + b * I.req[t]
        room_q = I.cap[q] - st.used[q]
        room_p = I.cap[p] - st.used[p]
        need = Breq - room_q
        if (need <= 0).all():
            return [], 0.0
        hi = Breq + room_p
        lq = dict(st.mx[q]); lq[s] = lq.get(s, 0) + a; lq[t] = lq.get(t, 0) + b
        lp = dict(st.mx[p]); lp[s] -= a; lp[t] -= b
        if lp[s] == 0:
            del lp[s]
        if lp[t] == 0:
            del lp[t]
        items = []
        for u, c in st.mx[q].items():
            if u == s or u == t:
                continue
            al = I.callowed[I.cgroup[u]]
            if al is not None and not al[p]:
                continue
            for k in range(1, min(c, 3, I.ucapl[u] - lp.get(u, 0)) + 1):
                rq = k * I.req[u]
                if (rq > hi).any():
                    break
                v = unit_delta(I, lq, u, -k) + unit_delta(I, lp, u, k)
                items.append((v, u, k, rq[0], rq[1]))
        if not items:
            return None, 0.0
        items.sort(key=lambda x: -x[0])
        items = items[:int(self.o['bd_ritems'])]
        n = len(items)
        V = np.array([x[0] for x in items]); U = np.array([x[1] for x in items])
        R0 = np.array([x[3] for x in items]); R1 = np.array([x[4] for x in items])
        best, bi = -np.inf, None
        for kk in range(1, min(int(self.o['bd_rset']), n) + 1):
            C = _combos(n, kk)
            r0 = R0[C].sum(axis=1); r1 = R1[C].sum(axis=1)
            ok = (r0 >= need[0]) & (r1 >= need[1]) & (r0 <= hi[0]) & (r1 <= hi[1])
            if kk > 1:
                Uc = U[C]
                Us = np.sort(Uc, axis=1)
                ok &= (np.diff(Us, axis=1) != 0).all(axis=1)
            if not ok.any():
                continue
            vv = np.where(ok, V[C].sum(axis=1), -np.inf)
            i = int(vv.argmax())
            if vv[i] > best:
                best, bi = vv[i], C[i]
        if bi is None:
            return None, 0.0
        return [(int(items[i][1]), int(items[i][2])) for i in bi], float(best)

    # ------------------------------------------------------------ exact commit of one bundle move
    def _commit(self, s, t, a, b, p, q, res):
        I, st = self.I, self.st
        mp, mq = st.mx[p], st.mx[q]
        if mp.get(s, 0) < a or mp.get(t, 0) < b or any(mq.get(u, 0) < k for u, k in res):
            return None, 'stale'
        if any(I.callowed[I.cgroup[x]] is not None and not I.callowed[I.cgroup[x]][m] for x,m in [(s,q),(t,q)]+[(u,p) for u,k in res]):
            return None,'compat'
        v0 = loc_value(I, mp) + loc_value(I, mq)
        ch = [(s, p, -a), (t, p, -b), (s, q, a), (t, q, b)]
        for u, k in res:
            ch.append((u, q, -k)); ch.append((u, p, k))
        for u, m, c in ch:
            st.add(u, m, c)
        v1 = loc_value(I, st.mx[p]) + loc_value(I, st.mx[q])
        okc = exact_ok(I, st.mx[p], p) and exact_ok(I, st.mx[q], q)
        if v1 - v0 > self.eps and okc:
            for u, m, c in ch:
                self.MR.update(u, m, c)
            return v1 - v0, 'ok'
        for u, m, c in reversed(ch):
            st.add(u, m, -c)
        return None, ('cap' if not okc else 'value')

    # ------------------------------------------------------------ one bundle try
    def bundle_try(self, lm, now_w=None):
        """Returns (gain or None if no pair, touched machines)."""
        I, st, MR = self.I, self.st, self.MR
        now_w = time.time() if now_w is None else now_w
        pr = self._pick_pair(now_w)
        if pr is None:
            self.bd['no_pair'] += 1
            return None, []
        s, t, j = pr
        self.bd['tries'] += 1
        self.cool_until[j] = now_w + float(self.o['bd_cool'])
        ds, dt = float(I.d[s]), float(I.d[t])
        Hs = np.fromiter(st.sx[s].keys(), dtype=np.int64, count=len(st.sx[s]))
        if len(Hs) == 0:
            self.bd['no_cand'] += 1
            self.zeros[j] += 1
            return 0.0, []
        xs = MR.X[MR.row[s], Hs].astype(np.float64)
        xt = MR.X[MR.row[t], Hs].astype(np.float64)
        a_st = float(np.minimum(xs / ds, xt / dt).sum())
        self.last_a = a_st
        if a_st < float(self.o['bd_amin']):
            # no bundle value to preserve: look at the pair again only after bd_cool_low s (its share may grow)
            self.bd['low_a'] += 1
            self.cool_until[j] = now_w + float(self.o['bd_cool_low'])
            return 0.0, []
        P0 = Hs[(xt > 0) & ~lm[Hs]]
        xs0 = MR.X[MR.row[s], P0]; xt0 = MR.X[MR.row[t], P0]
        shp = [(a, b) for a, b in self.shapes[j] if ((xs0 >= a) & (xt0 >= b)).any()]
        cands = []
        npairs = int(self.o['bd_pairs'])
        lp = [(s, self._lossy_partners(s, t)), (t, self._lossy_partners(t, s))]
        Q, Rs = (np.zeros(0, dtype=np.int64), [])
        if shp and (lp[0][1] or lp[1][1]):
            Q, Rs = self._in_gain(s, t, shp, lp)
        if len(Q):
            keep = ~lm[Q]
            for u in (s, t):
                al = I.callowed[I.cgroup[u]]
                if al is not None:
                    keep &= al[Q]
            Q = Q[keep]
            Rs = [R[keep] for R in Rs]
        if len(Q):
            xsq = MR.X[MR.row[s], Q].astype(np.int64); xtq = MR.X[MR.row[t], Q].astype(np.int64)
            for (a, b), R in zip(shp, Rs):
                R = np.where((xsq + a <= I.ucapl[s]) & (xtq + b <= I.ucapl[t]), R, -1e300)
                P = P0[(xs0 >= a) & (xt0 >= b)]
                L = bundle_delta(I, MR, s, t, -a, -b, P)
                op = np.argsort(-L, kind='stable')[:npairs]
                oq = np.argsort(-R, kind='stable')[:npairs + 2]
                # i-th best p with i-th best q (skipping q == p)
                qi = 0
                for i in op:
                    while qi < len(oq) and int(Q[oq[qi]]) == int(P[i]):
                        qi += 1
                    if qi >= len(oq):
                        break
                    est = float(L[i] + R[oq[qi]])
                    if est <= self.eps:
                        break
                    cands.append((est, a, b, int(P[i]), int(Q[oq[qi]])))
                    qi += 1
        if not cands:
            self.bd['no_cand'] += 1
            self.zeros[j] += 1
            return 0.0, []
        cands.sort(key=lambda x: -x[0])
        used = set()
        gain = 0.0
        touched = []
        nap = 0
        for est, a, b, p, q in cands[:npairs]:
            if p in used or q in used:
                continue
            self.bd['attempts'] += 1
            res, rest = self._matching_set(s, t, a, b, p, q)
            if res is None:
                self.bd['no_fit'] += 1
                continue
            if est + rest <= self.eps:
                self.bd['res_cost'] += 1
                continue
            g, why = self._commit(s, t, a, b, p, q, res)
            if g is None:
                if why == 'cap':
                    self.bd['rej_cap'] += 1
                elif why == 'value':
                    self.bd['rej_value'] += 1
                continue
            used.add(p); used.add(q)
            touched += [p, q]
            gain += g
            nap += 1
            self.bd['applied'] += 1
            self.bd['pred_gain'] += (est + rest) / I.total
            mv = a + b + sum(k for _, k in res)
            self.bd['moved'] += mv
            self.bd['moved_bundle'] += a + b
            self.bd['moved_res'] += mv - a - b
            self.bd['with_res'] += int(bool(res))
            key = '%d,%d' % (a, b)
            self.bd['shape_hist'][key] = self.bd['shape_hist'].get(key, 0) + 1
            if nap >= int(self.o['bd_apply']):
                break
        if gain > 0:
            self.bd['tries_gain'] += 1
            self.bd['gain'] += gain / I.total
            self.zeros[j] = 0
        else:
            self.zeros[j] += 1
        return gain, touched

    # ------------------------------------------------------------ time-share rule
    def _account(self, kind, g, dt):
        a = self.acc
        dec = math.exp(-dt / float(self.o['bd_tau']))
        for kk in a:
            a[kk] *= dec
        a['g_' + kind] += max(g, 0.0)
        a['t_' + kind] += dt
        o = self.o
        if int(o['bd_adaptive']) and self.bd['time'] >= float(o['bd_warm']) and a['t_bd'] > 0 and a['t_sw'] > 0:
            r_b = a['g_bd'] / a['t_bd']
            r_sw = a['g_sw'] / a['t_sw']
            if r_b + r_sw > 0:
                kap = float(o['bd_kappa'])
                f = r_b ** kap / (r_b ** kap + r_sw ** kap)
                self.phi = min(float(o['bd_max']), max(float(o['bd_min']), f))

    def _bd_turn(self):
        a = self.acc
        if a['t_bd'] >= self.phi * (a['t_bd'] + a['t_sw'] + 1e-9):
            return False
        if self.block_until > 0 and time.time() < self.block_until:
            return False
        return True

    # ------------------------------------------------------------ slice: Echo.slice with bundle tries interleaved
    def slice(self, locked, budget_s, now):
        if not self.bd_on:  # plain R* slice
            return super().slice(locked, budget_s, now)
        I, st = self.I, self.st
        t0 = time.time()
        c0 = time.process_time()
        lm = np.zeros(I.M, dtype=bool)
        if locked:
            lm[list(locked)] = True
        room = I.cap - st.used
        gain = 0.0
        n = 0
        while time.time() - t0 < budget_s:
            if self.bd_cdf is not None and self._bd_turn():
                tr = time.time()
                g, Ms = self.bundle_try(lm, tr)
                dt = time.time() - tr
                if g is not None:
                    self.bd['time'] += dt
                    self._account('bd', g, dt)
                    if Ms:
                        room[Ms] = I.cap[Ms] - st.used[Ms]
                        gain += g
                    continue
            tw = time.time()
            key, new = self.pick(now)
            if key is None:
                break
            g, _ = self.sweep(key, lm, room, now)
            dt = time.time() - tw
            self._account('sw', g, dt)
            self.bd['sw_n'] += 1; self.bd['sw_gain'] += g / I.total; self.bd['sw_time'] += dt
            gain += g
            n += 1
            if new:
                self.tot['sweeps_new'] += 1; self.tot['gain_new'] += g / I.total
            else:
                self.tot['sweeps_re'] += 1; self.tot['gain_re'] += g / I.total
        self.tot['sec'] += time.process_time() - c0
        tn = time.time()
        if tn - self._last_phi_t >= 1.0:
            self.bd['phi_traj'].append((round(now, 1), round(self.phi, 3)))
            self._last_phi_t = tn
        return gain, n

    def summary(self):
        r = dict(self.bd)
        tr, ap = max(r['tries'], 1), max(r['applied'], 1)
        r.update(final_phi=self.phi, bd_on=int(self.bd_on), n_bb_pairs=int(len(getattr(self, 'bd_idx', []))),
                 gain_per_try=r['gain'] / tr, time_per_try=r['time'] / tr, gain_per_applied=r['gain'] / ap,
                 moved_per_applied=r['moved'] / ap, share_tries_gain=r['tries_gain'] / tr,
                 gain_per_sweep=r['sw_gain'] / max(r['sw_n'], 1), time_per_sweep=r['sw_time'] / max(r['sw_n'], 1),
                 rate_bd=r['gain'] / max(r['time'], 1e-9), rate_sw=r['sw_gain'] / max(r['sw_time'], 1e-9),
                 time_share_bd=r['time'] / max(r['time'] + r['sw_time'], 1e-9))
        return r
