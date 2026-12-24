"""Exact capacity check of a machine (exact_ok), used by every search, and a zero-loss eviction operator that MEXA does not use.

The operator evicts dead weight from the loss front:

C1 dead weight: on machine m, service s with c containers and partners t present with fractions
   f_t = x_tm / d_t has live level h = max_t ceil(d_s * x_tm / d_t) (integer arithmetic, 0 without a
   partner); z = max(0, c - h) containers can be removed at exactly zero loss. Traffic-free services
   (fillers) are dead everywhere.
C2 front weight: phi_m = sum_e loss_e (x_im/d_i + x_jm/d_j)/2 = sum_s svc_loss_s x_sm / (2 d_s).
   Front = machines in decreasing phi until `cover` of the total.
C3 vent: front machines (decreasing phi) with free room < rho give their dead items (largest first)
   to unlocked non-front machines: (a) the one with the largest positive exact gain for a dead
   traffic container (live_pref), else (b) the one with the most free room after the move; if no
   machine has room, (c) swap with a smaller dead item of a non-front machine.
Every move is checked exactly: removal delta must be exactly 0 (dead), additions are >= 0 by
construction, and capacity is re-summed per machine in core.check's order with tolerance 0.
Free room of a machine = min over resources of (cap - used) / cap.
"""
import time
import numpy as np

from core import allowed


def exact_ok(I, mxm, m):
    """core.check semantics for one machine: ascending service order, used += c*req[s], cap-used >= 0."""
    u0 = 0.0
    u1 = 0.0
    req = I.req
    for s in sorted(mxm):
        c = mxm[s]
        if c > I.ucapl[s]:
            return False
        u0 += c * req[s, 0]
        u1 += c * req[s, 1]
    return (I.cap[m, 0] - u0 >= 0) and (I.cap[m, 1] - u1 >= 0)


def dead_count(I, mxm, s, c):
    adj = I.adj[s]
    if not adj:
        return c
    ds = int(I.d[s])
    h = 0
    d = I.d
    if len(adj) < len(mxm):
        for t in adj:
            ct = mxm.get(t)
            if ct:
                lv = -(-ds * ct // int(d[t]))
                if lv > h:
                    h = lv
    else:
        for t, ct in mxm.items():
            if t != s and t in adj:
                lv = -(-ds * ct // int(d[t]))
                if lv > h:
                    h = lv
    return c - h if c > h else 0


def rem_delta(I, mxm, s):
    """Exact change of the machine value when one container of s leaves (<= 0; 0.0 iff dead)."""
    adj = I.adj[s]
    c = mxm[s]
    ds = I.d[s]
    a0 = c / ds
    a1 = (c - 1) / ds
    v = 0.0
    for t, ct in mxm.items():
        w = adj.get(t) if t != s else None
        if w:
            ft = ct / I.d[t]
            v += w * ((a1 if a1 < ft else ft) - (a0 if a0 < ft else ft))
    return v


def add_delta(I, mxm, s):
    """Exact change when one container of s arrives (>= 0)."""
    adj = I.adj[s]
    if not adj:
        return 0.0
    c = mxm.get(s, 0)
    ds = I.d[s]
    a0 = c / ds
    a1 = (c + 1) / ds
    v = 0.0
    for t, ct in mxm.items():
        w = adj.get(t) if t != s else None
        if w:
            ft = ct / I.d[t]
            v += w * ((a1 if a1 < ft else ft) - (a0 if a0 < ft else ft))
    return v


def add_gains(I, st, s, max_visits):
    """Machines where one more container of s gains (partner holds a larger fraction): {m: gain}."""
    adj = I.adj[s]
    xs = st.sx[s]
    ds = I.d[s]
    g = {}
    vis = 0
    for t, w in sorted(adj.items(), key=lambda x: -x[1]):
        dt = I.d[t]
        for m2, ct in st.sx[t].items():
            c2 = xs.get(m2, 0)
            ft = ct / dt
            a0 = c2 / ds
            if ft > a0:
                a1 = (c2 + 1) / ds
                g[m2] = g.get(m2, 0.0) + w * ((a1 if a1 < ft else ft) - a0)
        vis += len(st.sx[t])
        if vis >= max_visits:
            break
    return g


class Venter:
    """Stateful vent: new_round() computes front and queue; step(budget_s) processes the queue."""

    def __init__(self, I, st, sampler, o, rng):
        self.I, self.st, self.sm, self.o, self.rng = I, st, sampler, o, rng
        deg = np.array([len(a) for a in I.adj])
        self.filler = (deg == 0)
        self.tr_svc = np.nonzero(deg > 0)[0]
        self.capcpu = float(I.cap[:, 0].sum())
        self.queue = []
        self.qpos = 0
        self.front = np.zeros(I.M, dtype=bool)
        self.phi = np.zeros(I.M)
        self.rounds = []
        self.cur = None
        self.tot = dict(rounds=0, moves=0, moves_filler=0, moves_dead=0, cpu_filler=0.0, cpu_dead=0.0,
                        moves_live=0, gain_live=0.0, swaps=0, rej_exact=0, no_dest=0, sec=0.0,
                        rounds_done=0)

    # ---------------------------------------------------------------- helpers
    def free_room(self):
        I, st = self.I, self.st
        return ((I.cap - st.used) / I.cap).min(axis=1)

    def compute_phi(self):
        I, st = self.I, self.st
        sl = self.sm.svc_loss
        phi = np.zeros(I.M)
        for s in self.tr_svc:
            L = sl[s]
            if L <= 0:
                continue
            coef = L / (2.0 * I.d[s])
            for m, c in st.sx[s].items():
                phi[m] += c * coef
        return phi

    def tight_fw(self, phi=None):
        """(front-weighted share of machines with < 0.5% free CPU, plain share, mean free room on front)."""
        I, st = self.I, self.st
        phi = self.phi if phi is None else phi
        fc = (I.cap[:, 0] - st.used[:, 0]) / I.cap[:, 0]
        t = fc < 0.005
        tp = float(phi.sum())
        fr = self.free_room()
        return (float(phi[t].sum() / tp) if tp > 0 else None, float(t.mean()),
                float(fr[self.front].mean()) if self.front.any() else None)

    # ---------------------------------------------------------------- round
    def new_round(self, locked, now):
        if self.cur is not None and self.cur.get('done') is None:
            self._close_round(now, done=False)
        o, I = self.o, self.I
        t0 = time.process_time()
        fr = self.free_room()
        if o['target'] == 'uniform':
            rho = min(o['rho'], float(np.mean(fr)))
            self.phi = self.compute_phi()
            self.front = fr < rho
            order = np.argsort(fr, kind='stable')
            q = [int(m) for m in order if fr[m] < rho]
            self.rho_eff = rho
        else:
            phi = self.compute_phi()
            self.phi = phi
            tot = phi.sum()
            order = np.argsort(-phi, kind='stable')
            cs = np.cumsum(phi[order])
            nf = int(np.searchsorted(cs, o['cover'] * tot)) + 1 if tot > 0 else 0
            front = np.zeros(I.M, dtype=bool)
            front[order[:nf]] = True
            self.front = front
            q = [int(m) for m in order[:nf] if fr[m] < o['rho']]
            self.rho_eff = o['rho']
        self.queue = q
        self.qpos = 0
        self.budget = o['budget'] * self.capcpu
        self.moved = 0.0
        b = self.tight_fw()
        self.cur = dict(t=round(now, 2), n_front=int(self.front.sum()), n_queue=len(q),
                        tight_fw0=b[0], tight0=b[1], front_free0=b[2], moves=0, cpu_filler=0.0, cpu_dead=0.0,
                        live=0, gain_live=0.0, swaps=0, no_dest=0, sec=0.0, n_vented=0,
                        avail_filler=0.0, avail_dead=0.0, not_dead=0)
        self.tot['rounds'] += 1
        self.cur['sec'] += time.process_time() - t0
        self.tot['sec'] += time.process_time() - t0

    def _close_round(self, now, done=True):
        a = self.tight_fw()
        self.cur.update(tight_fw1=a[0], tight1=a[1], front_free1=a[2], t_end=round(now, 2), done=done)
        if done:
            self.tot['rounds_done'] += 1
        if len(self.rounds) < 400:
            self.rounds.append(self.cur)

    def pending(self):
        return self.cur is not None and self.cur.get('done') is None

    # ---------------------------------------------------------------- step
    def step(self, locked, budget_s, now):
        """Process the queue for at most budget_s seconds of wall time. Returns (delta value, touched)."""
        if not self.pending():
            return 0.0, set()
        I, st, o = self.I, self.st, self.o
        tw0 = time.time()
        tc0 = time.process_time()
        room = I.cap - st.used  # (M, 2), refreshed per step
        base = ~self.front
        if locked:
            base = base.copy()
            base[list(locked)] = False
        gcache = {}
        dval = 0.0
        touched = set()
        while self.qpos < len(self.queue):
            if time.time() - tw0 > budget_s or self.moved >= self.budget:
                break
            m = self.queue[self.qpos]
            if m in locked:
                self.qpos += 1
                continue
            dval += self._vent_machine(m, room, base, locked, gcache, touched, tw0, budget_s)
            if self._mdone:
                self.qpos += 1
            else:
                break  # time out inside the machine: resume here next step
        dt = time.process_time() - tc0
        self.cur['sec'] += dt
        self.tot['sec'] += dt
        if self.qpos >= len(self.queue) or self.moved >= self.budget:
            self._close_round(now, done=True)
        return dval, touched

    def _fr(self, room, m):
        I = self.I
        return min(room[m, 0] / I.cap[m, 0], room[m, 1] / I.cap[m, 1])

    def _vent_machine(self, m, room, base, locked, gcache, touched, tw0, budget_s):
        I, st, o = self.I, self.st, self.o
        rho = self.rho_eff
        self._mdone = True
        dval = 0.0
        if self._fr(room, m) >= rho:
            return 0.0
        mxm = st.mx[m]
        items = []
        for s, c in mxm.items():
            if self.filler[s]:
                z = c
            elif o['dead']:
                z = dead_count(I, mxm, s, c)
            else:
                z = 0
            if z > 0:
                sz = max(I.req[s, 0] / I.cap[m, 0], I.req[s, 1] / I.cap[m, 1])
                items.append((sz, s, z))
                k = 'avail_filler' if self.filler[s] else 'avail_dead'
                self.cur[k] += z * I.req[s, 0] / I.cap[m, 0]
        self.cur['n_vented'] += 1
        items.sort(key=lambda x: (-x[0], x[1]))
        for sz, s, z in items:
            for _ in range(z):
                if self._fr(room, m) >= rho:
                    return dval
                if time.time() - tw0 > budget_s or self.moved >= self.budget:
                    self._mdone = False
                    return dval
                r = self._move_one(m, s, room, base, locked, gcache, touched)
                if r is None:
                    break  # no destination for this service: next item
                dval += r
        return dval

    def _dest_mask(self, s, base, m):
        I = self.I
        a = I.callowed[I.cgroup[s]]
        mk = base if a is None else (base & a)
        return mk

    def _move_one(self, m, s, room, base, locked, gcache, touched):
        """Move one dead container of s off machine m. Returns the exact value change or None."""
        I, st, o = self.I, self.st, self.o
        req = I.req[s]
        mxm = st.mx[m]
        if mxm.get(s, 0) <= 0:
            return None
        rd = rem_delta(I, mxm, s)
        if rd != 0.0:  # not dead any more (exactly zero required)
            self.cur['not_dead'] += 1
            return None
        mk = self._dest_mask(s, base, m)
        fits = (room[:, 0] >= req[0]) & (room[:, 1] >= req[1]) & mk
        fits[m] = False
        dest = -1
        live = False
        if o['live_pref'] and not self.filler[s]:
            g = gcache.get(s)
            if g is None:
                g = add_gains(I, st, s, o['gain_visits'])
                gcache[s] = g
            best = 0.0
            for m2, gv in g.items():
                if gv > best and fits[m2]:
                    best, dest = gv, m2
            live = dest >= 0
        if dest < 0:
            if not fits.any():
                if o['swap']:
                    return self._swap(m, s, room, base, locked, touched)
                self.tot['no_dest'] += 1
                self.cur['no_dest'] += 1
                return None
            after = np.minimum((room[:, 0] - req[0]) / I.cap[:, 0], (room[:, 1] - req[1]) / I.cap[:, 1])
            after[~fits] = -np.inf
            dest = int(np.argmax(after))
        ad = add_delta(I, st.mx[dest], s)
        st.add(s, m, -1)
        st.add(s, dest, 1)
        if not (exact_ok(I, st.mx[dest], dest) and exact_ok(I, st.mx[m], m)) or ad < 0:
            st.add(s, dest, -1)
            st.add(s, m, 1)
            self.tot['rej_exact'] += 1
            fits[dest] = False
            return None
        room[m] += req
        room[dest] -= req
        touched.add(m); touched.add(dest)
        self.moved += req[0]
        self._log_move(s, req, live and ad > 0, ad)
        if s in gcache:
            gcache[s].pop(dest, None)
            g2 = add_delta(I, st.mx[dest], s)
            if g2 > 0:
                gcache[s][dest] = g2
        return ad

    def _log_move(self, s, req, live, ad):
        T, C = self.tot, self.cur
        T['moves'] += 1; C['moves'] += 1
        if self.filler[s]:
            T['moves_filler'] += 1; T['cpu_filler'] += req[0] / self.capcpu; C['cpu_filler'] += req[0] / self.capcpu
        else:
            T['moves_dead'] += 1; T['cpu_dead'] += req[0] / self.capcpu; C['cpu_dead'] += req[0] / self.capcpu
        if live:
            T['moves_live'] += 1; C['live'] += 1
            T['gain_live'] += ad / self.I.total; C['gain_live'] += ad / self.I.total

    def _swap(self, m, s, room, base, locked, touched):
        """Rule 3: exchange the dead container of s on m with a smaller dead item u on a non-front machine m2."""
        I, st, o = self.I, self.st, self.o
        req = I.req[s]
        mk = self._dest_mask(s, base, m).copy()
        mk[m] = False
        fr = np.minimum(room[:, 0] / I.cap[:, 0], room[:, 1] / I.cap[:, 1])
        fr = np.where(mk, fr, -np.inf)
        nc = min(o['swap_cands'], int(mk.sum()))
        if nc <= 0:
            self.tot['no_dest'] += 1; self.cur['no_dest'] += 1
            return None
        cand = np.argpartition(-fr, nc - 1)[:nc]
        cand = cand[np.argsort(-fr[cand], kind='stable')]
        sz_s = req[0] / I.cap[m, 0]
        best = None
        for m2 in cand:
            m2 = int(m2)
            mx2 = st.mx[m2]
            need = req - room[m2]  # the small item must free at least this much on m2
            for u, cu in mx2.items():
                if u == s:
                    continue
                ru = I.req[u]
                if not (ru[0] <= req[0] and ru[1] <= req[1]) or ru[0] >= req[0]:
                    continue
                if ru[0] < need[0] or ru[1] < need[1]:
                    continue
                if not allowed(I, u, m):
                    continue
                if not self.filler[u] and (not o['dead'] or dead_count(I, mx2, u, cu) <= 0):
                    continue
                gain_room = req[0] - ru[0]
                if best is None or gain_room > best[0]:
                    best = (gain_room, m2, u)
            if best is not None:
                break
        if best is None:
            self.tot['no_dest'] += 1; self.cur['no_dest'] += 1
            return None
        _, m2, u = best
        mx2 = st.mx[m2]
        if rem_delta(I, mx2, u) != 0.0:
            return None
        st.add(u, m2, -1)
        a1 = add_delta(I, st.mx[m2], s)
        st.add(s, m, -1)
        st.add(s, m2, 1)
        a2 = add_delta(I, st.mx[m], u)
        st.add(u, m, 1)
        if not (exact_ok(I, st.mx[m2], m2) and exact_ok(I, st.mx[m], m)) or a1 < 0 or a2 < 0:
            st.add(u, m, -1); st.add(s, m2, -1); st.add(s, m, 1); st.add(u, m2, 1)
            self.tot['rej_exact'] += 1
            return None
        ru = I.req[u]
        room[m] += req - ru
        room[m2] -= req - ru
        touched.add(m); touched.add(m2)
        self.moved += req[0] + ru[0]
        self.tot['swaps'] += 1; self.cur['swaps'] += 1
        self._log_move(s, req, False, 0.0)
        return a1 + a2
