"""Kernel of the service exchanges: unit-swap recipes, separable replay by sorted matching, recipe table.

Recipe (a, b): on a machine p one container of a leaves and one of b arrives; on a machine q one of b
leaves and one of a arrives. A is a sum of per-machine values, so gain(p, q) = L(p) + R(q) with
L(p) = v_p(x_p - e_a + e_b) - v_p(x_p) and R(q) = v_q(x_q + e_a - e_b) - v_q(x_q); capacity and
compatibility split the same way. half_gain() computes L (or R, roles swapped) for many machines at
once from a dense int16 mirror X of the traffic services (rows) x machines. sweep() pairs the sorted
lists while L_i + R_i > 0; each pair is applied through State.add and kept only if the exact rescoring
of both machines (starrf_mip.loc_value) gains > eps and the capacity re-sum in core.check's order
(tolerance 0) holds on both machines.
"""
import time
from collections import deque
import numpy as np

from starrf_mip import loc_value
from vent_kern import exact_ok


class Mirror:
    """Dense counts of traffic services on machines (int16) and partner arrays."""

    def __init__(self, I, st):
        self.I = I
        deg = np.array([len(a) for a in I.adj])
        self.tr = np.nonzero(deg > 0)[0]
        self.row = -np.ones(I.S, dtype=np.int64)
        self.row[self.tr] = np.arange(len(self.tr))
        self.X = np.zeros((len(self.tr), I.M), dtype=np.int16)
        for s in self.tr:
            r = self.row[s]
            for m, c in st.sx[s].items():
                self.X[r, m] = c
        self.nb = {}
        for s in self.tr:
            ts = np.array(list(I.adj[s].keys()), dtype=np.int64)
            self.nb[int(s)] = (ts, self.row[ts], np.array([I.adj[s][t] for t in ts]),
                               I.d[ts].astype(np.float64))

    def update(self, s, m, dc):
        r = self.row[s]
        if r >= 0:
            self.X[r, m] += dc

    def apply_loc(self, old_loc, new_loc):
        for m, l in old_loc.items():
            for s, c in l.items():
                self.update(s, m, -c)
        for m, l in new_loc.items():
            for s, c in l.items():
                self.update(s, m, c)


def half_gain(I, st, MR, s_out, s_in, P):
    """Value change on each machine of P (array) when one s_out leaves and one s_in arrives."""
    n = len(P)
    xo = st.sx[s_out]
    xi = st.sx[s_in]
    co = np.array([xo.get(int(p), 0) for p in P], dtype=np.float64)
    ci = np.array([xi.get(int(p), 0) for p in P], dtype=np.float64)
    do = float(I.d[s_out]); di = float(I.d[s_in])
    fo0 = co / do; fo1 = (co - 1) / do
    fi0 = ci / di; fi1 = (ci + 1) / di
    g = np.zeros(n)
    for s, f0, f1, other in ((s_out, fo0, fo1, s_in), (s_in, fi0, fi1, s_out)):
        nb = MR.nb.get(int(s))
        if nb is None:
            continue
        ts, rows, w, dd = nb
        keep = ts != other
        if not keep.all():
            rows, w, dd = rows[keep], w[keep], dd[keep]
        if len(rows) == 0:
            continue
        F = MR.X[np.ix_(rows, P)] / dd[:, None]
        g += w @ (np.minimum(f1[None, :], F) - np.minimum(f0[None, :], F))
    wab = I.adj[s_out].get(s_in)
    if wab:
        g += wab * (np.minimum(fo1, fi1) - np.minimum(fo0, fi0))
    return g


class Echo:
    def __init__(self, I, st, o, rng):
        self.I, self.st, self.o, self.rng = I, st, o, rng
        self.MR = Mirror(I, st)
        self.table = {}      # (a, b) -> dict(prio, sweeps, empty, gain, evals, last)
        self.newq = deque()  # recipes waiting for a sweep (new or re-mined)
        self.eps = 1e-12 * I.total
        self.tot = dict(recipes=0, sweeps=0, evals=0, replays=0, gain=0.0, rej=0, dropped=0, sec=0.0,
                        sweeps_new=0, sweeps_re=0, gain_new=0.0, gain_re=0.0, q_dropped=0)

    # --------------------------------------------------------------- C1 recipes
    def mine(self, K, old_loc, new_loc):
        """Recipes from an accepted solution (machine K[0]'s change; with k = 2 the other is its mirror)."""
        o = self.o
        seen = set()
        recs = []
        for m in K[:1] if len(K) == 2 else K:
            ol, nl = old_loc[m], new_loc[m]
            dl = {s: nl.get(s, 0) - ol.get(s, 0) for s in set(ol) | set(nl)}
            out = [(s, -v) for s, v in dl.items() if v < 0]
            inn = [(s, v) for s, v in dl.items() if v > 0]
            for a, va in out:
                for b, vb in inn:
                    key = (a, b) if a < b else (b, a)
                    if key in seen:
                        continue
                    seen.add(key)
                    recs.append((va * vb, a, b))
        recs.sort(key=lambda x: (-x[0], x[1], x[2]))
        recs = [(a, b) for _, a, b in recs[:o['max_recipes']]]
        if o['recipes'] == 'random':
            recs = self.random_recipes(len(recs))
        for r in recs:
            self.add(r)
        return len(recs)

    def random_recipes(self, n):
        I, st, rng = self.I, self.st, self.rng
        out = []
        tries = 0
        while len(out) < n and tries < 20 * n + 20:
            tries += 1
            m1, m2 = (int(x) for x in rng.integers(I.M, size=2))
            if m1 == m2 or not st.mx[m1] or not st.mx[m2]:
                continue
            l1 = sorted(st.mx[m1]); l2 = sorted(st.mx[m2])
            a = l1[int(rng.integers(len(l1)))]; b = l2[int(rng.integers(len(l2)))]
            if a != b:
                out.append((a, b))
        return out

    def add(self, r):
        a, b = r
        key = (a, b) if a < b else (b, a)
        # store canonical orientation: (x, y) and (y, x) describe the same swap set
        if key in self.table:
            e = self.table[key]
            e['empty'] = 0
            if not e.get('queued'):
                e['queued'] = True
                self.newq.append(key)
            return
        self.tot['recipes'] += 1
        self.table[key] = dict(prio=0.0, sweeps=0, empty=0, gain=0.0, evals=0, last=-1e9, queued=True)
        self.newq.append(key)
        # bounded backlog of unswept recipes: the oldest waiting ones are given up first
        while len(self.newq) > self.o['newq_max']:
            k0 = self.newq.popleft()
            e0 = self.table.get(k0)
            if e0 is not None:
                e0['queued'] = False
            self.tot['q_dropped'] += 1
        if len(self.table) > self.o['table_max'] + 200:
            # trim to table_max: drop the lowest-priority recipes that are not queued (batch, O(n log n))
            cand = sorted((e['prio'], k) for k, e in self.table.items() if not e.get('queued'))
            for _, k in cand[:len(self.table) - self.o['table_max']]:
                del self.table[k]
                self.tot['dropped'] += 1

    def pick(self, now):
        while self.newq:
            key = self.newq.popleft()
            e = self.table.get(key)
            if e is not None:
                e['queued'] = False
                return key, True
        if not self.o['table']:
            return None, False
        best, bk = 0.0, None
        cool = self.o['cool']
        for k, e in self.table.items():
            if e['prio'] > best and now - e['last'] >= cool:
                best, bk = e['prio'], k
        return bk, False

    # --------------------------------------------------------------- C2 sweep
    def sweep(self, key, locked_mask, room, now):
        I, st, MR = self.I, self.st, self.MR
        a, b = key
        P = np.fromiter(st.sx[a].keys(), dtype=np.int64, count=len(st.sx[a]))
        Q = np.fromiter(st.sx[b].keys(), dtype=np.int64, count=len(st.sx[b]))
        P = P[~locked_mask[P]] if len(P) else P
        Q = Q[~locked_mask[Q]] if len(Q) else Q
        dreq = I.req[a] - I.req[b]  # p: a leaves, b arrives -> needs room for -dreq
        ok_p = (room[P, 0] + dreq[0] >= 0) & (room[P, 1] + dreq[1] >= 0)
        ok_q = (room[Q, 0] - dreq[0] >= 0) & (room[Q, 1] - dreq[1] >= 0)
        ab = I.callowed[I.cgroup[b]]
        aa = I.callowed[I.cgroup[a]]
        if ab is not None:
            ok_p &= ab[P]
        if aa is not None:
            ok_q &= aa[Q]
        ub, ua = I.ucapl[b], I.ucapl[a]
        xa, xb = st.sx[a], st.sx[b]
        if ub < I.d[b]:
            ok_p &= np.array([xb.get(int(m), 0) < ub for m in P], dtype=bool)
        if ua < I.d[a]:
            ok_q &= np.array([xa.get(int(m), 0) < ua for m in Q], dtype=bool)
        P, Q = P[ok_p], Q[ok_q]
        nev = len(P) + len(Q)
        res = 0.0
        nrep = 0
        if len(P) and len(Q):
            L = half_gain(I, st, MR, a, b, P)
            R = half_gain(I, st, MR, b, a, Q)
            # a machine in both lists keeps the role with the larger value
            both = np.intersect1d(P, Q)
            if len(both):
                li = {int(m): v for m, v in zip(P, L)}
                ri = {int(m): v for m, v in zip(Q, R)}
                dropP = set(int(m) for m in both if li[int(m)] < ri[int(m)])
                dropQ = set(int(m) for m in both if int(m) not in dropP)
                kp = np.array([int(m) not in dropP for m in P], dtype=bool)
                kq = np.array([int(m) not in dropQ for m in Q], dtype=bool)
                P, L = P[kp], L[kp]
                Q, R = Q[kq], R[kq]
            op = np.argsort(-L, kind='stable')
            oq = np.argsort(-R, kind='stable')
            for i in range(min(len(op), len(oq))):
                p, q = int(P[op[i]]), int(Q[oq[i]])
                if L[op[i]] + R[oq[i]] <= self.eps:
                    break
                g = self._apply(a, b, p, q)
                if g is None:
                    self.tot['rej'] += 1
                    continue
                res += g
                nrep += 1
                room[p] += dreq
                room[q] -= dreq
                # stop after max_pairs replays per sweep (0 = no cap)
                if self.o.get('max_pairs', 0) and nrep >= self.o['max_pairs']:
                    break
        e = self.table.get(key)
        if e is not None:
            e['sweeps'] += 1
            e['evals'] += nev
            e['gain'] += res
            e['last'] = now
            y = res / max(nev, 1)
            e['prio'] = y if e['sweeps'] == 1 else 0.5 * e['prio'] + 0.5 * y
            if res > 0:
                e['empty'] = 0
            else:
                e['empty'] += 1
                if e['empty'] >= self.o['drop_after'] or not self.o['table']:
                    del self.table[key]
                    self.tot['dropped'] += 1
        self.tot['sweeps'] += 1
        self.tot['evals'] += nev
        self.tot['replays'] += nrep
        self.tot['gain'] += res / I.total
        return res, nrep

    def _apply(self, a, b, p, q):
        I, st = self.I, self.st
        mp, mq = st.mx[p], st.mx[q]
        if mp.get(a, 0) < 1 or mq.get(b, 0) < 1:
            return None
        v0 = loc_value(I, mp) + loc_value(I, mq)
        st.add(a, p, -1); st.add(b, p, 1); st.add(b, q, -1); st.add(a, q, 1)
        v1 = loc_value(I, st.mx[p]) + loc_value(I, st.mx[q])
        if v1 - v0 > self.eps and exact_ok(I, st.mx[p], p) and exact_ok(I, st.mx[q], q):
            MR = self.MR
            MR.update(a, p, -1); MR.update(b, p, 1); MR.update(b, q, -1); MR.update(a, q, 1)
            return v1 - v0
        st.add(a, q, -1); st.add(b, q, 1); st.add(b, p, -1); st.add(a, p, 1)
        return None

    # --------------------------------------------------------------- C3 slice
    def slice(self, locked, budget_s, now):
        """Sweep recipes for at most budget_s s. Returns (gain, touched machines count, sweeps)."""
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
            key, new = self.pick(now)
            if key is None:
                break
            g, _ = self.sweep(key, lm, room, now)
            gain += g
            n += 1
            if new:
                self.tot['sweeps_new'] += 1; self.tot['gain_new'] += g / I.total
            else:
                self.tot['sweeps_re'] += 1; self.tot['gain_re'] += g / I.total
        self.tot['sec'] += time.process_time() - c0
        return gain, n

    def has_work(self, now):
        if self.newq:
            return True
        if not self.o['table']:
            return False
        cool = self.o['cool']
        return any(e['prio'] > 0 and now - e['last'] >= cool for e in self.table.values())
