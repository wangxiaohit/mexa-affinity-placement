"""Fast traffic greedy constructor (baseline start).

Services are visited in a Prim-like order (next = unplaced service with the largest traffic to
already-placed services; ties / disconnected services by size). Each container of the current
service goes to the machine with the largest marginal affinity gain w.r.t. already-placed
neighbours (heap over candidate machines, concave gain); with no positive gain it goes to the
compatible machine with the largest normalised free capacity. Containers that fit nowhere are
handled by a bounded ejection repair.
"""
import heapq, time
import numpy as np
from core import State, allowed


def prim_order(I, rng=None):
    S = I.S
    strength = np.zeros(S)
    for s in range(S):
        strength[s] = sum(I.adj[s].values())
    size = I.d * (I.req[:, 0] / I.req[:, 0].max() + I.req[:, 1] / I.req[:, 1].max())
    placed = np.zeros(S, dtype=bool)
    key = np.zeros(S)
    order = []
    heap = []
    # start points: services by strength desc
    starts = list(np.argsort(-strength))
    si = 0
    while len(order) < S:
        if not heap:
            while si < S and placed[starts[si]]:
                si += 1
            if si >= S:
                break
            s0 = starts[si]
            if strength[s0] == 0:
                # remaining are isolated: append by size desc
                rest = [s for s in np.argsort(-size) if not placed[s]]
                order.extend(int(s) for s in rest)
                break
            heapq.heappush(heap, (-1e30, int(s0)))
        k, s = heapq.heappop(heap)
        if placed[s]:
            continue
        placed[s] = True
        order.append(s)
        for t, w in I.adj[s].items():
            if not placed[t]:
                key[t] += w
                heapq.heappush(heap, (-key[t], t))
    return order


def greedy(I, seed=0, time_limit=None):
    t0 = time.time()
    st = State(I)
    capn = I.cap / I.cap.max(axis=0)
    order = prim_order(I)
    pending = []
    for s in order:
        d = int(I.d[s])
        r = I.req[s]
        # candidate gains from neighbours already placed
        cand = {}
        for t, w in I.adj[s].items():
            dt = I.d[t]
            for m, c in st.sx[t].items():
                cand.setdefault(m, []).append((c / dt, w))
        heap = []
        for m, lst in cand.items():
            if not allowed(I, s, m):
                continue
            g = marginal(lst, 0, d)
            if g > 0:
                heap.append((-g, m))
        heapq.heapify(heap)
        placed = 0
        cnt = {}
        while placed < d and heap:
            g, m = heapq.heappop(heap)
            if st.mx[m].get(s, 0) >= I.ucapl[s] or (st.used[m] + r > I.cap[m] + 1e-9).any():
                continue
            st.add(s, m, 1)
            cnt[m] = cnt.get(m, 0) + 1
            placed += 1
            g2 = marginal(cand[m], cnt[m], d)
            if g2 > 0:
                heapq.heappush(heap, (-g2, m))
        rem = d - placed
        while rem > 0:
            m = best_free(I, st, s, capn)
            if m is None:
                pending.append(s)
                rem -= 1
                continue
            # put as many as fit on m (spread-out fallback: one at a time keeps balance)
            st.add(s, m, 1)
            rem -= 1
    if pending:
        repair(I, st, pending, seed)
    return st, time.time() - t0


def marginal(lst, c, d):
    """Gain of placing container c+1 of a service with d containers on a machine where
    neighbours have fractions f with weight w: sum w * [min((c+1)/d, f) - min(c/d, f)]."""
    a, b = c / d, (c + 1) / d
    g = 0.0
    for f, w in lst:
        if f > a:
            g += w * (min(b, f) - a)
    return g


def best_free(I, st, s, capn):
    cm = _capmax(I)
    f0 = (I.cap[:, 0] - st.used[:, 0] - I.req[s, 0])
    f1 = (I.cap[:, 1] - st.used[:, 1] - I.req[s, 1])
    sc = np.minimum(f0 / cm[0], f1 / cm[1])
    ok = (f0 >= -1e-9) & (f1 >= -1e-9)
    a = I.callowed[I.cgroup[s]]
    if a is not None:
        ok &= a
    full = [m for m, c in st.sx[s].items() if c >= I.ucapl[s]]
    if full:
        ok[full] = False
    sc[~ok] = -np.inf
    m = int(np.argmax(sc))
    return m if ok[m] else None


def _capmax(I):
    if not hasattr(I, '_capmax'):
        I._capmax = I.cap.max(axis=0)
    return I._capmax


def repair(I, st, pending, seed, max_iter=200000):
    """Ejection repair: put a pending container on the machine where it fits after ejecting the
    fewest smaller containers; ejected containers go back to the queue."""
    rng = np.random.default_rng(seed)
    capn = I.cap / I.cap.max(axis=0)
    q = list(pending)
    it = 0
    while q and it < max_iter:
        it += 1
        s = q.pop()
        m = best_free(I, st, s, capn)
        if m is not None:
            st.add(s, m, 1)
            continue
        r = I.req[s]
        a = I.callowed[I.cgroup[s]]
        msk = a.copy() if a is not None else np.ones(I.M, dtype=bool)
        full = [m for m, c in st.sx[s].items() if c >= I.ucapl[s]]
        if full:
            msk[full] = False
        cand = np.nonzero(msk)[0]
        cand = rng.choice(cand, size=min(64, len(cand)), replace=False)
        best = None
        for m in cand:
            need = st.used[m] + r - I.cap[m]
            ej = []
            cmx = _capmax(I)
            items = sorted(st.mx[m].items(), key=lambda kv: (I.req[kv[0]] / cmx).sum())
            freed = np.zeros(2)
            for t, c in items:
                if (I.req[t] >= r).all() and t != s:
                    continue
                k = 0
                while k < c and (freed < need - 1e-9).any():
                    freed += I.req[t]; k += 1
                if k:
                    ej.append((t, k))
                if not (freed < need - 1e-9).any():
                    break
            if not (freed < need - 1e-9).any():
                n = sum(k for _, k in ej)
                if best is None or n < best[0]:
                    best = (n, m, ej)
        if best is None:
            raise RuntimeError('repair failed for service %d' % s)
        _, m, ej = best
        for t, k in ej:
            st.add(t, m, -k)
            q.extend([t] * k)
        st.add(s, m, 1)
    if q:
        raise RuntimeError('repair did not finish')
