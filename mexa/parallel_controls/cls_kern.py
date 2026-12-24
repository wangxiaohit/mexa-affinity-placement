"""Kernel of Phase 1: container-level local search with shifts and swaps on disjoint machine sets.

Neighbourhood: (i) shift one container of service s from machine p to machine q; (ii) swap one container of s on p
with one container of u on q. Candidates: with probability 1-pu guided by lost traffic (a traffic pair e = (s, t) is
drawn with weight w_e (1 - a_e), a_e = sum_m min(x_sm/d_s, x_tm/d_t) its co-located fraction, maintained exactly;
one end moves toward a host of the other), otherwise uniformly random (random machine, random resident, random
target). Best of a few hosts / swap partners is evaluated. Every delta is the exact change of the machine-separable
objective on the two machines involved (dv, same formula as starrf_mip.loc_value / gb_common.dv); capacity is
checked with the checker's semantics (tolerance 0, exact checker-order re-sum near the boundary; vent_kern.exact_ok)
and compatibility with the instance's lists.
Acceptance: simulated annealing (Metropolis, geometric cooling T0 -> T0*tf over the search time; T0 calibrated on
sampled candidate deltas so that the mean worsening is accepted with probability chi0) or late-acceptance hill
climbing (acc = 'lahc', history length L). The best solution is tracked; checkpoints and the final output are the
best feasible placement.
Parallel (P > 1): P forked worker processes. A round (rl seconds, ends aligned to checkpoints and T) gives each
worker a disjoint random partition of the machines (re-drawn every round); a worker only moves containers between
its own machines. At the end of a round the master merges the workers' changes (gains on disjoint machines add
exactly; capacity is per machine; each worker preserves demand), also checks the combination of the workers'
best-in-round points (again an exact sum), and broadcasts the changes. P = 1: the same rounds in one process.
"""
import os, sys, time, random, bisect, math, resource
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
from vent_kern import exact_ok

EPSF = 1e-6          # capacity margin (scaled units) inside which the exact checker-order re-sum decides

DEF = dict(acc='sa', chi0=0.9, tf=1e-3, L=20000, pu=0.2, rl=1.0, kp=3, kq=3, ku=3, ncal=3000)

G = None             # kernel globals (built in the master before the fork, inherited by workers)


class _NS:
    pass


# ------------------------------------------------------------------ setup / exact values
def loc_value(mxm):
    """Affinity (traffic units) realised on one machine (same formula as starrf_mip.loc_value)."""
    D = G.D; ADJ = G.ADJ
    v = 0.0
    items = list(mxm.items())
    for x in range(len(items)):
        s, c = items[x]
        adj = ADJ[s]
        if not adj:
            continue
        fs = c / D[s]
        for y in range(x + 1, len(items)):
            t, c2 = items[y]
            w = adj.get(t)
            if w:
                ft = c2 / D[t]
                v += w * (fs if fs < ft else ft)
    return v


def setup(I, st):
    global G
    g = _NS()
    G = g
    g.I = I
    g.S = I.S; g.M = I.M
    g.D = I.d.tolist()
    g.ADJ = I.adj
    g.ALLOW = [I.callowed[k] for k in I.cgroup.tolist()]
    g.R0 = I.req[:, 0].tolist(); g.R1 = I.req[:, 1].tolist()
    g.C0 = I.cap[:, 0].tolist(); g.C1 = I.cap[:, 1].tolist()
    g.MX = [dict(d) for d in st.mx]
    g.SX = [dict(d) for d in st.sx]
    g.U0 = [0.0] * I.M; g.U1 = [0.0] * I.M
    for m in range(I.M):
        resum(m)
    EU, EV, EW = [], [], []
    EIDX = [dict() for _ in range(I.S)]
    for s in range(I.S):
        for t, w in I.adj[s].items():
            if t > s:
                e = len(EU)
                EU.append(s); EV.append(t); EW.append(w)
                EIDX[s][t] = e; EIDX[t][s] = e
    g.EU, g.EV, g.EW, g.EIDX = EU, EV, EW, EIDX
    g.E = len(EU)
    g.ECUM = np.cumsum(EW).tolist() if EW else []
    g.ETOT = g.ECUM[-1] if EW else 0.0
    A = [0.0] * g.E
    for e in range(g.E):
        s, t = EU[e], EV[e]
        Xs, Xt = g.SX[s], g.SX[t]
        ds, dt = g.D[s], g.D[t]
        if len(Xs) > len(Xt):
            Xs, Xt, ds, dt = Xt, Xs, dt, ds
        acc = 0.0
        for m, c in Xs.items():
            c2 = Xt.get(m)
            if c2:
                a, b = c / ds, c2 / dt
                acc += a if a < b else b
        A[e] = acc
    g.A = A
    g.VM = [loc_value(g.MX[m]) for m in range(I.M)]
    g.selfc = float(I.pw[I.self_pair].sum()) if I.self_pair.any() else 0.0
    g.val = float(sum(g.VM)) + g.selfc
    g.haspart = [bool(a) for a in I.adj]
    g.mine = [True] * I.M
    g.own = list(range(I.M))
    g.traffic=g.randhost=False;g.diag=[0]*11
    g.svc = False
    g.log = []
    g.Dl = 0.0           # cumulative own accepted delta (LAHC reference)
    g.hist = None
    g.hk = 0
    g.eps = 1e-12 * max(1.0, I.total)
    return g.val


def resum(m):
    """Re-sum the tracked usage of machine m in the checker's order (removes float drift)."""
    u0 = 0.0; u1 = 0.0
    R0, R1 = G.R0, G.R1
    mxm = G.MX[m]
    for s in sorted(mxm):
        c = mxm[s]
        u0 += c * R0[s]; u1 += c * R1[s]
    G.U0[m] = u0; G.U1[m] = u1


def allowed(s, m):
    a = G.ALLOW[s]
    return a is None or bool(a[m])


# ------------------------------------------------------------------ exact deltas
def dv(mxm, s, c):
    """Exact change of v_m when x_sm changes by c (machine content mxm before the change)."""
    D = G.D
    ds = D[s]
    x = mxm.get(s, 0)
    a0 = x / ds
    a1 = (x + c) / ds
    adj = G.ADJ[s]
    g = 0.0
    if len(adj) <= len(mxm):
        for t, w in adj.items():
            ct = mxm.get(t)
            if ct:
                f = ct / D[t]
                g += w * ((a1 if a1 < f else f) - (a0 if a0 < f else f))
    else:
        for t, ct in mxm.items():
            w = adj.get(t)
            if w:
                f = ct / D[t]
                g += w * ((a1 if a1 < f else f) - (a0 if a0 < f else f))
    return g


def dv_swap(mxm, out, inn):
    """Exact change of v_m when one container of `out` leaves m and one of `inn` (inn != out) arrives."""
    g = dv(mxm, out, -1)
    D = G.D
    di = D[inn]
    x = mxm.get(inn, 0)
    a0 = x / di
    a1 = (x + 1) / di
    adj = G.ADJ[inn]
    oc = mxm[out] - 1
    if len(adj) <= len(mxm):
        for t, w in adj.items():
            ct = oc if t == out else mxm.get(t)
            if ct:
                f = ct / D[t]
                g += w * ((a1 if a1 < f else f) - (a0 if a0 < f else f))
    else:
        for t, ct in mxm.items():
            w = adj.get(t)
            if w:
                if t == out:
                    ct = oc
                    if not ct:
                        continue
                f = ct / D[t]
                g += w * ((a1 if a1 < f else f) - (a0 if a0 < f else f))
    return g


def fits(s, m):
    """One more container of s fits on m (compatibility + capacity with checker semantics, tolerance 0)."""
    a = G.ALLOW[s]
    if a is not None and not a[m]:
        return False
    f0 = G.C0[m] - G.U0[m] - G.R0[s]
    f1 = G.C1[m] - G.U1[m] - G.R1[s]
    if f0 > EPSF and f1 > EPSF:
        return True
    if f0 < -EPSF or f1 < -EPSF or G.svc:
        return False
    tmp = dict(G.MX[m]); tmp[s] = tmp.get(s, 0) + 1
    return exact_ok(G.I, tmp, m)


def swap_fits(s, p, u, q):
    """One s moves p -> q and one u moves q -> p: capacity of p and q afterwards (compatibility by caller)."""
    R0, R1 = G.R0, G.R1
    fq0 = G.C0[q] - G.U0[q] - R0[s] + R0[u]
    fq1 = G.C1[q] - G.U1[q] - R1[s] + R1[u]
    fp0 = G.C0[p] - G.U0[p] + R0[s] - R0[u]
    fp1 = G.C1[p] - G.U1[p] + R1[s] - R1[u]
    lo = min(fq0, fq1, fp0, fp1)
    if lo > EPSF:
        return True
    if lo < -EPSF or G.svc:
        return False
    tq = dict(G.MX[q]); tq[s] = tq.get(s, 0) + 1; tq[u] -= 1
    if tq[u] == 0:
        del tq[u]
    tp = dict(G.MX[p]); tp[u] = tp.get(u, 0) + 1; tp[s] -= 1
    if tp[s] == 0:
        del tp[s]
    return exact_ok(G.I, tq, q) and exact_ok(G.I, tp, p)


def apply(s, m, c, log=True):
    """x_sm += c with exact tracking of v_m, the co-located fractions a_e and the usage of m."""
    g = G
    mxm = g.MX[m]
    D = g.D
    ds = D[s]
    x = mxm.get(s, 0)
    a0 = x / ds
    a1 = (x + c) / ds
    adj = g.ADJ[s]
    ei = g.EIDX[s]
    A = g.A
    gain = 0.0
    if len(adj) <= len(mxm):
        for t, w in adj.items():
            ct = mxm.get(t)
            if ct:
                f = ct / D[t]
                da = (a1 if a1 < f else f) - (a0 if a0 < f else f)
                if da:
                    A[ei[t]] += da
                    gain += w * da
    else:
        for t, ct in mxm.items():
            w = adj.get(t)
            if w:
                f = ct / D[t]
                da = (a1 if a1 < f else f) - (a0 if a0 < f else f)
                if da:
                    A[ei[t]] += da
                    gain += w * da
    v = x + c
    if v:
        mxm[s] = v; g.SX[s][m] = v
    else:
        del mxm[s]; del g.SX[s][m]
    g.U0[m] += c * g.R0[s]; g.U1[m] += c * g.R1[s]
    g.VM[m] += gain
    g.val += gain
    if log:
        g.log.append((s, m, c))
    return gain


# ------------------------------------------------------------------ candidate generation
def _pick_own(hd, K, rnd, excl):
    """Up to K distinct machines from the key set hd that belong to this process's partition (not excl)."""
    mine = G.mine
    n = len(hd)
    if n <= 16:
        c = [m for m in hd if mine[m] and m != excl]
        if len(c) > K:
            c = rnd.sample(c, K)
        return c
    hs = list(hd)
    out = []
    for _ in range(4 * K):
        m = hs[rnd.randrange(n)]
        if mine[m] and m != excl and m not in out:
            out.append(m)
            if len(out) == K:
                break
    return out


def _eval(s, p, q, dp, rnd, ku):
    """Best move of one container of s from p to q: shift if it fits, else best of ku swap partners u on q.
    Returns (delta, s, p, u, q) with u = -1 for a shift, or None."""
    MX = G.MX
    if fits(s, q):
        return (dp + dv(MX[q], s, 1), s, p, -1, q)
    if not allowed(s, q):
        return None
    res = list(MX[q])
    n = len(res)
    if n == 0:
        return None
    best = None
    tried = 0
    mxp, mxq = MX[p], MX[q]
    for _ in range(3 * ku):
        u = res[rnd.randrange(n)]
        if u == s or (G.svc and not G.smine[u]) or not allowed(u, p) or not swap_fits(s, p, u, q):
            continue
        d = dv_swap(mxp, s, u) + dv_swap(mxq, u, s)
        if best is None or d > best[0]:
            best = (d, s, p, u, q)
        tried += 1
        if tried >= ku:
            break
    return best


def propose_guided(rnd, kp, kq, ku):
    g = G
    if g.E == 0:
        return None
    A, ECUM, ETOT = g.A, g.ECUM, g.ETOT
    NE = g.E
    if g.svc:
        ECUM, ETOT, NE = g.ECUMS, g.ETOTS, len(g.ESUB)
        if NE == 0:
            return None
    e = -1
    for _ in range(16):
        k = bisect.bisect_right(ECUM, rnd.random() * ETOT)
        if k >= NE:
            k = NE - 1
        if g.svc:
            k = g.ESUB[k]
        if g.traffic or rnd.random() >= A[k]:
            e = k
            break
    if e < 0:
        g.diag[0]+=1
        return None
    a, b = g.EU[e], g.EV[e]
    if rnd.random() < 0.5:
        a, b = b, a
    SX, D, MX = g.SX, g.D, g.MX
    had_target=False
    for s, t in ((a, b), (b, a)):
        if g.svc and not g.smine[s]:
            continue
        qs = _pick_own(SX[t], kq, rnd, -1)
        if not qs:
            continue
        Xs, Xt = SX[s], SX[t]
        ds, dt = D[s], D[t]
        q = -1; bd = -9.0
        if g.randhost: rnd.shuffle(qs)
        for m in qs:
            if not allowed(s, m):
                continue
            df = Xt[m] / dt - Xs.get(m, 0) / ds
            if df > bd:
                bd = df; q = m
                if g.randhost: break
        if q < 0:
            continue
        had_target=True;g.diag[1]+=1
        ps = _pick_own(Xs, kp, rnd, q)
        if not ps:
            continue
        p = -1; dp = -1e300
        for m in ps:
            x = dv(MX[m], s, -1)
            if x > dp:
                dp = x; p = m
        g.diag[2]+=1
        # Systematic diagnostic every 32nd source+target, no RNG consumption.
        if g.diag[2] % 32 == 1: g.diag[6]+=1
        pos = (g.diag[2] % 32 == 1) and dv(MX[q],s,1)>g.eps
        if pos: g.diag[3]+=1
        move=_eval(s, p, q, dp, rnd, ku)
        if move is not None and move[0]>g.eps:
            g.diag[4]+=1
            if pos: g.diag[5]+=1
        return move
    g.diag[7 if had_target else 8]+=1
    return None


def propose_uniform(rnd, ku):
    g = G
    own = g.own
    no = len(own)
    if no < 2:
        return None
    p = own[rnd.randrange(no)]
    res = list(g.MX[p])
    if not res:
        return None
    s = res[rnd.randrange(len(res))]
    for _ in range(3):
        if g.haspart[s]:
            break
        s = res[rnd.randrange(len(res))]
    q = own[rnd.randrange(no)]
    if q == p or not allowed(s, q):
        return None
    return _eval(s, p, q, dv(g.MX[p], s, -1), rnd, ku)


def calibrate(n, opts, seed):
    """Deltas of n sampled candidates (no move applied): mean worsening -> T0."""
    rnd = random.Random(seed * 31 + 7)
    neg = []
    nz = 0
    for i in range(n):
        if rnd.random() < opts['pu']:
            c = propose_uniform(rnd, opts['ku'])
        else:
            c = propose_guided(rnd, opts['kp'], opts['kq'], opts['ku'])
        if c is None:
            continue
        if c[0] < -G.eps:
            neg.append(-c[0])
        elif c[0] <= G.eps:
            nz += 1
    mneg = float(np.mean(neg)) if neg else 1e-9 * G.I.total
    return mneg, len(neg), nz


# ------------------------------------------------------------------ one round of search
def _apply_diffs(diffs, skip):
    for w, d in enumerate(diffs):
        if w == skip or not d:
            continue
        for (s, m), c in d.items():
            apply(s, m, c, log=False)
        for m in set(m for (s, m) in d):
            resum(m)


def _compress(log):
    d = {}
    for s, m, c in log:
        k = (s, m)
        v = d.get(k, 0) + c
        if v:
            d[k] = v
        else:
            d.pop(k, None)
    return d


def search_round(diffs, wid, P, pseed, t_end, T0, T1, ts, te, opts, rseed):
    """Apply the other workers' changes of the last round, take this round's partition, search until t_end.
    Returns (cur_diff, cur_delta, best_diff, best_delta, stats)."""
    g = G
    if diffs:
        _apply_diffs(diffs, wid)
    if P > 1 and opts.get('svc'):
        g.svc = True
        sv = [s for s in range(g.S) if g.haspart[s]]
        random.Random(pseed).shuffle(sv)
        sm = [False] * g.S
        for s in sv[wid::P]:
            sm[s] = True
        g.smine = sm
        EU, EV = g.EU, g.EV
        g.ESUB = [e for e in range(g.E) if sm[EU[e]] or sm[EV[e]]]
        ws = [g.EW[e] for e in g.ESUB]
        g.ECUMS = np.cumsum(ws).tolist() if ws else []
        g.ETOTS = g.ECUMS[-1] if ws else 0.0
        cap = g.I.cap
        g.C0 = [g.U0[m] + (float(cap[m, 0]) - g.U0[m]) / P for m in range(g.M)]
        g.C1 = [g.U1[m] + (float(cap[m, 1]) - g.U1[m]) / P for m in range(g.M)]
    elif P > 1:
        perm = list(range(g.M))
        random.Random(pseed).shuffle(perm)
        own = perm[wid::P]
        mine = [False] * g.M
        for m in own:
            mine[m] = True
        g.own = own; g.mine = mine
    g.diag=[0]*11
    rnd = random.Random(rseed)
    pu, kp, kq, ku = opts['pu'], opts['kp'], opts['kq'], opts['ku']
    lahc = opts['acc'] == 'lahc'
    if lahc and g.hist is None:
        g.hist = [0.0] * int(opts['L'])
    hist = g.hist
    L = len(hist) if lahc else 0
    g.log = []
    log = g.log
    eps = g.eps
    Dr = 0.0; bestDr = 0.0; bidx = 0
    it = acc = imp = nsh = nsw = nfail = ngu = 0
    span = max(1e-9, te - ts)
    lr = math.log(T1 / T0) if T0 > 0 and T1 > 0 else 0.0
    temp = T0
    rand = rnd.random
    while True:
        if (it & 15) == 0:
            now = time.time()
            if now >= t_end:
                break
            if not lahc:
                fr = (now - ts) / span
                temp = T0 * math.exp(lr * (fr if fr < 1.0 else 1.0))
        it += 1
        if rand() < pu:
            c = propose_uniform(rnd, ku)
        else:
            ngu += 1
            c = propose_guided(rnd, kp, kq, ku)
        if c is None:
            nfail += 1
            continue
        d, s, p, u, q = c
        if lahc:
            cand = g.Dl + d
            k = g.hk % L
            ok = d >= 0 or cand >= hist[k]
        else:
            ok = d >= 0 or (temp > 0 and d > -30 * temp and rand() < math.exp(d / temp))
        if not ok:g.diag[9 if d <= -30*temp else 10]+=1
        if ok:
            if u < 0:
                got = apply(s, p, -1) + apply(s, q, 1)
                nsh += 1
            else:
                got = apply(s, p, -1) + apply(u, q, -1) + apply(s, q, 1) + apply(u, p, 1)
                nsw += 1
            acc += 1
            if got > eps:
                imp += 1
            Dr += got
            g.Dl += got
            if Dr > bestDr + eps:
                bestDr = Dr; bidx = len(log)
        if lahc:                     # Burke & Bykov: f_v <- current value after the decision
            hist[g.hk % L] = g.Dl
            g.hk += 1
    # touched machines: exact usage re-sum
    for m in set(m for (_, m, _) in log):
        resum(m)
    cur = _compress(log)
    best = cur if bidx == len(log) else _compress(log[:bidx])
    st = dict(it=it, acc=acc, imp=imp, shift=nsh, swap=nsw, fail=nfail, guided=ngu, temp=temp,diag=g.diag)
    return cur, Dr, best, bestDr, st


def cls_round(*args):
    return search_round(*args)


try:
    import gb_common as _C
    _C._HANDLERS['cls_round'] = cls_round
except Exception:       # pragma: no cover
    _C = None


# ------------------------------------------------------------------ master
def run_cls(I, st, val, T, P, seed, t0, cps, opts):
    o = dict(DEF); o.update(opts or {})
    import gb_common as C
    cpu_m0 = time.process_time()
    ruc0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    v0 = setup(I, st)
    total = I.total
    deadline = t0 + T
    G.traffic=o.get('traffic',False);G.randhost=o.get('randhost',False)
    mneg, nneg, nzero = calibrate(int(o['ncal']), o, seed)
    T0 = mneg / math.log(1.0 / o['chi0']) if o['acc'] == 'sa' else 0.0
    T1 = T0 * o['tf']
    mirror = [dict(d) for d in G.MX]
    cur_val = v0
    best_val = v0
    snap = [dict(d) for d in mirror]
    saved = {}
    traj = []
    cpl = sorted(set(float(c) for c in cps if float(c) <= T) | {float(T)})
    R = dict(nxt=0)
    eps = G.eps

    def tick():
        el = time.time() - t0
        if not traj or el - traj[-1][0] >= 1.0:
            traj.append((round(el, 3), best_val / total))
        while R['nxt'] < len(cpl) and el >= cpl[R['nxt']] - 1e-9:
            saved[cpl[R['nxt']]] = (snap, best_val / total, el)
            R['nxt'] += 1

    tick()
    if C.W is None:
        C.W = C._NS()        # gb_common's worker loop stores its emit hook there
    pool = C.Pool(P) if P > 1 else None
    ts = time.time()
    agg = dict(it=0, acc=0, imp=0, shift=0, swap=0, fail=0, guided=0)
    rounds = 0; diag=[0]*11; merge_s=0.; sync_s=0.
    nbest_comb = 0
    diffs = None
    svc = bool(o.get('svc')) and P > 1
    rep_gain = 0.0; true_gain = 0.0
    temp_last = T0
    while True:
        now = time.time()
        if now >= deadline - 1e-3:
            break
        t_end = min(now + o['rl'], deadline)
        if R['nxt'] < len(cpl):
            ncp = t0 + cpl[R['nxt']]
            if now + 0.05 < ncp < t_end:
                t_end = ncp
        pseed = seed * 100003 + (0 if o.get('fixed') else rounds)
        if P == 1:
            res = [search_round(diffs, 0, 1, pseed, t_end, T0, T1, ts, deadline, o, seed * 7919 + rounds)]
        else:
            for w in range(P):
                pool.send(w, 'cls_round', diffs, w, P, pseed, t_end, T0, T1, ts, deadline, o,
                          seed * 7919 + rounds * 101 + w)
            res = [None] * P
            got = 0
            while got < P:
                for w, r in pool.poll(max(0.05, t_end - time.time() + 5.0)):
                    res[w] = r; got += 1
        # merge (disjoint machines: changes and gains add exactly)
        tm=time.monotonic(); sync_s+=max(0.,time.time()-t_end)
        for r in res: diag=[a+b for a,b in zip(diag,r[4]['diag'])]
        sum_cur = sum(r[1] for r in res)
        sum_best = sum(r[3] for r in res)
        if svc:
            rep_gain += sum_cur
            touched = set()
            for r in res:
                for (s, m), c in r[0].items():
                    apply(s, m, c, log=False); touched.add(m)
            for m in touched:
                resum(m)
            sum_cur = G.val - cur_val
            true_gain += sum_cur
        if not svc and not o.get("end") and sum_best > sum_cur + eps and cur_val + sum_best > best_val + eps:
            sn = [dict(d) for d in mirror]
            for r in res:
                for (s, m), c in r[2].items():
                    v = sn[m].get(s, 0) + c
                    if v:
                        sn[m][s] = v
                    else:
                        del sn[m][s]
            snap = sn
            best_val = cur_val + sum_best
            nbest_comb += 1
        for r in res:
            for (s, m), c in r[0].items():
                v = mirror[m].get(s, 0) + c
                if v:
                    mirror[m][s] = v
                else:
                    del mirror[m][s]
        cur_val += sum_cur
        if cur_val > best_val + eps:
            snap = [dict(d) for d in mirror]
            best_val = cur_val
        for r in res:
            for k in agg:
                agg[k] += r[4][k]
            temp_last = r[4]['temp']
        diffs = [r[0] for r in res] if P > 1 else None
        merge_s+=time.monotonic()-tm
        rounds += 1
        tick()
    tick()
    t_search_end = time.time() - t0
    cpu_master = time.process_time() - cpu_m0
    cpu_w = pool.close() if pool is not None else []
    ruc1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_children = (ruc1.ru_utime + ruc1.ru_stime) - (ruc0.ru_utime + ruc0.ru_stime)

    # outside the budget: placements of the saved best solutions (same row order as core.coo_from_dict)
    def to_coo(sn):
        a = np.array([(s, m, c) for m in range(I.M) for s, c in sn[m].items() if c > 0], dtype=np.int64)
        return a[np.lexsort((a[:, 1], a[:, 0]))]
    saved_coo = {}
    cache = {}
    for cp, (sn, tr, el) in saved.items():
        if id(sn) not in cache:
            cache[id(sn)] = to_coo(sn)
        saved_coo[cp] = (cache[id(sn)], tr, el)
    best_coo = to_coo(snap)
    stats = dict(svc=svc, svc_reported_gain=rep_gain / total, svc_true_gain=true_gain / total,
                 diag=diag,merge_s=merge_s,sync_s=sync_s,iters=agg['it'], improved=agg['imp'], accepted=agg['acc'], shifts=agg['shift'], swaps=agg['swap'],
                 failed_proposals=agg['fail'], guided=agg['guided'], rounds=rounds, best_from_combined=nbest_comb,
                 T0=T0, T1=T1, temp_last=temp_last, cal_mean_worsening=mneg, cal_n_worse=nneg,
                 cal_n_zero=nzero, cal_n=int(o['ncal']), v_setup=v0, val_start=val, edges=G.E,
                 cur_ratio_end=cur_val / total, cpu_master_search=cpu_master, cpu_workers=cpu_w,
                 cpu_children_rusage=cpu_children, t_search_end=t_search_end,
                 cpu_lns=cpu_master + float(sum(cpu_w)), params=o, traj=traj, saved=saved_coo)
    return best_coo, best_val, stats
