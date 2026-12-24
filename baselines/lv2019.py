"""Lv et al. 2019 baseline: CA-WFD placement + Sweep&Search reassignment.

Paper: L. Lv, Y. Zhang, Y. Li, K. Xu, D. Wang, W. Wang, M. Li, X. Cao, Q. Liang, "Communication-Aware Container
Placement and Reassignment in Large-Scale Internet Data Centers", IEEE JSAC 37(3):540-555, 2019.
Algorithm 1 (CA-WFD, Sec. IV-B), Algorithm 2 (Sweep) and Algorithm 3 (Search, Sec. V-B, shift / swap / replace).

usage: python lv2019.py --inst PATH --T 60 --seed S --P 8 --out DIR --tag lv
Output: <out>/<inst>_lv_T<T>_P<P>_s<seed>_<tag>.json and .npz (coo), same fields as run.py.

Pipeline (wall clock starts after the instance is loaded, as in run.py; everything below counts against T):
  1. CA-WFD places all containers from empty (numba kernel; the JIT cache is in NUMBA_CACHE_DIR).
  2. Sweep (Algorithm 2) once in the master (it is deterministic, so running it in every worker would give P
     identical copies).
  3. P forked workers each run Search (Algorithm 3) from that placement with seed*100 + k, k = 0..P-1, until
     t0 + T. The best final placement (largest affinity) is returned. P = 1 runs in-process.

Our problem vs. the paper's (what is kept, what has no counterpart):
  * Services = the paper's container groups; the d_s containers of a service are identical replicas.
  * Constraints kept: capacity (2 resources, tolerance 0 with core.check's summation order; near the boundary
    the exact checker-order re-sum decides, as in cls_kern) and compatibility (core.allowed).
  * Paper constraints with no counterpart in our instances and not enforced: conflict (8) (replicas of one
    container on different servers; here co-locating replicas is allowed and the objective does not penalise
    it), spread (9), co-locate (10). Transient constraint (11) is NOT enforced: our comparison scores a final
    placement, not a migration plan executed on live servers.

Adaptations / points the paper leaves unspecified (choice made):
  A1  Cost function. Paper: Cost = wU*Ucost + wB*Bcost + wC*Ccost. Here wU = wB = 0 and Ccost = lost traffic =
      (1 - A)*total, so minimising Cost == maximising affinity A. The balance terms would only pull the search
      away from the comparison metric. Sweep is still run as written (it is a balancing stage with no cost test).
  A2  Container size (CA-WFD): dominant requirement max_r req[s,r]/capmax[r], capmax[r] = max machine
      capacity of resource r (the paper normalises the top server configuration of each resource to 1).
      Ties in size: service index ascending (keeps a service's containers consecutive; deterministic).
  A3  Server available capacity (CA-WFD): sum_r w_r*(cap[m,r]-used[m,r])/capmax[r] with equal weights w_r = 1.
  A4  CA-WFD candidates: d = 2 servers with the largest available capacity among those that can take the
      container (capacity + compatibility; servers whose margin is within 1e-6 scaled units of zero are treated
      as full, a conservative guard against float drift). Among the candidates: most containers of the same
      service; tie -> larger available capacity. If no server can take a container it is set aside and, after
      the pass, placed by greedy.repair (bounded ejection repair from greedy.py); the count is recorded as
      extra.cawfd_fallback. Containers of a service are placed consecutively (equal size).
  A5  Utilisation U(h) (Sweep and Search sorting) = CPU used / CPU capacity. Safety threshold (Sweep hot servers)
      = 0.9; the paper gives no value.
  A6  Sweep spare servers: the N = |Hhot| non-hot servers with the lowest U (if there are fewer non-hot servers
      than N, all of them). Normal servers = neither hot nor spare. Ubar (line 10) = mean CPU utilisation over
      all servers, recomputed after every move.
  A7  Sweep FindHost(c) (line 6): among normal servers that can take c, the one with the largest affinity gain
      (the only cost term left, A1); if no normal server gains, the one with the largest available capacity (A3).
      Containers on a spare server are visited by size, largest first; a container that fits nowhere stays.
      Sweep tests capacity with the same 1e-6 margin as CA-WFD (A4); Search uses the exact boundary test.
  A8  Sweep lines 9-15: hot servers in descending U; "pick a container on h" = the largest container that some
      spare server can take; the spare server = largest affinity gain, tie -> largest available capacity.
      A hot server is left when U(h) <= Ubar or no container on it fits any spare server.
  A9  Search server set: per iteration servers are sorted by U (descending, random tie-break), k = ceil(delta*M)
      with delta = 2% (k >= 1), N = Top(k) + Tail(k). The paper's procedures "randomly select a set of hot
      servers and a set of spare / non-hot servers": each iteration samples q = min(window, 8) servers from the top
      part (hot / origin servers) and q from the tail part (spare / non-hot / relay / target servers); the three
      procedures share this sample.
  A10 Window widening on stagnation (opts "band"): the paper repeats until Cost < threshold and has no rule for an
      iteration with no improving move; with N fixed at Top/Tail(2%) the search stalls (trial on M3: 0.154 vs
      0.69). The paper reports that a larger delta gives lower cost (its Table VIII), so:
        band = 2 (default): an iteration with no improving move doubles the window, Top/Tail(k) -> (2k) -> (4k)
                 ... up to M // 2 each; an improving move resets it to k = ceil(2% * M). At the widest window
                 the search keeps sampling until T. Improvements per window level are recorded.
        band = 1: same-width bands moving inward (ranks [b*k,(b+1)*k) from the top and from the bottom), cyclic.
        band = 0: strict, always Top/Tail(2%).
  A11 shiftSearch: best improving shift of one container from a sampled hot server to a sampled spare server.
      swapSearch: best improving swap of one container on a sampled hot server with one container of another
      service on a sampled non-hot (tail) server. Pruning ("cut off neighbours that obviously worsen the cost"):
      a swap's gain is bounded by the sum of the two one-way shift gains (exact upper bound for this objective),
      so pairs whose bound cannot beat the current best are skipped.
  A12 replaceSearch: a container c of service s on an origin (hot) server hA moves to a relay server hB (tail
      sample) while one zombie container z on hB moves to a target server hC (tail sample, hC != hB).
      Zombie = a container that the current plan has moved onto hB: with identical replicas, the number of
      zombies of service z on hB is max(0, x[z,hB] - x0[z,hB]), x0 = the CA-WFD placement (input of
      Sweep&Search, so Sweep's moves are zombies too). Bound used for pruning: shift gain of s (hA->hB) + best
      gain of z on a target.
  A13 Acceptance: the best of the three (largest affinity gain) is applied if it improves by more than 1e-12*total.
      Only improving moves are accepted (the paper's Search is a descent), so the final placement is the best.
  A14 Stopping: wall-clock T (construction, Sweep and Search together) instead of the paper's cost threshold.
  A15 Checkpoints (--cps): each worker snapshots its placement at the first iteration after each checkpoint
      time; the master keeps the best across workers. A checkpoint passed during CA-WFD/Sweep is taken at the
      start of Search.
"""
import argparse, os, sys, time, json, resource, math, random
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core, options
from core import State, affinity, check
import cls_kern as K
from vent_kern import exact_ok

THR = 0.9           # A5 safety threshold
DELTA = 0.02        # delta = 2% (paper)
DSEL = 2            # d = 2 (paper)
EPS_CAP = 1e-6      # A4 conservative capacity margin in CA-WFD (scaled units)
DEF = dict(thr=THR, delta=DELTA, d=DSEL, q=8, band=2)


def cg_stat():
    try:
        d = {}
        for line in open('/sys/fs/cgroup/cpu.stat'):
            k, v = line.split()
            d[k] = int(v)
        return d
    except Exception:
        return {}


# ================================================================== CA-WFD (Algorithm 1)
try:
    from numba import njit
except Exception:          # pragma: no cover
    njit = None


def _cawfd_py(order, R0, R1, C0, C1, cm0, cm1, grp, allowm, dsel, eps):
    """Reference implementation (same logic as the numba kernel)."""
    M = C0.shape[0]
    U0 = np.zeros(M); U1 = np.zeros(M)
    cnt = np.zeros(M, np.int64)
    out = np.full(order.shape[0], -1, np.int64)
    cur = -1; start = 0
    for i in range(order.shape[0]):
        s = order[i]
        if s != cur:
            for j in range(start, i):
                if out[j] >= 0:
                    cnt[out[j]] = 0
            cur = s; start = i
        ok = allowm[grp[s]] & (C0 - U0 - R0[s] > eps) & (C1 - U1 - R1[s] > eps)
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            continue
        av = (C0[idx] - U0[idx]) / cm0 + (C1[idx] - U1[idx]) / cm1
        o = idx[np.argsort(-av, kind='stable')[:dsel]]
        h = o[0]
        for m in o[1:]:
            if cnt[m] > cnt[h]:
                h = m
        out[i] = h
        U0[h] += R0[s]; U1[h] += R1[s]; cnt[h] += 1
    return out


def _cawfd_kernel(order, R0, R1, C0, C1, cm0, cm1, grp, allowm, dsel, eps):
    M = C0.shape[0]
    U0 = np.zeros(M); U1 = np.zeros(M)
    cnt = np.zeros(M, np.int64)
    out = np.full(order.shape[0], -1, np.int64)
    bm = np.empty(dsel, np.int64)
    ba = np.empty(dsel)
    cur = -1
    start = 0
    for i in range(order.shape[0]):
        s = order[i]
        if s != cur:
            for j in range(start, i):
                if out[j] >= 0:
                    cnt[out[j]] = 0
            cur = s
            start = i
        g = grp[s]
        r0 = R0[s]; r1 = R1[s]
        nf = 0
        for m in range(M):
            if not allowm[g, m]:
                continue
            f0 = C0[m] - U0[m]
            f1 = C1[m] - U1[m]
            if f0 - r0 <= eps or f1 - r1 <= eps:
                continue
            a = f0 / cm0 + f1 / cm1
            if nf < dsel:
                j = nf
                nf += 1
            elif a > ba[dsel - 1]:
                j = dsel - 1
            else:
                continue
            while j > 0 and a > ba[j - 1]:       # strict: earlier (lower m) wins ties
                ba[j] = ba[j - 1]; bm[j] = bm[j - 1]
                j -= 1
            ba[j] = a; bm[j] = m
        if nf == 0:
            continue
        h = bm[0]
        for j in range(1, nf):
            if cnt[bm[j]] > cnt[h]:
                h = bm[j]
        out[i] = h
        U0[h] += r0; U1[h] += r1; cnt[h] += 1
    return out


if njit is not None:
    _cawfd_fast = njit(cache=True)(_cawfd_kernel)
else:                       # pragma: no cover
    _cawfd_fast = _cawfd_py


def cawfd(I, seed=0, dsel=DSEL):
    """Returns (State, stats)."""
    t0 = time.time()
    capmax = I.cap.max(axis=0)
    size = (I.req / capmax).max(axis=1)                      # A2 dominant requirement
    svc_order = np.lexsort((np.arange(I.S), -size))          # size desc, service id asc
    order = np.repeat(svc_order, I.d[svc_order]).astype(np.int64)
    G = len(I.callowed)
    allowm = np.ones((G, I.M), dtype=np.bool_)
    for k, a in enumerate(I.callowed):
        if a is not None:
            allowm[k] = a
    out = _cawfd_fast(order, I.req[:, 0].copy(), I.req[:, 1].copy(), I.cap[:, 0].copy(), I.cap[:, 1].copy(),
                      float(capmax[0]), float(capmax[1]), I.cgroup.astype(np.int64), allowm, int(dsel), EPS_CAP)
    t_kernel = time.time() - t0
    ok = out >= 0
    pending = order[~ok].tolist()
    x = {}
    if ok.any():
        key = order[ok] * I.M + out[ok]
        u, c = np.unique(key, return_counts=True)
        x = {(int(k // I.M), int(k % I.M)): int(n) for k, n in zip(u, c)}
    st = State(I, core.coo_from_dict(x))
    # exactness guard (checker order); should never trigger thanks to EPS_CAP
    n_evict = 0
    for m in range(I.M):
        while st.mx[m] and not exact_ok(I, st.mx[m], m):
            s = max(st.mx[m], key=lambda t: size[t])
            st.add(s, m, -1); pending.append(s); n_evict += 1
    n_fb = len(pending)
    if pending:
        from greedy import repair
        repair(I, st, pending, seed)
    return st, dict(cawfd_fallback=n_fb, cawfd_evict=n_evict, t_cawfd=time.time() - t0, t_cawfd_kernel=t_kernel,
                    numba=njit is not None)


# ================================================================== helpers on the cls_kern globals
def _avail(m):
    g = K.G
    return (g.C0[m] - g.U0[m]) / g.cm0 + (g.C1[m] - g.U1[m]) / g.cm1


def _move(s, p, q):
    K.apply(s, p, -1, log=False)
    K.apply(s, q, 1, log=False)
    K.resum(p); K.resum(q)


def _inout_fits(B, s, z):
    """One s arrives on B and one z (z != s, z on B) leaves: capacity of B (compatibility by caller)."""
    g = K.G
    f0 = g.C0[B] - g.U0[B] - g.R0[s] + g.R0[z]
    f1 = g.C1[B] - g.U1[B] - g.R1[s] + g.R1[z]
    lo = min(f0, f1)
    if lo > K.EPSF:
        return True
    if lo < -K.EPSF:
        return False
    t = dict(g.MX[B]); t[s] = t.get(s, 0) + 1; t[z] -= 1
    if t[z] == 0:
        del t[z]
    return exact_ok(g.I, t, B)


def _util():
    g = K.G
    return np.asarray(g.U0) / g.C0a


# ================================================================== Sweep (Algorithm 2)
def sweep(I, deadline, thr):
    g = K.G
    M = I.M
    t0 = time.time()
    U = _util()
    hot = [int(m) for m in np.argsort(-U, kind='stable') if U[m] > thr]
    N = len(hot)
    nonhot = [int(m) for m in np.argsort(U, kind='stable') if U[m] <= thr]
    spare = nonhot[:N]
    spare_set = set(spare)
    normal_mask = np.zeros(M, dtype=bool)
    for m in nonhot[N:]:
        normal_mask[m] = True
    size = (I.req / I.cap.max(axis=0)).max(axis=1)
    v0 = g.val
    n1 = n1_fail = n2 = 0
    timed_out = False
    u0 = np.asarray(g.U0, dtype=float); u1 = np.asarray(g.U1, dtype=float)
    C0a, C1a = g.C0a, g.C1a

    def mv(s, p, q):
        _move(s, p, q)
        u0[p] = g.U0[p]; u1[p] = g.U1[p]; u0[q] = g.U0[q]; u1[q] = g.U1[q]

    def best_host(s, cand_mask, src):
        """A7/A8: among candidate servers that can take s, the largest affinity gain; if none gains, the largest
        available capacity. Capacity test with the 1e-6 margin (A4; a borderline exact fit counts as full)."""
        ok = cand_mask & (C0a - u0 - g.R0[s] > K.EPSF) & (C1a - u1 - g.R1[s] > K.EPSF)
        a = g.ALLOW[s]
        if a is not None:
            ok &= a
        ok[src] = False
        idx = np.flatnonzero(ok)
        if idx.size == 0:
            return None
        best = None; bkey = None
        if g.haspart[s]:
            if idx.size <= 256:
                cands = idx.tolist()
            else:
                cands = {m for t in g.ADJ[s] for m in g.SX[t] if ok[m]}
            for m in cands:
                gn = K.dv(g.MX[m], s, 1)
                if gn <= g.eps:
                    continue
                key = (gn, _avail(m))
                if bkey is None or key > bkey:
                    best, bkey = m, key
        if best is not None:
            return int(best)
        av = (C0a[idx] - u0[idx]) / g.cm0 + (C1a[idx] - u1[idx]) / g.cm1
        return int(idx[int(np.argmax(av))])

    # lines 5-8: empty the spare servers into normal servers
    if normal_mask.any():
        for h in spare:
            if time.time() >= deadline:
                timed_out = True; break
            for s in sorted(g.MX[h], key=lambda t: -size[t]):
                while g.MX[h].get(s, 0) > 0:
                    m2 = best_host(s, normal_mask, h)
                    if m2 is None:
                        n1_fail += 1
                        break
                    mv(s, h, m2); n1 += 1
    # lines 9-15: hot servers -> spare servers
    spare_mask = np.zeros(M, dtype=bool)
    for m in spare:
        spare_mask[m] = True
    if spare and not timed_out:
        for h in hot:
            while True:
                if time.time() >= deadline:
                    timed_out = True; break
                if u0[h] / C0a[h] <= float((u0 / C0a).mean()):
                    break
                moved = False
                for s in sorted(g.MX[h], key=lambda t: -size[t]):
                    m2 = best_host(s, spare_mask, h)
                    if m2 is not None:
                        mv(s, h, m2); n2 += 1; moved = True
                        break
                if not moved:
                    break
            if timed_out:
                break
    return dict(sweep_hot=N, sweep_spare=len(spare), sweep_normal=int(normal_mask.sum()),
                sweep_moves_spare_out=n1, sweep_spare_stuck=n1_fail, sweep_moves_hot_to_spare=n2,
                sweep_delta=(g.val - v0) / I.total, sweep_timed_out=timed_out, t_sweep=time.time() - t0)


# ================================================================== Search (Algorithm 3)
def search(I, wseed, deadline, t0, cps, o, orig):
    g = K.G
    M = I.M
    total = I.total
    rnd = random.Random(wseed)
    rng = np.random.default_rng(wseed)
    k = max(1, int(math.ceil(o['delta'] * M)))
    q = max(1, int(o["q"]))              # sample size per side, capped by the window size below
    mode = int(o['band'])
    if mode == 2:                      # A10 widening windows k, 2k, 4k, ... up to M // 2
        kw = [k]
        while kw[-1] < M // 2:
            kw.append(min(2 * kw[-1], M // 2))
        nb = len(kw)
    else:
        nb = max(1, M // (2 * k)) if mode == 1 else 1
    eps = g.eps
    MX = g.MX
    dv, dv_swap, fits, allowed = K.dv, K.dv_swap, K.fits, K.allowed
    band = 0
    it = imp = mism = 0
    acc = dict(shift=0, swap=0, replace=0)
    band_imp = {}
    wraps_noimp = 0
    imp_in_cycle = False
    traj = [(round(time.time() - t0, 3), g.val / total)]
    cpl = sorted(cps)
    nxt = 0
    saved = {}
    last_tr = time.time()
    while True:
        now = time.time()
        while nxt < len(cpl) and now - t0 >= cpl[nxt] - 1e-9:
            saved[cpl[nxt]] = (snapshot(), g.val / total, now - t0)
            nxt += 1
        if now >= deadline:
            break
        if now - last_tr >= 1.0:
            traj.append((round(now - t0, 3), g.val / total)); last_tr = now
        it += 1
        U = _util()
        order = np.lexsort((rng.random(M), -U))
        if mode == 2:
            top = order[:kw[band]].tolist()
            tail = order[M - kw[band]:].tolist()
        else:
            top = order[band * k:(band + 1) * k].tolist()
            tail = order[M - (band + 1) * k:M - band * k].tolist()
        H = rnd.sample(top, min(q, len(top)))
        Sp = rnd.sample(tail, min(q, len(tail)))
        out = {}
        for m in H + Sp:
            out[m] = {s: dv(MX[m], s, -1) for s in MX[m]}
        # zombies on tail servers and their best targets (top 2 over Sp)
        zomb = {}
        zbest = {}
        for B in Sp:
            ob = orig[B]
            zl = [z for z, c in MX[B].items() if c > ob.get(z, 0)]
            zomb[B] = zl
            for z in zl:
                if z in zbest:
                    continue
                lst = []
                for C in Sp:
                    if allowed(z, C) and fits(z, C):
                        lst.append((dv(MX[C], z, 1), C))
                lst.sort(reverse=True)
                zbest[z] = lst[:2]
        best = eps
        mv = None
        for A in H:
            oA = out[A]
            mxA = MX[A]
            for B in Sp:
                if B == A:
                    continue
                mxB = MX[B]
                oB = out[B]
                al = sorted(((oA[s] + dv(mxB, s, 1), s) for s in mxA if allowed(s, B)), reverse=True)
                if not al:
                    continue
                # shift (hot A -> spare B)
                for gs, s in al:
                    if gs <= best:
                        break
                    if fits(s, B):
                        best = gs; mv = ('shift', s, A, B)
                        break
                # swap (s on A <-> u on B)
                bl = sorted(((oB[u] + dv(mxA, u, 1), u) for u in mxB if allowed(u, A)), reverse=True)
                if bl:
                    b0 = bl[0][0]
                    for gs, s in al:
                        if gs + b0 <= best:
                            break
                        for gu, u in bl:
                            if gs + gu <= best:
                                break
                            if u == s or not K.swap_fits(s, A, u, B):
                                continue
                            d = dv_swap(mxA, s, u) + dv_swap(mxB, u, s)
                            if d > best:
                                best = d; mv = ('swap', s, A, u, B)
                # replace (s: A -> B, zombie z: B -> C)
                zl = zomb[B]
                if zl:
                    zc = []
                    for z in zl:
                        for gz, C in zbest[z]:
                            if C != B and C != A:
                                zc.append((gz, z, C))
                                break
                    if zc:
                        zc.sort(reverse=True)
                        z0 = zc[0][0]
                        for gs, s in al:
                            if gs + z0 <= best:
                                break
                            for gz, z, C in zc:
                                if gs + gz <= best:
                                    break
                                if z == s or not _inout_fits(B, s, z):
                                    continue
                                d = oA[s] + dv_swap(mxB, z, s) + gz
                                if d > best:
                                    best = d; mv = ('replace', s, A, B, z, C)
        if mv is None:
            if mode == 2:
                if band < nb - 1:
                    band += 1
                else:
                    wraps_noimp += 1
            elif mode == 1:
                band += 1
                if band >= nb:
                    band = 0
                    if not imp_in_cycle:
                        wraps_noimp += 1
                    imp_in_cycle = False
            continue
        v_before = g.val
        if mv[0] == 'shift':
            _, s, A, B = mv
            _move(s, A, B)
        elif mv[0] == 'swap':
            _, s, A, u, B = mv
            K.apply(s, A, -1, log=False); K.apply(u, B, -1, log=False)
            K.apply(s, B, 1, log=False); K.apply(u, A, 1, log=False)
            K.resum(A); K.resum(B)
        else:
            _, s, A, B, z, C = mv
            K.apply(z, B, -1, log=False); K.apply(z, C, 1, log=False)
            K.apply(s, A, -1, log=False); K.apply(s, B, 1, log=False)
            K.resum(A); K.resum(B); K.resum(C)
        got = g.val - v_before
        if abs(got - best) > 1e-6 * max(1.0, abs(best)):
            mism += 1            # predicted vs applied gain (should stay 0; the applied value is exact either way)
        imp += 1
        acc[mv[0]] += 1
        band_imp[band] = band_imp.get(band, 0) + 1
        imp_in_cycle = True
        band = 0
    traj.append((round(time.time() - t0, 3), g.val / total))
    return dict(iters=it, improved=imp, accepted=acc, band_improvements=band_imp, k=k, q=q, n_bands=nb,
                full_cycles_without_improvement=wraps_noimp, final_band=band, delta_mismatch=mism), traj, saved


def snapshot():
    MX = K.G.MX
    a = np.array([(s, m, c) for m in range(len(MX)) for s, c in MX[m].items() if c > 0], dtype=np.int64)
    return a[np.lexsort((a[:, 1], a[:, 0]))]


def _worker(conn, I, wseed, deadline, t0, cps, o, orig):
    try:
        c0 = time.process_time()
        stats, traj, saved = search(I, wseed, deadline, t0, cps, o, orig)
        res = dict(val=K.G.val, coo=snapshot(), stats=stats, traj=traj, saved=saved, seed=wseed)
        res['cpu'] = time.process_time() - c0
        conn.send(('ok', res))
    except Exception:
        import traceback
        conn.send(('err', traceback.format_exc()))
    conn.close()


# ================================================================== driver
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--inst', required=True)
    ap.add_argument('--T', type=float, required=True)
    ap.add_argument('--P', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='lv')
    ap.add_argument('--cps', default='10,30,60,120,300,600')
    ap.add_argument('--out', required=True)
    ap.add_argument('--opts', default='{}', help='json overrides of %s' % DEF)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    o = dict(DEF); o.update(json.loads(a.opts)); options.known(o, DEF, '--opts')
    name = '%s_lv_T%d_P%d_s%d%s' % (os.path.basename(a.inst).replace('.json', ''), a.T, a.P, a.seed,
                                    ('_' + a.tag) if a.tag else '')
    final = os.path.join(a.out, name + '.json')
    if os.path.exists(final):
        print('already done, nothing was run: %s exists. To run again, delete it or choose another --out or --tag.' % final); return
    I = core.load(a.inst)
    load1 = os.getloadavg()
    cg0 = cg_stat()
    t0 = time.time()
    cpu0 = time.process_time()
    deadline = t0 + a.T
    st, cst = cawfd(I, seed=a.seed, dsel=int(o['d']))
    t_constr = time.time() - t0
    cpu_constr = time.process_time() - cpu0
    _, ratio0 = affinity(I, st.coo())
    orig = [dict(d) for d in st.mx]                       # x0 for zombies (A12)
    K.setup(I, st)
    g = K.G
    g.C0a = I.cap[:, 0].copy(); g.C1a = I.cap[:, 1].copy()
    g.cm0, g.cm1 = (float(v) for v in I.cap.max(axis=0))
    sst = sweep(I, deadline, float(o['thr']))
    ratio_sweep = g.val / I.total
    cps = [float(c) for c in a.cps.split(',') if float(c) <= a.T]
    seeds = [a.seed * 100 + k for k in range(a.P)]
    if a.P == 1:
        c0 = time.process_time()
        stats, traj, saved = search(I, seeds[0], deadline, t0, cps, o, orig)
        results = [dict(val=g.val, coo=snapshot(), stats=stats, traj=traj, saved=saved, seed=seeds[0],
                        cpu=time.process_time() - c0)]
    else:
        ctx = mp.get_context('fork')
        procs, conns = [], []
        for ws in seeds:
            r, w = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_worker, args=(w, I, ws, deadline, t0, cps, o, orig), daemon=True)
            p.start(); w.close()
            procs.append(p); conns.append(r)
        results = []
        for r in conns:
            kind, res = r.recv()
            if kind != 'ok':
                raise RuntimeError('worker failed:\n' + res)
            results.append(res)
        for p in procs:
            p.join()
    bi = int(np.argmax([r['val'] for r in results]))
    best = results[bi]
    wall = time.time() - t0
    coo = best['coo']
    aff, ratio = affinity(I, coo)
    chk = check(I, coo)
    cg1 = cg_stat()
    cpu_master = time.process_time() - cpu0
    cpu_workers = [float(r['cpu']) for r in results] if a.P > 1 else []
    cpu_search = (cpu_master - cpu_constr) + sum(cpu_workers)
    stats = best['stats']
    extra = dict(cst)
    extra.update(sst)
    extra.update(ratio_after_cawfd=ratio0, ratio_after_sweep=ratio_sweep, best_worker=bi, best_worker_seed=best['seed'],
                 worker_seeds=seeds, worker_ratios=[r['val'] / I.total for r in results],
                 worker_iters=[r['stats']['iters'] for r in results],
                 worker_improved=[r['stats']['improved'] for r in results],
                 best_worker_stats=stats, cpu_workers=cpu_workers, cpu_master=cpu_master)
    meta = dict(inst=I.name, method='lv', start='cawfd', T=a.T, P=a.P, seed=a.seed, k=None, sub_tl=None,
                opts=o, tag=a.tag, ratio=ratio, ratio_tracked=best['val'] / I.total, feasible=chk, wall=wall,
                t_construct=t_constr, cpu_construct=cpu_constr, cpu_search=cpu_search,
                core_seconds=cpu_constr + cpu_search,
                iters=int(sum(r['stats']['iters'] for r in results)),
                improved=int(sum(r['stats']['improved'] for r in results)), start_ratio=ratio0,
                loadavg_start=load1, loadavg_end=os.getloadavg(),
                cg_throttled_usec=(cg1.get('throttled_usec', 0) - cg0.get('throttled_usec', 0)) if cg0 else None,
                cg_usage_usec=(cg1.get('usage_usec', 0) - cg0.get('usage_usec', 0)) if cg0 else None,
                maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                traj=best['traj'], extra=extra, host_time=time.strftime('%Y-%m-%d %H:%M:%S'))
    cpm = {}
    for cp in cps:
        cand = [r['saved'][cp] for r in results if cp in r['saved']]
        if not cand:
            continue
        ccoo, tr, el = max(cand, key=lambda x: x[1])
        ca, cr = affinity(I, ccoo)
        cpm[str(int(cp))] = dict(ratio=cr, tracked=tr, elapsed=el, feasible=check(I, ccoo)['feasible'])
        np.savez_compressed(os.path.join(a.out, name + '_cp%d.npz' % int(cp)), coo=ccoo)
    meta['checkpoints'] = cpm
    np.savez_compressed(os.path.join(a.out, name + '.npz'), coo=coo)
    with open(final + '.tmp', 'w') as f:
        json.dump(meta, f, indent=1, default=float)
    os.replace(final + '.tmp', final)
    print(json.dumps({k: meta[k] for k in ('inst', 'method', 'T', 'P', 'seed', 'start_ratio', 'ratio', 'wall',
                                           'core_seconds', 'iters', 'improved')}, default=float))
    print('after_sweep %.6f  fallback %d  sweep %s' % (ratio_sweep, cst['cawfd_fallback'],
                                                      {k: v for k, v in sst.items()}))
    print('feasible', chk)


if __name__ == '__main__':
    main()
