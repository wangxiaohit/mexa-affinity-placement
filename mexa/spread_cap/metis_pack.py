"""METIS partition-then-pack baseline.

usage: python metis_pack.py --inst PATH --T 60 --seed S --P 8 --out DIR --tag metis
Output: <out>/<inst>_metis_T<T>_P<P>_s<seed>_<tag>.json and .npz (coo), same fields as run.py / lv2019.py, plus
extra.{g_tried, by_g, best_try (full record incl. time per step and fallback counts), try_ratios (one row per try,
columns in try_cols), time_totals, count_totals, tries_full_first200}. Checkpoint placements <name>_cp<t>.npz as
in lv2019.py. METIS_VERBOSE=1 prints stage times per try to stderr.

Family: "partition the service (call) graph into k parts with a balanced k-way graph partitioner, map each part to a
group of machines, then pack each part inside its group". No local search after packing; the budget T is spent on
independent partition-then-pack tries (group sizes g, METIS seeds, k-way vs recursive bisection, chain weight) and
the best feasible placement is kept.

Clock: starts after core.load (as run.py / lv2019.py); everything below, including graph construction, METIS,
packing, repair and scoring, counts against T.

Design choices (D1..D12). Choices marked [trial] were settled on single tries of M1, M2, M3, H22_1 (T=1, P=1,
g = 8 and 32); each change made the baseline stronger, none was tuned per instance.
  D1  Partitioner. METIS 5 from the library bundled in pymetis (pymetis 2025.2.2, licence MIT AND Apache-2.0: pymetis
      MIT, bundled METIS Apache-2.0). pymetis.part_graph passes only ONE balancing constraint (a 2-column vertex
      weight list is silently read as ncon = 1; tested), so we call the exported METIS_PartGraphKway /
      METIS_PartGraphRecursive symbols of pymetis' extension module through ctypes with ncon constraints, tpwgts
      (nparts x ncon) and ubvec (ncon). idx_t = int64 and real_t = float32 in that build (self-test at import on a
      graph that only a true 2-constraint partition balances; float64 real_t gives METIS_ERROR_INPUT).
      Options: objtype = edge cut, ncuts = 1, niter = 10 (METIS defaults), seed per try. k-way and recursive
      bisection are both tried (D10): k-way met the CPU balance worse on M2 [trial].
  D2  Compatibility. Machines and services are split into components = connected components of the bipartite graph
      (compatibility class <-> machines it allows; a '*' class allows all). Each component is grouped, partitioned
      and packed on its own. Traffic between components can never be realised (no common machine) and is dropped.
      M1: 25 components (its compatibility lists are disjoint); all other instances: one component. If classes
      inside one component overlapped only partly (not the case in our instances), a service whose part lands on a
      group it may not use would go to the overflow step (D8), counted as compat_overflow.
  D3  Machine groups (per component, for a given g). Machines are bucketed by type (identical (CPU, mem) capacity).
      Each type with n_t machines gives floor(n_t / g) groups of g identical machines. The remainders of all types
      are pooled, sorted by normalised size, and cut into consecutive groups of g (mixed types, similar sizes); a
      final piece smaller than g/2 is merged into the previous group. k = number of groups. k = 1 => no partitioning
      (the whole component is packed as one group; happens for small M1 components).
  D4  Large services (chunking). A service whose total demand d_s*req_s exceeds alpha = 0.25 of
      the smallest group capacity (either resource) is split into n_s = ceil(max_r demand_r / (alpha * mincap_r))
      chunks of near-equal container counts (n_s <= d_s). Choosing g large enough instead is not possible: the
      largest service needs 335 (F21) / 61 (M2) machines. alpha = 0.25 keeps every METIS vertex at most a quarter of
      a part so the balance stays reachable.
  D5  Edge weights. For a service pair (s, t) with aggregated undirected call weight w (core I.adj, self pairs
      dropped; a self pair scores 1 whatever the placement), chunk a of s covers the fraction interval
      [A_a, A_{a+1}) of s's containers (cumulative counts / d_s), likewise for t; chunk a and chunk b get an edge of
      weight w * |overlap of their intervals| (aligned overlap). The pair's edges sum to w, there are at most
      n_s + n_t - 1 of them, and the cut of this graph is exactly the traffic share that no packing of the
      partition can realise (see part_bound). Unchunked pairs get one edge of weight w.
      Chunks of one service are linked in a chain (chunk a -- chunk a+1). This edge carries no objective value by
      itself; it keeps a large service in few parts so its partners can follow it. Its weight is a try variant
      (D10): chain = 1 -> (traffic of s inside the component) / n_s, i.e. comparable to one chunk's partner edges;
      chain = 0 -> weight 1 after integer scaling (tie-breaker only).
      Float weights are scaled to integers: round(1e6 * w / max w), at least 1.
  D6  Balance. Vertex weight per resource = containers of the vertex * req, scaled to round(1e9 * share), at least 1.
      tpwgts[p, r] = group p capacity of r / component capacity of r. Only resources that can bind are balanced:
      those with occupancy >= 0.6 (M1-M4: CPU only, memory is 0.28-0.42 full; F21/H22: CPU and memory) [trial: on
      M2 balancing memory too left CPU 1.27x over target and pushed 11.7k containers to overflow; CPU only: 2.4k].
      ubvec_r = clip(1 + (cap_r / demand_r - 1) / 2, 1.001, 2): half of the resource's headroom (H22: CPU 0.97 ->
      1.0155, memory 0.90 -> 1.055). If METIS fails or a component has no more vertices than parts, vertices are
      assigned in greedy order to the group with the most remaining normalised capacity (metis_fallback).
  D7  Packing in a group. Parts are merged back to services (container count of each service in the
      part). Order: the part's service pairs by call weight, heaviest first; of each pair the service with fewer
      containers goes first and the other follows it; services with no partner in the part come last, largest
      total demand first (first-fit-decreasing spirit). [trial: greedy.prim_order as the order lost most of the
      partition's value: H22_1 0.50 -> 0.74-0.78 with the pair order; the heaviest H22_1 pair, d = 6 and 2, scored
      0.33 because the d = 6 service was spread on 6 machines before its partner came.]
      Each container goes to the group machine with the largest marginal affinity gain w.r.t. containers already
      placed (the concave gain and heap of greedy.greedy, restricted to the group's machines). With no positive
      gain it goes to the group machine with the largest normalised free capacity (greedy.py's rule, 'spread').
      Option variants=['consol'] (fill the machine that already holds most of the service) exists but is off: it
      fragments capacity (H22_1: 4.9k overflow containers, repair does not finish in time) [trial].
      Capacity uses a 1e-6 slack (scaled units) against float drift. A container that fits on no machine of its
      group goes to the overflow list.
  D8  Overflow. Overflow containers, largest first (dominant share of the largest machine), are placed on ANY
      allowed machine of the instance: largest marginal affinity gain first (machines hosting partners), else the
      largest normalised free capacity. Containers that fit nowhere go to greedy.repair (bounded ejection repair,
      all machines), one container per call (max 20000 ejection steps each) so the deadline can be checked between
      calls. Counts: overflow (left the group), overflow_gain, overflow_free, repair_in (sent to greedy.repair).
  D9  Exactness guard (as lv2019): every machine is re-summed in core.check order (vent_kern.exact_ok); a machine
      that fails loses its largest containers to greedy.repair (count guard_evict). A try whose repair fails is
      infeasible and is never selected.
  D10 Tries. Try t uses g = gs[t mod |gs|] with gs = (16, 8, 32, 4, 64, 128, 256) restricted to g <= M/2 (M3:
      16, 8, 32, 4; M1-M4, F21, H22: all seven), round r = t div |gs|, partitioner = (k-way, recursive)[r mod 2],
      chain = (1, 0)[(r div 2) mod 2], METIS seed = 1000*seed + t. g = 128, 256 extend the range 4..64 because
      on M2 the partition bound (D5) grows with g (0.35 at g = 8, 0.54 at g = 32) and g = 256 gave the best try;
      g = 512 / 1024 were worse there (best 0.616 / 0.625 vs 0.664 at 256, T=20 P=2) [trial]. P forked workers (fork,
      as lv2019) run tries t = w, w+P, w+2P, ... until the deadline; graphs are cached per (component, g, chain)
      inside a worker. A worker skips a try that its slowest earlier try of that g says cannot finish; a running
      try is abandoned at the deadline, except worker 0's first try (so a result always exists; the run then
      reports wall > T). The best feasible try (largest exact affinity) is returned.
  D11 Not part of this family and not added: swaps / local search after packing. The instance's x0 is ignored
      (built from empty, like lv2019's CA-WFD).
  D12 traj = best-so-far ratio over try finish times (all workers). checkpoints = best try finished by each
      checkpoint time. part_bound (per try) = sum_pairs w * sum_p min(share of s in part p, share of t in part p)
      / total: the most any packing of that partition can reach (diagnostic).
"""
import argparse, os, sys, time, json, resource, math, heapq, ctypes
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, options
from core import State, affinity, check
import greedy as GR
from vent_kern import exact_ok

VERB = bool(os.environ.get('METIS_VERBOSE'))


def _v(*a):
    if VERB:
        print('[%.2f]' % time.time(), *a, file=sys.stderr, flush=True)


DEF = dict(gs=[16, 8, 32, 4, 64, 128, 256], alpha=0.25, ub_min=1.001, ub_max=2.0, variants=['spread'],
           chains=[1.0, 0.0], rtypes=['kway', 'rb'], niter=10, ncuts=1, eps=1e-6, ew_scale=1e6, vw_scale=1e9,
           cons='binding', bind_thr=0.6, rep_iter=20000, order='pairs')


def cg_stat():
    try:
        d = {}
        for line in open('/sys/fs/cgroup/cpu.stat'):
            k, v = line.split()
            d[k] = int(v)
        return d
    except Exception:
        return {}


class _Abort(Exception):
    pass


# ================================================================== METIS through ctypes (D1)
_LIB = None
_P = ctypes.c_void_p


def _lib():
    global _LIB
    if _LIB is None:
        import pymetis._internal as PI
        if PI._idx_type_width() != 64:
            raise RuntimeError('expected 64-bit idx_t in pymetis build')
        lib = ctypes.CDLL(PI.__file__)
        lib.METIS_PartGraphKway.restype = ctypes.c_int
        lib.METIS_PartGraphRecursive.restype = ctypes.c_int
        lib.METIS_SetDefaultOptions.restype = ctypes.c_int
        _LIB = (lib, PI.options_indices)
        # self-test: 2 constraints, float32 real_t; parts must balance BOTH constraints
        n = 4
        xadj = [0]; adj = []
        for i in range(n):
            adj += [j for j in range(n) if j != i]; xadj.append(len(adj))
        st, _, part = metis_kway(2, np.array(xadj), np.array(adj), np.ones(len(adj), np.int64),
                                 np.array([[10, 1], [10, 1], [1, 10], [1, 10]]), np.full((2, 2), 0.5),
                                 np.array([1.05, 1.05]), 1)
        if st != 1 or part[0] == part[1] or part[2] == part[3]:
            raise RuntimeError('METIS ctypes self-test failed: %s %s' % (st, part))
    return _LIB


def metis_kway(nparts, xadj, adjncy, adjwgt, vwgt, tpwgts, ubvec, seed, niter=10, ncuts=1, rtype='kway'):
    """vwgt (n, ncon) int; tpwgts (nparts, ncon) float; ubvec (ncon,). Returns (status, edgecut, part).
    rtype 'kway' = METIS_PartGraphKway, 'rb' = METIS_PartGraphRecursive (same signature)."""
    lib, oi = _LIB if _LIB is not None else _lib()
    fn = lib.METIS_PartGraphKway if rtype == 'kway' else lib.METIS_PartGraphRecursive
    n = len(xadj) - 1
    ncon = vwgt.shape[1]
    i64 = lambda a: np.ascontiguousarray(a, dtype=np.int64)
    xadj = i64(xadj)
    adjncy = i64(adjncy) if len(adjncy) else np.zeros(1, np.int64)
    adjwgt = i64(adjwgt) if len(adjwgt) else np.ones(1, np.int64)
    vw = i64(vwgt.reshape(-1))
    tp = tpwgts.astype(np.float64)
    tp = tp / tp.sum(axis=0, keepdims=True)
    tp = np.ascontiguousarray(tp.reshape(-1), dtype=np.float32)
    ub = np.ascontiguousarray(ubvec, dtype=np.float32)
    opt = np.zeros(40, np.int64)                     # METIS_NOPTIONS = 40
    lib.METIS_SetDefaultOptions(opt.ctypes.data_as(_P))
    opt[oi.SEED] = int(seed) % (2 ** 31 - 1)
    opt[oi.OBJTYPE] = 0                              # METIS_OBJTYPE_CUT
    opt[oi.NITER] = int(niter)
    opt[oi.NCUTS] = int(ncuts)
    opt[oi.NUMBERING] = 0
    nv = ctypes.c_int64(n); nc = ctypes.c_int64(ncon); npt = ctypes.c_int64(nparts); obj = ctypes.c_int64(0)
    part = np.zeros(n, np.int64)
    r = fn(ctypes.byref(nv), ctypes.byref(nc), xadj.ctypes.data_as(_P),
                                adjncy.ctypes.data_as(_P), vw.ctypes.data_as(_P), None, adjwgt.ctypes.data_as(_P),
                                ctypes.byref(npt), tp.ctypes.data_as(_P), ub.ctypes.data_as(_P),
                                opt.ctypes.data_as(_P), ctypes.byref(obj), part.ctypes.data_as(_P))
    return int(r), int(obj.value), part


# ================================================================== components (D2) and groups (D3)
def components(I):
    if not I.has_compat:
        return [(np.arange(I.S), np.arange(I.M))]
    G = len(I.callowed)
    par = list(range(G + I.M))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            par[a] = b
    for g, a in enumerate(I.callowed):
        ms = range(I.M) if a is None else np.flatnonzero(a).tolist()
        for m in ms:
            union(g, G + m)
    used_g = set(I.cgroup.tolist())
    comp = {}
    for g in used_g:
        comp.setdefault(find(g), [[], []])
    for s in range(I.S):
        comp[find(int(I.cgroup[s]))][0].append(s)
    for m in range(I.M):
        r = find(G + m)
        if r in comp:
            comp[r][1].append(m)
    out = [(np.array(sv, np.int64), np.array(ms, np.int64)) for sv, ms in comp.values() if sv and ms]
    out.sort(key=lambda c: -len(c[1]))
    return out


def make_groups(I, mach, g):
    cm = I.cap.max(axis=0)
    types = {}
    for m in mach.tolist():
        types.setdefault((float(I.cap[m, 0]), float(I.cap[m, 1])), []).append(m)
    groups, rest = [], []
    for key in sorted(types, key=lambda t: (-len(types[t]), t)):
        ms = types[key]
        nf = len(ms) // g
        for i in range(nf):
            groups.append(ms[i * g:(i + 1) * g])
        rest += ms[nf * g:]
    rest.sort(key=lambda m: (I.cap[m, 0] / cm[0] + I.cap[m, 1] / cm[1], m))
    for i in range(0, len(rest), g):
        piece = rest[i:i + g]
        if len(piece) >= g / 2 or not groups:
            groups.append(piece)
        else:
            groups[-1] = groups[-1] + piece
    return [np.array(x, np.int64) for x in groups]


# ================================================================== graph (D4-D6)
def build_graph(I, Sc, groups, o, chainf):
    t0 = time.time()
    Gcap = np.array([I.cap[gm].sum(axis=0) for gm in groups])
    lim = o['alpha'] * Gcap.min(axis=0)
    d = I.d[Sc]
    D = d[:, None] * I.req[Sc]
    nch = np.ceil((D / lim).max(axis=1)).astype(np.int64)
    nch = np.maximum(nch, np.ceil(d / (min(len(gm) for gm in groups) * I.ucap[Sc])).astype(np.int64))  # a chunk never exceeds what the smallest group may hold
    nch = np.clip(nch, 1, d)
    nv = int(nch.sum())
    vstart = np.zeros(len(Sc) + 1, np.int64); vstart[1:] = np.cumsum(nch)
    v_svc = np.repeat(Sc, nch)
    v_cnt = np.empty(nv, np.int64)
    cum = {}
    loc = {int(s): i for i, s in enumerate(Sc.tolist())}
    for i, s in enumerate(Sc.tolist()):
        n, dd = int(nch[i]), int(d[i])
        sz = dd // n + (np.arange(n) < dd % n)
        v_cnt[vstart[i]:vstart[i + 1]] = sz
        if n > 1:
            c = np.zeros(n + 1); c[1:] = np.cumsum(sz) / dd
            cum[i] = c
    eu, ev, ew = [], [], []
    inc = np.zeros(len(Sc))
    su, sv, sw = [], [], []   # single-edge pairs, vectorised
    for i, s in enumerate(Sc.tolist()):
        for t, w in I.adj[s].items():
            if t <= s:
                continue
            j = loc.get(t)
            if j is None:
                continue
            inc[i] += w; inc[j] += w
            if nch[i] == 1 and nch[j] == 1:
                su.append(vstart[i]); sv.append(vstart[j]); sw.append(w)
                continue
            ci = cum.get(i, np.array([0.0, 1.0])); cj = cum.get(j, np.array([0.0, 1.0]))
            b = np.union1d(ci, cj)
            ln = np.diff(b)
            mid = (b[:-1] + b[1:]) / 2
            keep = ln > 1e-12
            ia = np.searchsorted(ci, mid[keep], side='right') - 1
            ib = np.searchsorted(cj, mid[keep], side='right') - 1
            eu.append(vstart[i] + ia); ev.append(vstart[j] + ib); ew.append(w * ln[keep])
    chain_u, chain_v, chain_w = [], [], []
    for i in cum:
        n = int(nch[i])
        a = vstart[i] + np.arange(n - 1)
        chain_u.append(a); chain_v.append(a + 1)
        chain_w.append(np.full(n - 1, chainf * inc[i] / n))
    U = np.concatenate([np.array(su, np.int64)] + eu + chain_u) if (su or eu or chain_u) else np.zeros(0, np.int64)
    V = np.concatenate([np.array(sv, np.int64)] + ev + chain_v) if (sv or ev or chain_v) else np.zeros(0, np.int64)
    Wf = np.concatenate([np.array(sw, float)] + ew + chain_w) if (sw or ew or chain_w) else np.zeros(0)
    if len(Wf):
        mx = Wf.max()
        if mx > 0:
            Wi = np.maximum(1, np.rint(Wf / mx * o['ew_scale'])).astype(np.int64)
        else:                                    # only tie-break chain edges
            Wi = np.ones(len(Wf), np.int64)
        uu = np.concatenate([U, V]); vv = np.concatenate([V, U]); ww = np.concatenate([Wi, Wi])
        key = uu * nv + vv
        uk, inv = np.unique(key, return_inverse=True)
        wsum = np.bincount(inv, weights=ww).astype(np.int64)
        uu = uk // nv; vv = uk % nv
        xadj = np.zeros(nv + 1, np.int64); xadj[1:] = np.cumsum(np.bincount(uu, minlength=nv))
        adjncy, adjwgt = vv, wsum
    else:
        xadj = np.zeros(nv + 1, np.int64); adjncy = np.zeros(0, np.int64); adjwgt = np.zeros(0, np.int64)
    vwf = v_cnt[:, None] * I.req[v_svc]
    vw = np.maximum(1, np.rint(vwf / vwf.sum(axis=0) * o['vw_scale'])).astype(np.int64)
    occ = D.sum(axis=0) / Gcap.sum(axis=0)
    ub = np.clip(1 + (1 / occ - 1) / 2, o['ub_min'], o['ub_max'])
    tp = Gcap / Gcap.sum(axis=0)
    if o['cons'] == 'binding':                   # balance only resources that can bind
        ci = [r for r in range(2) if occ[r] >= o['bind_thr']] or [int(np.argmax(occ))]
        vw, tp, ub = vw[:, ci], tp[:, ci], ub[ci]
    return dict(nv=nv, v_svc=v_svc, v_cnt=v_cnt, xadj=xadj, adjncy=adjncy, adjwgt=adjwgt, vw=vw, vwf=vwf,
                tp=tp, ub=ub, occ=occ, Gcap=Gcap, n_chunked=int((nch > 1).sum()),
                n_edges=int(len(adjncy) // 2), t_build=time.time() - t0)


def fallback_assign(I, gr, rank):
    """D6 fallback: vertices in greedy order -> group with the most remaining normalised capacity."""
    Gcap = gr['Gcap']; cm = I.cap.max(axis=0)
    free = Gcap.astype(float).copy()
    part = np.zeros(gr['nv'], np.int64)
    for v in np.argsort(rank[gr['v_svc']], kind='stable'):
        sc = (free / cm).min(axis=1)
        p = int(np.argmax(sc))
        part[v] = p
        free[p] -= gr['vwf'][v]
    return part


# ================================================================== packing (D7, D8)
class Ctx:
    def __init__(self, I, o, comps, rank, order):
        self.I, self.o, self.comps, self.rank, self.order = I, o, comps, rank, order
        self.groups = {}
        self.graphs = {}
        self.cm = I.cap.max(axis=0)
        self.size = (I.req / self.cm).max(axis=1)
        self.dl = I.d.tolist()

    def get_groups(self, ci, g):
        k = (ci, g)
        if k not in self.groups:
            self.groups[k] = make_groups(self.I, self.comps[ci][1], g)
        return self.groups[k]

    def get_graph(self, ci, g, chainf):
        k = (ci, g, chainf)
        if k not in self.graphs:
            self.graphs[k] = build_graph(self.I, self.comps[ci][0], self.get_groups(ci, g), self.o, chainf)
        return self.graphs[k]


def ratio_of(I, st, dl):
    tot = 0.0
    sx = st.sx
    for a, b, w in zip(I.pi.tolist(), I.pj.tolist(), I.pw.tolist()):
        A, B = sx[a], sx[b]
        da, db = dl[a], dl[b]
        if len(A) > len(B):
            A, B, da, db = B, A, db, da
        acc = 0.0
        for m, c in A.items():
            c2 = B.get(m)
            if c2:
                acc += min(c / da, c2 / db)
        tot += w * acc
    return tot / I.total


def part_bound(I, plan, dl):
    """Largest ratio any packing can reach for this partition: pair (s,t) scores at most
    sum_p min(share of s in part p, share of t in part p) (diagnostic, not used by the method)."""
    sh = [dict() for _ in range(I.S)]
    for p, (_, items) in enumerate(plan):
        for s, c in items:
            sh[s][p] = sh[s].get(p, 0) + c
    tot = 0.0
    for a, b, w in zip(I.pi.tolist(), I.pj.tolist(), I.pw.tolist()):
        A, B = sh[a], sh[b]
        da, db = dl[a], dl[b]
        if len(A) > len(B):
            A, B, da, db = B, A, db, da
        acc = 0.0
        for p, c in A.items():
            c2 = B.get(p)
            if c2:
                acc += min(c / da, c2 / db)
        tot += w * acc
    return tot / I.total


def pair_order(I, items, size):
    """D7 order: intra-group pairs by call weight (heaviest first); of each pair the endpoint with fewer
    containers in the group is placed first, so the larger one follows it through the gain heap. Services without
    a partner in the group come last, largest total demand first."""
    cnt = dict(items)
    pairs = []
    for s in cnt:
        for t, w in I.adj[s].items():
            if t > s and t in cnt:
                pairs.append((w, s, t))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    seen = set()
    out = []
    for w, s, t in pairs:
        a, b = (s, t) if (cnt[s], size[s], s) <= (cnt[t], size[t], t) else (t, s)
        for u in (a, b):
            if u not in seen:
                seen.add(u); out.append((u, cnt[u]))
    rest = sorted((s for s in cnt if s not in seen), key=lambda s: (-size[s] * cnt[s], s))
    out += [(s, cnt[s]) for s in rest]
    return out


def pack_group(ctx, st, gm, items, variant, cnt, deadline, may_abort):
    I, eps = ctx.I, ctx.o['eps']
    cm0, cm1 = float(ctx.cm[0]), float(ctx.cm[1])
    cap = I.cap
    used = st.used
    capg = cap[gm]
    gl = gm.tolist()
    gset = set(gl)
    overflow = []
    if ctx.o['order'] == 'pairs':
        items = pair_order(I, items, ctx.size)
    for s, c in items:
        if may_abort and time.time() > deadline:
            raise _Abort()
        a = I.callowed[I.cgroup[s]]
        allow = None if a is None else a[gm]
        if allow is not None and not allow.any():
            overflow.extend([s] * c); cnt['compat_overflow'] += c
            continue
        d = ctx.dl[s]
        r0, r1 = float(I.req[s, 0]), float(I.req[s, 1])
        cand = {}
        for t, w in I.adj[s].items():
            sxt = st.sx[t]
            if not sxt:
                continue
            dt = ctx.dl[t]
            if len(sxt) <= len(gl):
                for m, ct in sxt.items():
                    if m in gset:
                        cand.setdefault(m, []).append((ct / dt, w))
            else:
                for m in gl:
                    ct = sxt.get(m)
                    if ct:
                        cand.setdefault(m, []).append((ct / dt, w))
        heap = []
        for m, lst in cand.items():
            if a is not None and not a[m]:
                continue
            gn = GR.marginal(lst, st.mx[m].get(s, 0), d)
            if gn > 0:
                heap.append((-gn, m))
        heapq.heapify(heap)
        placed = 0
        while placed < c and heap:
            _, m = heapq.heappop(heap)
            u = used[m]
            if st.mx[m].get(s, 0) >= I.ucapl[s]:
                continue
            if u[0] + r0 > cap[m, 0] - eps or u[1] + r1 > cap[m, 1] - eps:
                continue
            st.add(s, m, 1); placed += 1
            g2 = GR.marginal(cand[m], st.mx[m][s], d)
            if g2 > 0:
                heapq.heappush(heap, (-g2, m))
        cnt['in_group_gain'] += placed
        rem = c - placed
        if rem == 0:
            continue
        uc = I.ucapl[s]
        notfull = np.array([st.mx[m].get(s, 0) < uc for m in gl], dtype=bool)
        assert variant != 'consol' or uc >= d
        if variant == 'consol':
            cur = np.array([st.mx[m].get(s, 0) for m in gl], dtype=float)
        while rem > 0:
            ug = used[gm]
            f0 = capg[:, 0] - ug[:, 0] - r0
            f1 = capg[:, 1] - ug[:, 1] - r1
            ok = (f0 >= eps) & (f1 >= eps) & notfull
            if allow is not None:
                ok &= allow
            if not ok.any():
                overflow.extend([s] * rem)
                break
            sc = np.minimum(f0 / cm0, f1 / cm1)
            if variant == 'consol' and (cur[ok] > 0).any():
                key = np.where(ok, cur, -1.0)
                best = np.flatnonzero(key == key.max())
                j = int(best[np.argmax(sc[best])])
                # as many as fit on that machine at once (same machine would be chosen again)
                n = int(min(rem, np.floor(min((f0[j] + r0 - eps) / r0 - 1e-9 if r0 > 0 else rem,
                                                  (f1[j] + r1 - eps) / r1 - 1e-9 if r1 > 0 else rem))))
                n = max(1, n)
            else:
                sc[~ok] = -np.inf
                j = int(np.argmax(sc))
                n = 1
            m = gl[j]
            st.add(s, m, n)
            notfull[j] = st.mx[m][s] < uc
            if variant == 'consol':
                cur[j] += n
            rem -= n
            cnt['in_group_free'] += n
    return overflow


def best_free_eps(I, st, s, cm, eps):
    f0 = I.cap[:, 0] - st.used[:, 0] - I.req[s, 0]
    f1 = I.cap[:, 1] - st.used[:, 1] - I.req[s, 1]
    ok = (f0 >= eps) & (f1 >= eps)
    a = I.callowed[I.cgroup[s]]
    if a is not None:
        ok &= a
    full = [m for m, c in st.sx[s].items() if c >= I.ucapl[s]]
    if full:
        ok[full] = False
    if not ok.any():
        return None
    sc = np.minimum(f0 / cm[0], f1 / cm[1])
    sc[~ok] = -np.inf
    return int(np.argmax(sc))


def place_overflow(ctx, st, pending, cnt, deadline, may_abort):
    I, eps = ctx.I, ctx.o['eps']
    pending = sorted(pending, key=lambda s: -ctx.size[s])
    to_repair = []
    for k, s in enumerate(pending):
        if may_abort and (k & 63) == 0 and time.time() > deadline:
            raise _Abort()
        a = I.callowed[I.cgroup[s]]
        d = ctx.dl[s]
        r = I.req[s]
        cand = {}
        for t, w in I.adj[s].items():
            dt = ctx.dl[t]
            for m, ct in st.sx[t].items():
                if a is None or a[m]:
                    cand.setdefault(m, []).append((ct / dt, w))
        best, bg = None, 0.0
        for m, lst in cand.items():
            if st.mx[m].get(s, 0) >= I.ucapl[s] or (st.used[m] + r > I.cap[m] - eps).any():
                continue
            gn = GR.marginal(lst, st.mx[m].get(s, 0), d)
            if gn > bg:
                best, bg = m, gn
        if best is not None:
            st.add(s, best, 1); cnt['overflow_gain'] += 1
            continue
        m = best_free_eps(I, st, s, ctx.cm, eps)
        if m is not None:
            st.add(s, m, 1); cnt['overflow_free'] += 1
            continue
        to_repair.append(s)
    return to_repair


def guard(ctx, st, seed):
    I = ctx.I
    ev = 0
    for rnd in range(3):
        pend = []
        for m in range(I.M):
            while st.mx[m] and not exact_ok(I, st.mx[m], m):
                s = max(st.mx[m], key=lambda t: ctx.size[t])
                st.add(s, m, -1); pend.append(s)
        if not pend:
            return ev
        ev += len(pend)
        GR.repair(I, st, pend, seed + 7 + rnd)
    return ev


def one_try(ctx, cfg, deadline, may_abort):
    I, o = ctx.I, ctx.o
    t_start = time.time()
    tm = dict(graph=0.0, metis=0.0, pack=0.0, overflow=0.0, repair=0.0, guard=0.0, score=0.0)
    cnt = dict(in_group_gain=0, in_group_free=0, overflow=0, compat_overflow=0, overflow_gain=0, overflow_free=0,
               repair_in=0, guard_evict=0, metis_fallback=0)
    info = dict(k=0, nv=0, n_edges=0, n_chunked=0, edgecut=0, metis_status=[], max_part_load=[0.0, 0.0])
    st = State(I)
    plan = []                                    # (group machines, items)
    for ci in range(len(ctx.comps)):
        Sc = ctx.comps[ci][0]
        t0 = time.time()
        groups = ctx.get_groups(ci, cfg['g'])
        k = len(groups)
        info['k'] += k
        if k == 1:
            tm['graph'] += time.time() - t0
            items = [(int(s), int(I.d[s])) for s in Sc[np.argsort(ctx.rank[Sc], kind='stable')]]
            plan.append((groups[0], items))
            continue
        gr = ctx.get_graph(ci, cfg['g'], cfg['chain'])
        tm['graph'] += time.time() - t0
        info['nv'] += gr['nv']; info['n_edges'] += gr['n_edges']; info['n_chunked'] += gr['n_chunked']
        t0 = time.time()
        part = None
        if gr['nv'] > k:
            status, cut, part = metis_kway(k, gr['xadj'], gr['adjncy'], gr['adjwgt'], gr['vw'], gr['tp'], gr['ub'],
                                           cfg['mseed'] + 7919 * ci, niter=o['niter'], ncuts=o['ncuts'],
                                           rtype=cfg['rtype'])
            info['metis_status'].append(status)
            if status != 1 or part.min() < 0 or part.max() >= k:
                part = None
            else:
                info['edgecut'] += cut
        if part is None:
            part = fallback_assign(I, gr, ctx.rank); cnt['metis_fallback'] += 1
        tm['metis'] += time.time() - t0
        load = np.zeros((k, 2))
        np.add.at(load, part, gr['vwf'])
        info['max_part_load'] = np.maximum(info['max_part_load'], (load / gr['Gcap']).max(axis=0)).tolist()
        key = part * I.S + gr['v_svc']
        uk, inv = np.unique(key, return_inverse=True)
        cc = np.bincount(inv, weights=gr['v_cnt']).astype(np.int64)
        pp, ss = uk // I.S, uk % I.S
        o2 = np.lexsort((ctx.rank[ss], pp))
        pp, ss, cc = pp[o2], ss[o2], cc[o2]
        bounds = np.searchsorted(pp, np.arange(k + 1))
        for p in range(k):
            a, b = bounds[p], bounds[p + 1]
            plan.append((groups[p], list(zip(ss[a:b].tolist(), cc[a:b].tolist()))))
    _v('partitioned: graph %.2f metis %.2f k %d nv %d edges %d chunked %d maxload %s' % (
        tm['graph'], tm['metis'], info['k'], info['nv'], info['n_edges'], info['n_chunked'], info['max_part_load']))
    t0 = time.time()
    info['part_bound'] = part_bound(I, plan, ctx.dl)
    tm['score'] += time.time() - t0
    t0 = time.time()
    pending = []
    for gm, items in plan:
        pending += pack_group(ctx, st, gm, items, cfg['variant'], cnt, deadline, may_abort)
    tm['pack'] = time.time() - t0
    cnt['overflow'] = len(pending)
    _v('try', cfg, 'graph %.2f metis %.2f pack %.2f overflow %d bound %.4f' % (
        tm['graph'], tm['metis'], tm['pack'], len(pending), info['part_bound']))
    t0 = time.time()
    ratio_pack = ratio_of(I, st, ctx.dl)
    tm['score'] += time.time() - t0
    t0 = time.time()
    to_repair = place_overflow(ctx, st, pending, cnt, deadline, may_abort) if pending else []
    tm['overflow'] = time.time() - t0
    cnt['repair_in'] = len(to_repair)
    _v('overflow placed in %.2f, to repair %d' % (tm['overflow'], len(to_repair)))
    ok_rep = True
    err = None
    t0 = time.time()
    if to_repair:
        # greedy.repair, one pending container per call (its ejection chain is resolved inside the call, at most
        # rep_iter steps), so the deadline can be checked between calls
        try:
            for k, s in enumerate(to_repair):
                if may_abort and time.time() > deadline:
                    raise _Abort()
                GR.repair(I, st, [s], cfg['mseed'] + k, max_iter=o['rep_iter'])
        except RuntimeError as e:
            ok_rep = False; err = str(e)
    tm['repair'] = time.time() - t0
    _v('repair %.2f ok=%s' % (tm['repair'], ok_rep))
    t0 = time.time()
    if ok_rep:
        try:
            cnt['guard_evict'] = guard(ctx, st, cfg['mseed'])
        except RuntimeError as e:
            ok_rep = False; err = 'guard: ' + str(e)
    tm['guard'] = time.time() - t0
    t0 = time.time()
    coo = st.coo()
    aff, ratio = affinity(I, coo)
    chk = check(I, coo)
    tm['score'] += time.time() - t0
    rec = dict(cfg, ratio=ratio, ratio_after_group_pack=ratio_pack, feasible=bool(chk['feasible'] and ok_rep),
               repair_error=err, t_total=time.time() - t_start, times=tm, counts=cnt, **info)
    return rec, coo


# ================================================================== workers (D10)
def cfg_of(t, gs, o, seed):
    nG = len(gs)
    r = t // nG
    nr, nc = len(o['rtypes']), len(o['chains'])
    return dict(t=t, g=int(gs[t % nG]), rtype=o['rtypes'][r % nr], chain=float(o['chains'][(r // nr) % nc]),
                variant=o['variants'][(r // (nr * nc)) % len(o['variants'])], mseed=int(seed) * 1000 + t)


def worker_loop(ctx, wi, P, gs, seed, deadline, t0, cps):
    _lib()
    c0 = time.process_time()
    recs = []
    best = None                     # (ratio, coo, finish_time)
    best_inf = None
    imps = []                       # (finish_elapsed, ratio, coo) improvements of the best feasible
    dur = {}
    t = wi
    while True:
        now = time.time()
        if now >= deadline:
            break
        may_abort = (wi != 0) or (best is not None)
        cfg = None
        if dur:
            for dt in range(len(gs)):          # first upcoming config whose expected duration fits
                c = cfg_of(t + dt * P, gs, ctx.o, seed)
                est = dur.get(c['g'], max(dur.values()))
                if now + est <= deadline:
                    cfg, t = c, t + dt * P
                    break
            if cfg is None:
                break
        else:
            cfg = cfg_of(t, gs, ctx.o, seed)
        try:
            rec, coo = one_try(ctx, cfg, deadline, may_abort)
        except _Abort:
            recs.append(dict(cfg, aborted=True, worker=wi, t_abort=round(time.time() - t0, 3)))
            break
        fin = time.time() - t0
        rec.update(worker=wi, finish=round(fin, 3))
        recs.append(rec)
        dur[cfg['g']] = max(dur.get(cfg['g'], 0.0), rec['t_total'])
        if rec['feasible']:
            if best is None or rec['ratio'] > best[0]:
                best = (rec['ratio'], coo, fin, cfg['t'])
                imps.append((fin, rec['ratio'], coo))
        elif best_inf is None or rec['ratio'] > best_inf[0]:
            best_inf = (rec['ratio'], coo, fin, cfg['t'])
        t += P
    keep = []                       # improvements needed for checkpoints + final
    for cp in cps:
        c = [x for x in imps if x[0] <= cp]
        if c:
            keep.append((cp, c[-1][0], c[-1][1], c[-1][2]))
    return dict(worker=wi, recs=recs, best=best, best_inf=best_inf, cps=keep, cpu=time.process_time() - c0)


def _worker(conn, ctx, wi, P, gs, seed, deadline, t0, cps):
    try:
        conn.send(('ok', worker_loop(ctx, wi, P, gs, seed, deadline, t0, cps)))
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
    ap.add_argument('--tag', default='metis')
    ap.add_argument('--cps', default='10,30,60,120,300,600')
    ap.add_argument('--out', required=True)
    ap.add_argument('--opts', default='{}', help='json overrides of %s' % DEF)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    o = dict(DEF); o.update(json.loads(a.opts)); options.known(o, DEF, '--opts')
    name = '%s_metis_T%d_P%d_s%d%s' % (os.path.basename(a.inst).replace('.json', ''), a.T, a.P, a.seed,
                                       ('_' + a.tag) if a.tag else '')
    final = os.path.join(a.out, name + '.json')
    if os.path.exists(final):
        print('already done, nothing was run: %s exists. To run again, delete it or choose another --out or --tag.' % final); return
    _lib()
    I = core.load(a.inst)
    load1 = os.getloadavg()
    cg0 = cg_stat()
    t0 = time.time()
    cpu0 = time.process_time()
    deadline = t0 + a.T
    comps = components(I)
    order = GR.prim_order(I)
    rank = np.empty(I.S, np.int64); rank[np.array(order, np.int64)] = np.arange(I.S)
    gs = [g for g in o['gs'] if g <= I.M // 2] or [max(1, I.M // 2)]
    ctx = Ctx(I, o, comps, rank, order)
    t_prep = time.time() - t0
    cps = [float(c) for c in a.cps.split(',') if float(c) <= a.T]
    if a.P == 1:
        results = [worker_loop(ctx, 0, 1, gs, a.seed, deadline, t0, cps)]
    else:
        mpc = mp.get_context('fork')
        procs, conns = [], []
        for wi in range(a.P):
            r, w = mpc.Pipe(duplex=False)
            p = mpc.Process(target=_worker, args=(w, ctx, wi, a.P, gs, a.seed, deadline, t0, cps), daemon=True)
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
    recs = sorted([x for r in results for x in r['recs']], key=lambda x: x.get('finish', 1e9))
    feas = [r['best'] for r in results if r['best'] is not None]
    if feas:
        bratio, coo, bfin, bt = max(feas, key=lambda x: x[0])
    else:
        bratio, coo, bfin, bt = max([r['best_inf'] for r in results if r['best_inf'] is not None], key=lambda x: x[0])
    wall = time.time() - t0
    aff, ratio = affinity(I, coo)
    chk = check(I, coo)
    cg1 = cg_stat()
    cpu_master = time.process_time() - cpu0
    cpu_workers = [float(r['cpu']) for r in results] if a.P > 1 else []
    done = [x for x in recs if not x.get('aborted')]
    traj, bsf, improved = [], -1.0, 0
    for x in done:
        if x['feasible'] and x['ratio'] > bsf:
            bsf = x['ratio']; improved += 1
            traj.append((x['finish'], bsf))
    first = done[0] if done else None
    keys_t = ['graph', 'metis', 'pack', 'overflow', 'repair', 'guard', 'score']
    keys_c = ['in_group_gain', 'in_group_free', 'overflow', 'compat_overflow', 'overflow_gain', 'overflow_free',
              'repair_in', 'guard_evict', 'metis_fallback']
    by_g = {}
    for x in done:
        e = by_g.setdefault(str(x['g']), dict(n=0, best=-1.0, mean=0.0, feasible=0, t_mean=0.0))
        e['n'] += 1; e['mean'] += x['ratio']; e['t_mean'] += x['t_total']; e['feasible'] += int(x['feasible'])
        if x['feasible']:
            e['best'] = max(e['best'], x['ratio'])
    for e in by_g.values():
        e['mean'] /= e['n']; e['t_mean'] /= e['n']
    best_rec = [x for x in done if x['t'] == bt][0]
    extra = dict(pymetis_version=__import__('pymetis').version, n_components=len(comps),
                 components=[(int(len(c[0])), int(len(c[1]))) for c in comps][:50], gs_order=gs, t_prep=t_prep,
                 g_tried=sorted({x['g'] for x in done}), n_tries=len(done), n_aborted=len(recs) - len(done),
                 n_feasible=sum(int(x['feasible']) for x in done), by_g=by_g,
                 best_try=best_rec, best_g=best_rec['g'], best_rtype=best_rec['rtype'],
                 best_chain=best_rec['chain'], best_variant=best_rec['variant'],
                 try_cols=['t', 'g', 'rtype', 'chain', 'variant', 'ratio', 'part_bound', 'feasible', 'overflow',
                           'repair_in', 't_total', 'finish', 'worker'],
                 try_ratios=[(x['t'], x['g'], x['rtype'], x['chain'], x['variant'], round(x['ratio'], 6),
                              round(x['part_bound'], 6), x['feasible'], x['counts']['overflow'],
                              x['counts']['repair_in'], round(x['t_total'], 3), x['finish'], x['worker'])
                             for x in done],
                 time_totals={k: sum(x['times'][k] for x in done) for k in keys_t},
                 count_totals={k: sum(x['counts'][k] for x in done) for k in keys_c},
                 tries_full_first200=recs[:200], cpu_workers=cpu_workers, cpu_master=cpu_master)
    cpu_search = cpu_master + sum(cpu_workers)
    meta = dict(inst=I.name, method='metis', start='metis', T=a.T, P=a.P, seed=a.seed, k=None, sub_tl=None,
                opts=o, tag=a.tag, ratio=ratio, ratio_tracked=bratio, feasible=chk, wall=wall,
                t_construct=bfin, cpu_construct=0.0, cpu_search=cpu_search, core_seconds=cpu_search,
                iters=len(done), improved=improved, start_ratio=(first['ratio'] if first else None),
                loadavg_start=load1, loadavg_end=os.getloadavg(),
                cg_throttled_usec=(cg1.get('throttled_usec', 0) - cg0.get('throttled_usec', 0)) if cg0 else None,
                cg_usage_usec=(cg1.get('usage_usec', 0) - cg0.get('usage_usec', 0)) if cg0 else None,
                maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                traj=traj, extra=extra, host_time=time.strftime('%Y-%m-%d %H:%M:%S'))
    cpm = {}
    for cp in cps:
        cand = [(fin, rr, cc) for r in results for (c, fin, rr, cc) in r['cps'] if c == cp]
        if not cand:
            continue
        fin, rr, ccoo = max(cand, key=lambda x: x[1])
        ca, cr = affinity(I, ccoo)
        cpm[str(int(cp))] = dict(ratio=cr, tracked=rr, elapsed=fin, feasible=check(I, ccoo)['feasible'])
        np.savez_compressed(os.path.join(a.out, name + '_cp%d.npz' % int(cp)), coo=ccoo)
    meta['checkpoints'] = cpm
    np.savez_compressed(os.path.join(a.out, name + '.npz'), coo=coo)
    with open(final + '.tmp', 'w') as f:
        json.dump(meta, f, indent=1, default=float)
    os.replace(final + '.tmp', final)
    print(json.dumps({k: meta[k] for k in ('inst', 'method', 'T', 'P', 'seed', 'start_ratio', 'ratio', 'wall',
                                           'core_seconds', 'iters', 'improved')}, default=float))
    print('best g=%s rtype=%s chain=%s variant=%s bound=%.4f  by_g=%s' % (
        best_rec['g'], best_rec['rtype'], best_rec['chain'], best_rec['variant'], best_rec['part_bound'],
        json.dumps(by_g, default=float)))
    print('times(best try)=%s counts(best try)=%s' % (json.dumps(best_rec['times'], default=float),
                                                       json.dumps(best_rec['counts'])))
    print('feasible', chk)


if __name__ == '__main__':
    main()
