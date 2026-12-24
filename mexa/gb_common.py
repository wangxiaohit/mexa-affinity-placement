"""Shared machinery of the general-purpose metaheuristic baselines gb_ga and gb_pso;
its process pool also runs Phase 1 of MEXA.

Evaluation. A = (1/P) sum_m v_m(x_.m) is machine-separable; the change of v_m when x_sm changes by c involves only the
traffic partners of s present on m (dv). Every solution carries its value as the greedy start's value plus exact
per-machine changes; values of touched machines are recomputed from scratch (loc_value) when a solution is exported.
Reported values are rescored by core.affinity and feasibility by core.check (run_gb.py).

Capacity. fits(): fast margin test on the tracked usage, exact checker-order re-sum (vent_kern.exact_ok) when the
remaining room is within 1e-6 (scaled units) of zero. Before a solution is accepted every machine changed by the
operator is re-checked with exact_ok and every service changed is checked for exact demand (Ctx.ok); a solution
that fails is discarded (never observed). Tracked usage of touched machines is re-summed exactly on revert.

Representation. A solution of a population is stored as its difference to the greedy start: cells (s, m, dc) plus
the exact value v_m of every machine in the difference. Workers keep the start State (inherited by fork), apply a
difference in place, operate on it with a change log, export the new difference and revert. Cost and transfer are
proportional to the difference, not to the cluster.

Parallelism. Pool = P forked single-threaded worker processes; the master only dispatches tasks, keeps the
population and the best solution, and records checkpoints. Core-seconds = master CPU + sum of the workers' CPU
(process_time reported by each worker at exit; cross-checked with RUSAGE_CHILDREN).
"""
import os, sys, time, heapq, random, traceback, resource, bisect
from itertools import islice
import numpy as np
import multiprocessing as mp
from multiprocessing.connection import wait as _mpwait

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
from greedy import marginal, best_free, repair as _ejrepair
from vent_kern import exact_ok

EPSF = 1e-6          # capacity margin (scaled units, L = 1e5) inside which the exact re-sum decides

# instance globals (set by setup() in the master before the fork; inherited by the workers)
_I = None
_D = _ADJ = _ALLOW = _R0 = _R1 = _C0 = _C1 = None
_CUMD = None
_N = 0
_M = 0
_PART = _PCUM = None
W = None             # worker context (namespace)


class _NS:
    pass


def loc_value(mxm):
    """Affinity (traffic units) realised on one machine with content mxm (same as starrf_mip.loc_value)."""
    v = 0.0
    items = list(mxm.items())
    D = _D
    for x in range(len(items)):
        s, c = items[x]
        adj = _ADJ[s]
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
    """Build instance globals and the worker context around the start State st. Returns (vm0 list, v0)."""
    global _I, _D, _ADJ, _ALLOW, _R0, _R1, _C0, _C1, _CUMD, _N, _M, _PART, _PCUM, W
    _I = I
    _D = I.d.tolist()
    _ADJ = I.adj
    _ALLOW = [I.callowed[g] for g in I.cgroup.tolist()]
    _R0 = I.req[:, 0].tolist(); _R1 = I.req[:, 1].tolist()
    _C0 = I.cap[:, 0].tolist(); _C1 = I.cap[:, 1].tolist()
    _CUMD = np.cumsum(I.d).tolist()
    _N = int(_CUMD[-1])
    _M = I.M
    _PART = [list(a.keys()) for a in I.adj]
    _PCUM = [np.cumsum(list(a.values())).tolist() if a else [] for a in I.adj]
    vm0 = [loc_value(st.mx[m]) for m in range(I.M)]
    v0 = float(sum(vm0))
    W = _NS()
    W.I = I
    W.st = st
    W.vm0 = vm0
    W.vm0a = np.array(vm0)
    W.v0 = v0
    W.ctx = Ctx(st, vm0, v0)
    W.sx0 = None     # start distributions per service, built lazily in a worker
    W.emit = None
    return vm0, v0


def allowed(s, m):
    a = _ALLOW[s]
    return a is None or bool(a[m])


def dv(mxm, s, c):
    """Exact change of v_m when x_sm changes by c on a machine with content mxm (before the change)."""
    D = _D
    ds = D[s]
    x = mxm.get(s, 0)
    a0 = x / ds
    a1 = (x + c) / ds
    adj = _ADJ[s]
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


def fits(st, s, m, k=1):
    """True iff k more containers of s fit on m (compatibility and capacity, checker semantics)."""
    a = _ALLOW[s]
    if a is not None and not a[m]:
        return False
    u = st.used[m]
    f0 = _C0[m] - float(u[0]) - k * _R0[s]
    f1 = _C1[m] - float(u[1]) - k * _R1[s]
    if f0 > EPSF and f1 > EPSF:
        return True
    if f0 < -EPSF or f1 < -EPSF:
        return False
    tmp = dict(st.mx[m])
    tmp[s] = tmp.get(s, 0) + k
    return exact_ok(_I, tmp, m)


def swap_fits(st, s, p, u, q):
    """One s moves p -> q and one u moves q -> p: capacity of p and q afterwards (compatibility checked by caller)."""
    up, uq = st.used[p], st.used[q]
    fq0 = _C0[q] - float(uq[0]) - _R0[s] + _R0[u]
    fq1 = _C1[q] - float(uq[1]) - _R1[s] + _R1[u]
    fp0 = _C0[p] - float(up[0]) + _R0[s] - _R0[u]
    fp1 = _C1[p] - float(up[1]) + _R1[s] - _R1[u]
    lo = min(fq0, fq1, fp0, fp1)
    if lo > EPSF:
        return True
    if lo < -EPSF:
        return False
    tq = dict(st.mx[q]); tq[s] = tq.get(s, 0) + 1; tq[u] -= 1
    if tq[u] == 0:
        del tq[u]
    tp = dict(st.mx[p]); tp[u] = tp.get(u, 0) + 1; tp[s] -= 1
    if tp[s] == 0:
        del tp[s]
    return exact_ok(_I, tq, q) and exact_ok(_I, tp, p)


def resync(st, machines):
    """Re-sum the tracked usage of the given machines in the checker's order (removes float drift)."""
    used = st.used
    for m in machines:
        u0 = 0.0; u1 = 0.0
        for s in sorted(st.mx[m]):
            c = st.mx[m][s]
            u0 += c * _R0[s]; u1 += c * _R1[s]
        used[m, 0] = u0; used[m, 1] = u1


class Ctx:
    """Logged changes on a worker's State: exact per-machine value tracking, difference to the base, undo."""

    def __init__(self, st, vm0, v0):
        self.st = st
        self.vm0 = vm0
        self.v0 = v0
        self.mx = st.mx; self.sx = st.sx; self.used = st.used   # attributes used by greedy.repair / best_free
        self.base = None; self.log = []; self.diff = {}; self.vm = {}; self.touched = set(); self.val = v0

    def begin(self, ind=None):
        """Apply an individual (cells, mvm, mvv, val) to the base State (no value computation: values are carried)."""
        self.log = []; self.diff = {}; self.vm = {}; self.touched = set()
        self.base = None
        self.val = self.v0
        if ind is not None and len(ind[0]):
            cells, mvm, mvv, val = ind
            cl = cells.tolist()
            add = self.st.add
            for s, m, c in cl:
                add(s, m, c)
                self.diff[(s, m)] = c
            self.base = cl
            self.vm = dict(zip(mvm.tolist(), mvv.tolist()))
            self.val = val
            resync(self.st, set(mvm.tolist()))

    def add(self, s, m, c):
        if c == 0:
            return
        d = dv(self.st.mx[m], s, c)
        self.st.add(s, m, c)
        self.log.append((s, m, c))
        k = (s, m)
        v = self.diff.get(k, 0) + c
        if v:
            self.diff[k] = v
        else:
            self.diff.pop(k, None)
        vm = self.vm
        vm[m] = vm.get(m, self.vm0[m]) + d
        self.val += d
        self.touched.add(m)

    def ok(self):
        """Exact capacity of every touched machine and exact demand of every service in the difference."""
        for m in self.touched:
            if not exact_ok(_I, self.st.mx[m], m):
                return False
        tot = {}
        for (s, m), c in self.diff.items():
            tot[s] = tot.get(s, 0) + c
        return all(v == 0 for v in tot.values())

    def export(self):
        """(cells, mvm, mvv, val) of the current solution; touched machines re-valued from scratch."""
        vm = self.vm
        for m in self.touched:
            vm[m] = loc_value(self.st.mx[m])
        if self.diff:
            cells = np.array([(s, m, c) for (s, m), c in self.diff.items()], dtype=np.int64)
            mvm = np.unique(cells[:, 1])
        else:
            cells = np.zeros((0, 3), dtype=np.int64)
            mvm = np.zeros(0, dtype=np.int64)
        ml = mvm.tolist()
        mvv = np.array([vm.get(m, self.vm0[m]) for m in ml], dtype=float)
        vm0 = self.vm0
        val = self.v0 + float(sum(mvv.tolist())) - float(sum(vm0[m] for m in ml))
        return cells, mvm, mvv, val

    def revert(self):
        add = self.st.add
        mach = set(self.touched)
        for s, m, c in reversed(self.log):
            add(s, m, -c)
        if self.base:
            for s, m, c in self.base:
                add(s, m, -c)
                mach.add(m)
        resync(self.st, mach)
        self.base = None; self.log = []; self.diff = {}; self.vm = {}; self.touched = set()


EMPTY = (np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0), None)


# ------------------------------------------------------------------ operators (all through Ctx.add)
def insert_best(ctx, s, k):
    """Place k containers of s one by one on the machine with the largest exact marginal affinity gain among
    the hosts of its traffic partners (concave gain, heap as in greedy.greedy); with no positive gain on the
    compatible machine with the largest normalised free room (greedy.best_free). Returns #containers not placed."""
    st = ctx.st
    D = _D
    ds = D[s]
    cand = {}
    for t, w in _ADJ[s].items():
        dt = D[t]
        for m, c in st.sx[t].items():
            cand.setdefault(m, []).append((c / dt, w))
    xs = st.sx[s]
    heap = []
    for m, lst in cand.items():
        if not allowed(s, m):
            continue
        g = marginal(lst, xs.get(m, 0), ds)
        if g > 0:
            heap.append((-g, m))
    heapq.heapify(heap)
    placed = 0
    while placed < k and heap:
        g, m = heapq.heappop(heap)
        if not fits(st, s, m, 1):
            continue
        ctx.add(s, m, 1)
        placed += 1
        g2 = marginal(cand[m], xs.get(m, 0), ds)
        if g2 > 0:
            heapq.heappush(heap, (-g2, m))
    while placed < k:
        m = best_free(_I, st, s, None)
        if m is None or not fits(st, s, m, 1):
            break
        ctx.add(s, m, 1)
        placed += 1
    return k - placed


def remove_least(ctx, s, k, avoid=None):
    """Remove k containers of s, one at a time, from the host where the exact loss is smallest."""
    st = ctx.st
    for _ in range(k):
        best = None
        for m in st.sx[s]:
            if avoid is not None and m in avoid:
                continue
            g = dv(st.mx[m], s, -1)
            if best is None or g > best[0]:
                best = (g, m)
        if best is None:
            for m in st.sx[s]:
                g = dv(st.mx[m], s, -1)
                if best is None or g > best[0]:
                    best = (g, m)
        ctx.add(s, best[1], -1)


def eject_overload(ctx, m, protect):
    """Remove containers from an over-full machine until it fits exactly; the container with the smallest exact
    loss goes first, services in `protect` only when nothing else is left. Returns the ejected services."""
    st = ctx.st
    out = []
    while not exact_ok(_I, st.mx[m], m):
        best = None
        for t in st.mx[m]:
            g = dv(st.mx[m], t, -1)
            key = (0 if t not in protect else 1, -g)
            if best is None or key < best[0]:
                best = (key, t)
        t = best[1]
        ctx.add(t, m, -1)
        out.append(t)
    return out


def place_pending(ctx, pending, seed):
    """Insert containers without a host: insert_best per service, then the bounded ejection repair of greedy.py.
    Returns False if the ejection repair fails."""
    by = {}
    for s in pending:
        by[s] = by.get(s, 0) + 1
    left = []
    for s, k in by.items():
        u = insert_best(ctx, s, k)
        left += [s] * u
    if left:
        try:
            _ejrepair(_I, ctx, left, seed)
        except RuntimeError:
            return False
    return True


def _target(st, s, rnd, pnb):
    if pnb > 0 and _PART[s] and rnd.random() < pnb:
        pc = _PCUM[s]
        t = _PART[s][bisect.bisect_right(pc, rnd.random() * pc[-1])] if len(pc) > 1 else _PART[s][0]
        h = st.sx[t]
        if h:
            return next(islice(iter(h), rnd.randrange(len(h)), None))
    return rnd.randrange(_M)


def random_move(ctx, rnd, pnb, tries=8):
    """One random container move: a uniformly random container (service s on host p) goes to a target q that is,
    with probability pnb, a random host of a traffic partner of s (partner drawn by traffic weight) and otherwise a
    uniformly random machine; if s does not fit on q, it is swapped with a random resident of q that fits on p.
    Capacity- and compatibility-feasible by construction. Returns True if a move was made."""
    st = ctx.st
    for _ in range(tries):
        s = bisect.bisect_right(_CUMD, rnd.randrange(_N))
        xs = st.sx[s]
        r = rnd.randrange(_D[s])
        p = None
        for p, c in xs.items():
            r -= c
            if r < 0:
                break
        q = _target(st, s, rnd, pnb)
        if q == p or not allowed(s, q):
            continue
        if fits(st, s, q, 1):
            ctx.add(s, p, -1); ctx.add(s, q, 1)
            return True
        res = list(st.mx[q])
        for _ in range(4):
            u = res[rnd.randrange(len(res))]
            if u == s or not allowed(u, p):
                continue
            if swap_fits(st, s, p, u, q):
                ctx.add(s, p, -1); ctx.add(u, q, -1); ctx.add(s, q, 1); ctx.add(u, p, 1)
                return True
    return False


def ind_value(mvm, mvv):
    """Value of a solution from the exact values of the machines in its difference."""
    return W.v0 + float(mvv.sum()) - float(W.vm0a[mvm].sum()) if len(mvm) else W.v0


# ------------------------------------------------------------------ worker pool
_HANDLERS = {}


def handler(fn):
    _HANDLERS[fn.__name__] = fn
    return fn


@handler
def perturb(seed, k, pnb, deadline):
    """A random perturbation of the start: k random container moves (random_move). Used for initial populations."""
    ctx = W.ctx
    ctx.begin(None)
    rnd = random.Random(seed)
    for i in range(k):
        if (i & 63) == 0 and time.time() > deadline:
            ctx.revert(); return None
        random_move(ctx, rnd, pnb)
    out = ctx.export() if ctx.ok() else None
    ctx.revert()
    return out


def _loop(conn, wid):
    def emit(obj):
        conn.send(('emit', obj, time.process_time()))
    W.emit = emit
    W.wid = wid
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            os._exit(0)
        if msg[0] == 'stop':
            conn.send(('cpu', None, time.process_time()))
            conn.close()
            os._exit(0)
        name, args = msg
        try:
            res = _HANDLERS[name](*args)
            conn.send(('ok', res, time.process_time()))
        except Exception:
            conn.send(('err', traceback.format_exc(), time.process_time()))


class Pool:
    def __init__(self, P):
        ctx = mp.get_context('fork')
        self.conns, self.procs = [], []
        for w in range(P):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_loop, args=(b, w), daemon=True)
            p.start()
            b.close()
            self.conns.append(a); self.procs.append(p)
        self.P = P
        self.busy = [False] * P
        self.cpu = [0.0] * P
        self.n_tasks = 0

    def idle(self):
        return [w for w in range(self.P) if not self.busy[w]]

    def send(self, w, name, *args):
        self.conns[w].send((name, args))
        self.busy[w] = True
        self.n_tasks += 1

    def poll(self, timeout):
        """[(w, result)] of finished tasks (waits up to timeout seconds)."""
        live = [self.conns[w] for w in range(self.P) if self.busy[w]]
        if not live:
            return []
        out = []
        for c in _mpwait(live, timeout):
            w = self.conns.index(c)
            kind, res, cpu = c.recv()
            self.cpu[w] = cpu
            if kind == 'err':
                raise RuntimeError('worker %d failed:\n%s' % (w, res))
            if kind == 'ok':
                self.busy[w] = False
                out.append((w, res))
        return out

    def close(self, timeout=60.0):
        t1 = time.time() + timeout
        while any(self.busy) and time.time() < t1:
            self.poll(1.0)
        for w in range(self.P):
            try:
                if not self.busy[w]:
                    self.conns[w].send(('stop',))
                    kind, res, cpu = self.conns[w].recv()
                    self.cpu[w] = cpu
            except Exception:
                pass
        for p in self.procs:
            p.join(5.0)
            if p.is_alive():
                p.terminate(); p.join()
        return list(self.cpu)


class Rec:
    """Best-so-far trajectory and checkpoints (the master's best solution at the first loop pass after each cp)."""

    def __init__(self, t0, cps, total):
        self.t0 = t0
        self.cps = sorted(cps)
        self.nxt = 0
        self.total = total
        self.traj = []
        self.saved = {}

    def next_time(self):
        return self.t0 + self.cps[self.nxt] if self.nxt < len(self.cps) else float('inf')

    def tick(self, val, obj):
        el = time.time() - self.t0
        if not self.traj or el - self.traj[-1][0] >= 1.0:
            self.traj.append((round(el, 3), val / self.total))
        while self.nxt < len(self.cps) and el >= self.cps[self.nxt]:
            self.saved[self.cps[self.nxt]] = (obj, val / self.total, el)
            self.nxt += 1


def run_tasks(pool, tasks, deadline, rec, on_result):
    """Dynamic dispatch of tasks [(name, args)] to idle workers until all are done or the deadline passes
    (then nothing new is dispatched; running tasks return None once they see the deadline).
    on_result(i, res) is called for every finished task; rec.tick is driven by on_result's caller via closure."""
    res = [None] * len(tasks)
    nxt = 0
    owner = {}
    while True:
        now = time.time()
        if now < deadline:
            for w in pool.idle():
                if nxt >= len(tasks):
                    break
                name, args = tasks[nxt]
                pool.send(w, name, *args)
                owner[w] = nxt
                nxt += 1
        if not owner:
            break
        timeout = max(0.0, min(rec.next_time(), now + 1.0) - now)
        for w, r in pool.poll(timeout):
            i = owner.pop(w)
            res[i] = r
            on_result(i, r)
        on_result(None, None)
    return res


def cells_to_coo(coo0d, cells):
    d = dict(coo0d)
    for s, m, c in cells.tolist():
        d[(s, m)] = d.get((s, m), 0) + c
    return core.coo_from_dict(d)
