"""Plain large-neighbourhood search (the simple reference), single-process and parallel.

Neighbourhood: a set K of k machines. For every service s present on K, its total
n_s = sum_{m in K} x_sm is fixed; x on K is re-optimised exactly by a small MIP (HiGHS)
  max sum_{e=(i,j)} w_e sum_{m in K} z_em
  z_em <= x_im/d_i, z_em <= x_jm/d_j, sum_m x_sm = n_s, capacity per machine, compatibility.
The current assignment is passed as a MIP start, so the result is never worse.
Objective and constraints are separable by machine, so results on disjoint K compose exactly:
the parallel version solves disjoint neighbourhoods asynchronously and applies each result on
arrival (machines are locked while a task is out).

Machine selection (plain): sample a traffic pair e with prob ~ w_e * (1 - a_e) (a_e = realised
fraction, refreshed periodically), take ceil(k/2) random hosts of each endpoint, fill with random
machines.
"""
import os, sys, time, json, math
import numpy as np
import highspy

from core import State, machine_value, allowed

_I = None  # instance in worker processes (set before fork)


def build_and_solve(I, K, loc, time_limit=2.0, seed=0, pairs_cap=None):
    """K: list of machines; loc: {m: {s: c}} current assignment on K.
    Returns (new_loc, old_val, new_val, info)."""
    svcs = sorted(set(s for m in K for s in loc[m]))
    if not svcs:
        return loc, 0.0, 0.0, 'empty'
    sid = {s: a for a, s in enumerate(svcs)}
    nK = len(K)
    n = np.zeros(len(svcs), dtype=np.int64)
    for m in K:
        for s, c in loc[m].items():
            n[sid[s]] += c
    # pairs among svcs (undirected aggregated)
    E = []
    sset = set(svcs)
    for s in svcs:
        for t, w in I.adj[s].items():
            if t > s and t in sset:
                E.append((sid[s], sid[t], w))
    nx = len(svcs) * nK
    nz = len(E) * nK
    old_val = 0.0
    for m in K:
        l = loc[m]
        for a, b, w in E:
            sa, sb = svcs[a], svcs[b]
            if sa in l and sb in l:
                old_val += w * min(l[sa] / I.d[sa], l[sb] / I.d[sb])
    if not E:
        return loc, old_val, old_val, 'nopairs'
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.setOptionValue('threads', 1)
    h.setOptionValue('time_limit', float(time_limit))
    h.setOptionValue('mip_rel_gap', 1e-6)
    h.setOptionValue('random_seed', int(seed) % 2147483647)
    inf = highspy.kHighsInf
    lp = highspy.HighsLp()
    nv = nx + nz
    lp.num_col_ = nv
    cost = np.zeros(nv)
    lb = np.zeros(nv)
    ub = np.zeros(nv)
    # x vars: index a*nK + k
    for a, s in enumerate(svcs):
        for k, m in enumerate(K):
            ub[a * nK + k] = min(int(n[a]), I.ucapl[s]) if allowed(I, s, m) else 0
    # z vars
    for e, (a, b, w) in enumerate(E):
        for k in range(nK):
            j = nx + e * nK + k
            cost[j] = w
            ub[j] = 1.0
    lp.col_cost_ = cost
    lp.col_lower_ = lb
    lp.col_upper_ = ub
    lp.sense_ = highspy.ObjSense.kMaximize
    rows_lo, rows_hi, ri, ci, vv = [], [], [], [], []
    r = 0
    for e, (a, b, w) in enumerate(E):
        sa, sb = svcs[a], svcs[b]
        for k in range(nK):
            j = nx + e * nK + k
            ri += [r, r]; ci += [j, a * nK + k]; vv += [1.0, -1.0 / I.d[sa]]
            rows_lo.append(-inf); rows_hi.append(0.0); r += 1
            ri += [r, r]; ci += [j, b * nK + k]; vv += [1.0, -1.0 / I.d[sb]]
            rows_lo.append(-inf); rows_hi.append(0.0); r += 1
    for a in range(len(svcs)):
        for k in range(nK):
            ri.append(r); ci.append(a * nK + k); vv.append(1.0)
        rows_lo.append(float(n[a])); rows_hi.append(float(n[a])); r += 1
    for k, m in enumerate(K):
        for res in range(2):
            for a, s in enumerate(svcs):
                ri.append(r); ci.append(a * nK + k); vv.append(I.req[s, res])
            rows_lo.append(-inf); rows_hi.append(float(I.cap[m, res])); r += 1
    lp.num_row_ = r
    lp.row_lower_ = np.array(rows_lo)
    lp.row_upper_ = np.array(rows_hi)
    # CSC
    ri = np.array(ri); ci = np.array(ci); vv = np.array(vv)
    o = np.lexsort((ri, ci))
    ri, ci, vv = ri[o], ci[o], vv[o]
    start = np.zeros(nv + 1, dtype=np.int32)
    np.add.at(start, ci + 1, 1)
    start = np.cumsum(start).astype(np.int32)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = start
    lp.a_matrix_.index_ = ri.astype(np.int32)
    lp.a_matrix_.value_ = vv
    lp.a_matrix_.num_col_ = nv
    lp.a_matrix_.num_row_ = r
    lp.integrality_ = [highspy.HighsVarType.kInteger] * nx + [highspy.HighsVarType.kContinuous] * nz
    h.passModel(lp)
    # MIP start = current
    x0 = np.zeros(nv)
    for k, m in enumerate(K):
        for s, c in loc[m].items():
            x0[sid[s] * nK + k] = c
    for e, (a, b, w) in enumerate(E):
        sa, sb = svcs[a], svcs[b]
        for k in range(nK):
            x0[nx + e * nK + k] = min(x0[a * nK + k] / I.d[sa], x0[b * nK + k] / I.d[sb])
    sol = highspy.HighsSolution()
    sol.col_value = list(x0)
    sol.value_valid = True
    h.setSolution(sol)
    h.run()
    st = h.getModelStatus()
    try:
        xv = np.array(h.getSolution().col_value)
    except Exception:
        return loc, old_val, old_val, 'nosol'
    if len(xv) != nv:
        return loc, old_val, old_val, 'nosol'
    xi = np.rint(xv[:nx]).astype(np.int64)
    new_loc = {m: {} for m in K}
    for a, s in enumerate(svcs):
        for k, m in enumerate(K):
            c = int(xi[a * nK + k])
            if c > 0:
                new_loc[m][s] = c
    # exact re-evaluation and feasibility guard
    new_val = 0.0
    for m in K:
        l = new_loc[m]
        for a, b, w in E:
            sa, sb = svcs[a], svcs[b]
            if sa in l and sb in l:
                new_val += w * min(l[sa] / I.d[sa], l[sb] / I.d[sb])
        used = np.zeros(2)
        for s, c in l.items():
            if c > I.ucapl[s]:
                return loc, old_val, old_val, 'spreadviol'
            used += c * I.req[s]
        if (used > I.cap[m] + 1e-7).any():
            return loc, old_val, old_val, 'capviol'
    for a, s in enumerate(svcs):
        if sum(new_loc[m].get(s, 0) for m in K) != n[a]:
            return loc, old_val, old_val, 'demandviol'
    return new_loc, old_val, new_val, str(st)


# ------------------------------------------------------------------ selection
class PairSampler:
    def __init__(self, I, rng):
        self.I = I
        self.rng = rng
        E = [(s, t, w) for s in range(I.S) for t, w in I.adj[s].items() if t > s]
        self.ea = np.array([e[0] for e in E], dtype=np.int64)
        self.eb = np.array([e[1] for e in E], dtype=np.int64)
        self.ew = np.array([e[2] for e in E])
        self.p = None

    def refresh(self, st):
        I = self.I
        loss = np.empty(len(self.ew))
        for e in range(len(self.ew)):
            a, b = self.ea[e], self.eb[e]
            A, B = st.sx[a], st.sx[b]
            if len(A) > len(B):
                A, B, da, db = B, A, I.d[b], I.d[a]
            else:
                da, db = I.d[a], I.d[b]
            acc = 0.0
            for m, c in A.items():
                c2 = B.get(m)
                if c2:
                    acc += min(c / da, c2 / db)
            loss[e] = self.ew[e] * max(0.0, 1.0 - acc)
        tot = loss.sum()
        self.p = loss / tot if tot > 0 else np.full(len(loss), 1.0 / len(loss))
        self.cdf = np.cumsum(self.p)

    def pair(self):
        u = self.rng.random() * self.cdf[-1]
        e = int(np.searchsorted(self.cdf, u))
        return int(self.ea[min(e, len(self.ea) - 1)]), int(self.eb[min(e, len(self.eb) - 1)])


def select_machines(I, st, sampler, rng, k, locked=None):
    a, b = sampler.pair()
    K = []
    half = (k + 1) // 2
    for s, want in ((a, half), (b, k - half)):
        hosts = [m for m in st.sx[s] if (locked is None or m not in locked) and m not in K]
        if hosts:
            pick = rng.choice(len(hosts), size=min(want, len(hosts)), replace=False)
            K += [hosts[i] for i in pick]
    tries = 0
    while len(K) < k and tries < 50:
        m = int(rng.integers(I.M))
        tries += 1
        if m not in K and (locked is None or m not in locked):
            K.append(m)
    return K


# ------------------------------------------------------------------ drivers
class Recorder:
    def __init__(self, t0, checkpoints, out_prefix, I):
        self.t0 = t0
        self.traj = []
        self.cps = sorted(checkpoints)
        self.next_cp = 0
        self.out = out_prefix
        self.I = I
        self.saved = {}

    def tick(self, val, st, force=False):
        el = time.time() - self.t0
        if force or not self.traj or el - self.traj[-1][0] >= 1.0:
            self.traj.append((round(el, 3), val / self.I.total))
        while self.next_cp < len(self.cps) and el >= self.cps[self.next_cp]:
            cp = self.cps[self.next_cp]
            self.saved[cp] = (st.coo(), val / self.I.total, el)
            self.next_cp += 1


def _worker_init():
    os.environ['OMP_NUM_THREADS'] = '1'


def _worker_task(args):
    K, loc, tl, seed = args
    res = build_and_solve(_I, K, loc, tl, seed)
    return K, res, os.getpid(), time.process_time()


def run_lns(I, st, val, T, P=1, seed=0, k=6, sub_tl=2.0, t_start=None, checkpoints=(),
            refresh_every=2.0, select=None, log=None):
    """Improve State st (current affinity value `val`, traffic units) until wall time T after
    t_start. Returns (st, val, stats)."""
    global _I
    t0 = t_start if t_start is not None else time.time()
    rng = np.random.default_rng(seed)
    sampler = PairSampler(I, rng)
    sampler.refresh(st)
    last_ref = time.time()
    select = select or (lambda locked: select_machines(I, st, sampler, rng, k, locked))
    rec = Recorder(t0, checkpoints, None, I)
    rec.tick(val, st, force=True)
    n_iter = n_imp = 0
    cpu_workers = {}
    cpu_begin = time.process_time()
    if P <= 1:
        while time.time() - t0 < T:
            K = select(None)
            loc = {m: dict(st.mx[m]) for m in K}
            tl = min(sub_tl, max(0.05, T - (time.time() - t0)))
            new_loc, ov, nv, info = build_and_solve(I, K, loc, tl, int(rng.integers(1 << 30)))
            n_iter += 1
            if nv > ov + 1e-12:
                apply(st, loc, new_loc)
                val += nv - ov
                n_imp += 1
            if time.time() - last_ref > refresh_every:
                sampler.refresh(st); last_ref = time.time()
            rec.tick(val, st)
        cpu = time.process_time() - cpu_begin
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
        _I = I
        ctx = mp.get_context('fork')
        ex = ProcessPoolExecutor(max_workers=P, mp_context=ctx, initializer=_worker_init)
        locked = set()
        futs = {}
        cpu0 = time.process_time()
        n_skip = 0
        while True:
            now = time.time() - t0
            fails = 0
            while len(futs) < P and now < T:
                K = select(locked)
                if len(K) < 2 or any(m in locked for m in K):
                    n_skip += 1
                    fails += 1
                    if n_skip % 1000 == 0:
                        sampler.refresh(st)
                    now = time.time() - t0
                    if len(futs) == 0 and fails < 10000:
                        continue
                    break
                loc = {m: dict(st.mx[m]) for m in K}
                tl = min(sub_tl, max(0.05, T - now))
                f = ex.submit(_worker_task, (K, loc, tl, int(rng.integers(1 << 30))))
                futs[f] = (K, loc)
                locked.update(K)
            if not futs:
                break
            done, _ = wait(list(futs.keys()), timeout=max(0.01, T - (time.time() - t0)) if time.time() - t0 < T else None,
                           return_when=FIRST_COMPLETED)
            for f in done:
                K, loc = futs.pop(f)
                locked.difference_update(K)
                Kr, (new_loc, ov, nv, info), pid, ct = f.result()
                cpu_workers[pid] = max(cpu_workers.get(pid, 0.0), ct)
                n_iter += 1
                if nv > ov + 1e-12:
                    apply(st, loc, new_loc)
                    val += nv - ov
                    n_imp += 1
            if time.time() - last_ref > refresh_every:
                sampler.refresh(st); last_ref = time.time()
            rec.tick(val, st)
            if time.time() - t0 >= T and not futs:
                break
            if time.time() - t0 >= T + 5:  # hard stop, drop stragglers
                break
        ex.shutdown(wait=True, cancel_futures=True)
        cpu = (time.process_time() - cpu0) + sum(cpu_workers.values())
    rec.tick(val, st, force=True)
    return st, val, dict(iters=n_iter, improved=n_imp, cpu_lns=cpu, traj=rec.traj, saved=rec.saved)


def apply(st, old_loc, new_loc):
    for m, l in old_loc.items():
        for s, c in l.items():
            st.add(s, m, -c)
    for m, l in new_loc.items():
        for s, c in l.items():
            st.add(s, m, c)
