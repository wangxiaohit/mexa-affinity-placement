"""Search loop with unit-swap recipes ("replace a container of a by one of b") applied cluster-wide, next to sub-MIPs.

Start (opts start): 'span' = m_span.run with {"v": span_v} (default 3) up to its hand-over; its LNS tail
  (m_span._lns_tail) is swapped for the search below during the call (not used by MEXA; m_span is not included).
  'greedy' / 'given' = the start run.py passes (greedy built here if it is empty).
Search: a copy of lns.run_lns's parallel loop (same sampler, selection, sub-MIP, k, sub_tl) with
  (C1) recipes mined from every accepted result, and (C2/C3) sweep slices of `slice` s in the master
  after all P tasks are dispatched, on unlocked machines only, while the sweep time stays below
  cap_frac of the elapsed search wall time.
Every sub-MIP result passes an exact per-machine capacity check (core.check order, tolerance 0) before
it is applied; every replay is rescored exactly and capacity-checked; final core.check with fallback.

opts: echo 1, recipes 'mined'|'random', table 1, max_recipes 40, table_max 2000, newq_max 4000, drop_after 3, cool 1.0,
  slice 0.02, cap_frac 0.10, start 'span'|'greedy'|'given', span_v 3, span_opts {}.
"""
import os, time
import numpy as np

import lns
from lns import Recorder, PairSampler, select_machines, build_and_solve
from core import State, affinity, check, allowed
from vent_kern import exact_ok
from echo_kern import Echo

_I = None

DEF = dict(echo=1, recipes='mined', table=1, max_recipes=40, table_max=2000, newq_max=4000, drop_after=3, cool=1.0,
           slice=0.02, cap_frac=0.10, start='span', span_v=3, span_opts=None, max_pairs=0)


def _task(args):
    K, loc, tl, seed = args
    c0 = time.process_time()
    res = build_and_solve(_I, K, loc, tl, seed)
    c1 = time.process_time()
    return K, res, os.getpid(), c1, c1 - c0


def resolve(opts):
    o = dict(DEF)
    o.update(opts or {})
    for key in ('cool', 'slice', 'cap_frac'):
        o[key] = float(o[key])
    return o


def run(I, st, val, T, P, seed, t_start, checkpoints, opts, k, sub_tl):
    o = resolve(opts)
    t0 = t_start if t_start is not None else time.time()
    cpu_main0 = time.process_time()
    empty = int(sum(len(x) for x in st.sx)) == 0
    if o['start'] == 'span':
        import m_span
        sopts = dict(o['span_opts'] or {})
        sopts['v'] = o['span_v']
        orig = m_span._lns_tail

        def tail(I_, st_, val_, T_, P_, seed_, t_start_, cps_, k_, sub_tl_, rec, stats, cpu_m0, cpu_w):
            rec.tick(val_, st_, force=True)
            stats['span']['t_lns_start'] = time.time() - t0
            st2, val2, s2 = _search(I, st_, val_, T, P, seed, t0, rec, o, k, sub_tl)
            stats.update(s2)
            stats['cpu_span_workers'] = cpu_w
            stats['cpu_lns'] = (time.process_time() - cpu_m0) + cpu_w + s2['cpu_workers']
            stats.update(traj=rec.traj, saved=rec.saved)
            return st2, val2, stats

        m_span._lns_tail = tail
        try:
            st, val, stats = m_span.run(I, st, val, T, P, seed, t_start, checkpoints, sopts, k, sub_tl)
        finally:
            m_span._lns_tail = orig
        stats['opts_echo'] = o
        return st, val, stats
    if empty:
        from greedy import greedy
        st, _ = greedy(I, seed=seed)
        val = affinity(I, st.coo())[0]
    rec = Recorder(t0, checkpoints, None, I)
    rec.tick(val, st, force=True)
    st, val, stats = _search(I, st, val, T, P, seed, t0, rec, o, k, sub_tl)
    stats['cpu_lns'] = (time.process_time() - cpu_main0) + stats['cpu_workers']
    stats.update(traj=rec.traj, saved=rec.saved, opts_echo=o)
    return st, val, stats


def _search(I, st, val, T, P, seed, t0, rec, o, k, sub_tl):
    global _I
    t_in = time.time() - t0
    cpu_m = time.process_time()
    start_coo = st.coo()
    rng = np.random.default_rng(seed)
    sampler = PairSampler(I, rng)
    sampler.refresh(st)
    last_ref = time.time()
    tb = time.time()
    E = Echo(I, st, o, np.random.default_rng(seed + 104729)) if o['echo'] else None
    t_mirror = time.time() - tb
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
    _I = I
    ex = ProcessPoolExecutor(max_workers=max(1, P), mp_context=mp.get_context('fork'),
                             initializer=lns._worker_init)
    locked = set()
    futs = {}
    cpu_workers = {}
    n_iter = n_imp = n_skip = 0
    guard_rej = 0
    g_mip = 0.0
    g_rep = 0.0
    sweep_wall = 0.0
    snaps = []
    next_snap = 0.0
    t_search0 = time.time()
    while True:
        now = time.time() - t0
        fails = 0
        while len(futs) < max(1, P) and now < T:
            K = select_machines(I, st, sampler, rng, k, locked)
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
            f = ex.submit(_task, (K, loc, tl, int(rng.integers(1 << 30))))
            futs[f] = (K, loc)
            locked.update(K)
        # echo sweeps while the workers are busy
        if E is not None and now < T:
            ws = time.time() - t_search0
            if sweep_wall < o['cap_frac'] * ws and E.has_work(now):
                tw = time.time()
                g, _ = E.slice(locked, min(o['slice'], max(0.0, T - now)), now)
                sweep_wall += time.time() - tw
                val += g
                g_rep += g
        if not futs:
            break
        el = time.time() - t0
        done, _ = wait(list(futs.keys()), timeout=max(0.01, T - el) if el < T else None,
                       return_when=FIRST_COMPLETED)
        for f in done:
            K, loc = futs.pop(f)
            locked.difference_update(K)
            Kr, (new_loc, ov, nv, info), pid, ct, dt = f.result()
            cpu_workers[pid] = max(cpu_workers.get(pid, 0.0), ct)
            n_iter += 1
            if nv > ov + 1e-12:
                if not all(exact_ok(I, new_loc[m], m) for m in K):
                    guard_rej += 1
                    continue
                lns.apply(st, loc, new_loc)
                val += nv - ov
                g_mip += nv - ov
                n_imp += 1
                if E is not None:
                    E.MR.apply_loc(loc, new_loc)
                    E.mine(K, loc, new_loc)
        if time.time() - last_ref > 2.0:
            sampler.refresh(st)
            last_ref = time.time()
        el = time.time() - t0
        if el >= next_snap:
            s = dict(t=round(el, 1), A=val / I.total, g_mip=g_mip / I.total, g_rep=g_rep / I.total,
                     iters=n_iter, imp=n_imp, sweep_wall=round(sweep_wall, 2))
            if E is not None:
                s.update(recipes=E.tot['recipes'], table=len(E.table), sweeps=E.tot['sweeps'],
                         evals=E.tot['evals'], replays=E.tot['replays'], newq=len(E.newq))
            snaps.append(s)
            next_snap = el + 5.0
        rec.tick(val, st)
        if time.time() - t0 >= T and not futs:
            break
        if time.time() - t0 >= T + 1.5:  # hard stop
            break
    ex.shutdown(wait=True, cancel_futures=True)
    rec.tick(val, st, force=True)
    el = time.time() - t0
    snaps.append(dict(t=round(el, 1), A=val / I.total, g_mip=g_mip / I.total, g_rep=g_rep / I.total,
                      iters=n_iter, imp=n_imp, sweep_wall=round(sweep_wall, 2)))
    coo = st.coo()
    feas = dict(final_fallback=False)
    if not check(I, coo)['feasible']:
        feas['final_fallback'] = True
        cand = [v[0] for c, v in sorted(rec.saved.items(), reverse=True)] + [start_coo]
        for c2 in cand:
            if check(I, c2)['feasible']:
                st = State(I, c2)
                val = affinity(I, c2)[0]
                break
    est = None
    if E is not None:
        est = dict(tot=E.tot, table=len(E.table), t_mirror=round(t_mirror, 3), sweep_wall=round(sweep_wall, 2),
                   mirror_mb=round(E.MR.X.nbytes / 2 ** 20, 1))
    return st, val, dict(iters=n_iter, improved=n_imp, cpu_workers=sum(cpu_workers.values()), n_skip=n_skip,
                         guard_rej=guard_rej, feas=feas, echo=est, g_mip=g_mip / I.total, g_rep=g_rep / I.total,
                         snaps=snaps, cpu_master_search=time.process_time() - cpu_m, t_search_start=round(t_in, 3))
