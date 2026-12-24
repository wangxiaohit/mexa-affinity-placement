"""Master loop of Phase 2: exchange sweeps in the master while the workers solve sub-MIPs.

run() calls m_echo.run (same start handling, same Recorder, same cpu_lns accounting) with m_echo._search temporarily
replaced by _search below, which is a copy of m_echo._search with three switches (all off by default; MEXA uses recipes
'traffic', fill 1 and hc_core 1; with none of them set and recipes 'mined'/'random', it behaves as m_echo):
  recipes 'traffic', fill 1 : see echx_kern.EchoX.
  hc_core 1 : dedicated hill-climber core. P - 1 sub-MIP workers; the master sweeps without the 10% cap
      (cap_frac := 1.0) and polls finished futures with wait(timeout=0) while it has sweep work (blocking
      wait otherwise). Busy cores: P - 1 workers + 1 master = P.
  mip 0 : no executor, no sub-MIP. The master loops E.slice(set(), min(0.2, T - now), now) until T,
      refreshes the loss weights every 2 s and ticks the Recorder. One core.
Accounting: stats['cpu_lns'] = master CPU since run() entered + max process_time of every worker pid
(as m_echo / lns.run_lns), so child CPU is included. Recorder checkpoints as in m_echo. Final core.check
with fallback to the last feasible checkpoint, as in m_echo.
"""
import os, time
import numpy as np

import lns
import m_echo
from lns import PairSampler, select_machines
from core import State, affinity, check
from vent_kern import exact_ok
from echx_kern import EchoX

XDEF = dict(fill=0, fill_n=40, hc_core=0, mip=1)


def run(I, st, val, T, P, seed, t_start, checkpoints, opts, k, sub_tl):
    o = dict(XDEF)
    o.update(opts or {})
    orig = m_echo._search
    m_echo._search = _search
    try:
        st, val, stats = m_echo.run(I, st, val, T, P, seed, t_start, checkpoints, o, k, sub_tl)
    finally:
        m_echo._search = orig
    return st, val, stats


def _search(I, st, val, T, P, seed, t0, rec, o, k, sub_tl):
    hc = bool(int(o.get('hc_core', 0)))
    use_mip = bool(int(o.get('mip', 1)))
    cap_frac = 1.0 if hc else o['cap_frac']
    n_work = max(1, P - 1) if hc else max(1, P)
    t_in = time.time() - t0
    cpu_m = time.process_time()
    start_coo = st.coo()
    rng = np.random.default_rng(seed)
    sampler = PairSampler(I, rng)
    sampler.refresh(st)
    last_ref = time.time()
    tb = time.time()
    E = EchoX(I, st, o, np.random.default_rng(seed + 104729)) if o['echo'] else None
    if E is not None:
        E.sync(sampler)
    t_mirror = time.time() - tb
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
    ex = None
    if not use_mip:
        # ---------------------------------------------------------------- mip 0: swap hill climber only
        while E is not None:
            now = time.time() - t0
            if now >= T:
                break
            tw = time.time()
            g, _ = E.slice(set(), min(0.2, T - now), now)
            sweep_wall += time.time() - tw
            val += g
            g_rep += g
            if time.time() - last_ref > 2.0:
                sampler.refresh(st)
                E.sync(sampler)
                last_ref = time.time()
            el = time.time() - t0
            if el >= next_snap:
                snaps.append(dict(t=round(el, 1), A=val / I.total, g_mip=0.0, g_rep=g_rep / I.total, iters=0, imp=0,
                                  sweep_wall=round(sweep_wall, 2), recipes=E.tot['recipes'], table=len(E.table),
                                  sweeps=E.tot['sweeps'], evals=E.tot['evals'], replays=E.tot['replays'],
                                  newq=len(E.newq)))
                next_snap = el + 5.0
            rec.tick(val, st)
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
        m_echo._I = I
        ex = ProcessPoolExecutor(max_workers=n_work, mp_context=mp.get_context('fork'),
                                 initializer=lns._worker_init)
        while True:
            now = time.time() - t0
            fails = 0
            while len(futs) < n_work and now < T:
                K = select_machines(I, st, sampler, rng, k, locked)
                if len(K) < 2 or any(m in locked for m in K):
                    n_skip += 1
                    fails += 1
                    if n_skip % 1000 == 0:
                        sampler.refresh(st)
                        if E is not None:
                            E.sync(sampler)
                    now = time.time() - t0
                    if len(futs) == 0 and fails < 10000:
                        continue
                    break
                loc = {m: dict(st.mx[m]) for m in K}
                tl = min(sub_tl, max(0.05, T - now))
                f = ex.submit(m_echo._task, (K, loc, tl, int(rng.integers(1 << 30))))
                futs[f] = (K, loc)
                locked.update(K)
            # echo sweeps while the workers are busy
            swept = False
            if E is not None and now < T:
                ws = time.time() - t_search0
                if sweep_wall < cap_frac * ws and E.has_work(now):
                    tw = time.time()
                    g, _ = E.slice(locked, min(o['slice'], max(0.0, T - now)), now)
                    sweep_wall += time.time() - tw
                    val += g
                    g_rep += g
                    swept = True
            if not futs:
                break
            el = time.time() - t0
            if hc and swept and el < T:
                tmo = 0  # poll: the master keeps sweeping while the workers run
            else:
                tmo = max(0.01, T - el) if el < T else None
            done, _ = wait(list(futs.keys()), timeout=tmo, return_when=FIRST_COMPLETED)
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
                if E is not None:
                    E.sync(sampler)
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
        est = dict(tot=E.tot, xt=E.xt, table=len(E.table), t_mirror=round(t_mirror, 3),
                   sweep_wall=round(sweep_wall, 2), mirror_mb=round(E.MR.X.nbytes / 2 ** 20, 1))
    return st, val, dict(iters=n_iter, improved=n_imp, cpu_workers=sum(cpu_workers.values()), n_skip=n_skip,
                         guard_rej=guard_rej, feas=feas, echo=est, g_mip=g_mip / I.total, g_rep=g_rep / I.total,
                         snaps=snaps, cpu_master_search=time.process_time() - cpu_m, t_search_start=round(t_in, 3),
                         echx=dict(hc_core=int(hc), mip=int(use_mip), n_workers=(n_work if use_mip else 0),
                                   cap_frac=cap_frac, sweep_wall=round(sweep_wall, 2),
                                   search_wall=round(time.time() - t_search0, 2)))
