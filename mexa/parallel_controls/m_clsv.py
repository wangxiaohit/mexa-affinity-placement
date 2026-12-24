"""run.py hook: Phase 1 of MEXA ("part") and its parallel controls: independent ("indep") and synchronised ("sync") searches.

Same kernel as cls_kern (exact deltas, capacity, SA, guided + uniform candidates). Differences are only in how the P
cores are used, selected by opts["par"]:
  "part"  (default) = cls_kern.run_cls unchanged: disjoint random machine partition per round, merge at round end.
  "indep" = P independent replicas of the same search from the same start (each worker searches ALL machines with its
            own random stream and keeps its own state; nothing is exchanged). The output is the best placement seen
            by any replica at each round end (exact: each replica's value is tracked by exact deltas).
Every other option (chi0, tf, pu, rl, kp, kq, ku, ncal) is passed to the kernel as for cls.
usage: python run.py --method clsv --P 8 --opts '{"par":"indep", ...}' ...
"""
import time, math, resource
import numpy as np
import cls_kern as K


class _Best:
    def __init__(self, coo):
        self._coo = coo

    def coo(self):
        return self._coo


def _apply(mx, diff):
    for (s, m), c in diff.items():
        v = mx[m].get(s, 0) + c
        if v:
            mx[m][s] = v
        else:
            del mx[m][s]


def run_indep(I, st, val, T, P, seed, t0, cps, opts, sync=False):
    o = dict(K.DEF); o.update(opts or {})
    import gb_common as C
    cpu_m0 = time.process_time()
    v0 = K.setup(I, st)
    K.G.traffic = bool(o.get('traffic', False)); K.G.randhost = bool(o.get('randhost', False))  # same edge rule as the partitioned path
    total = I.total
    deadline = t0 + T
    mneg, nneg, nzero = K.calibrate(int(o['ncal']), o, seed)
    T0 = mneg / math.log(1.0 / o['chi0'])
    T1 = T0 * o['tf']
    mirrors = [[dict(d) for d in K.G.MX] for _ in range(P)]
    curv = [v0] * P
    best_val = v0
    snap = [dict(d) for d in K.G.MX]
    saved, traj = {}, []
    cpl = sorted(set(float(c) for c in cps if float(c) <= T) | {float(T)})
    R = dict(nxt=0)
    eps = K.G.eps

    def tick():
        el = time.time() - t0
        if not traj or el - traj[-1][0] >= 1.0:
            traj.append((round(el, 3), best_val / total))
        while R['nxt'] < len(cpl) and el >= cpl[R['nxt']] - 1e-9:
            saved[cpl[R['nxt']]] = (snap, best_val / total, el)
            R['nxt'] += 1

    tick()
    if C.W is None:
        C.W = C._NS()
    pool = C.Pool(P)
    ts = time.time()
    agg = dict(it=0, acc=0, imp=0, shift=0, swap=0, fail=0, guided=0)
    diag = [0] * 11
    rounds = 0
    temp_last = T0
    send = [None] * P          # sync: change that takes replica w to the common restart point
    while True:
        now = time.time()
        if now >= deadline - 1e-3:
            break
        t_end = min(now + o['rl'], deadline)
        if R['nxt'] < len(cpl):
            ncp = t0 + cpl[R['nxt']]
            if now + 0.05 < ncp < t_end:
                t_end = ncp
        for w in range(P):
            # P = 1 inside the worker: no partition, the worker owns all machines and never sees others' changes
            pool.send(w, 'cls_round', ([None, send[w]] if send[w] else None), 0, 1, seed * 100003 + rounds, t_end, T0, T1, ts, deadline, o,
                      seed * 7919 + rounds * 101 + w)
        res = [None] * P
        got = 0
        while got < P:
            for w, r in pool.poll(max(0.05, t_end - time.time() + 5.0)):
                res[w] = r; got += 1
        if sync:
            v_start = best_val
            b = max(range(P), key=lambda w: res[w][3])
            bd = res[b][2] if v_start + res[b][3] > v_start + eps else {}
            if bd:
                sn = [dict(d) for d in snap]
                _apply(sn, bd)
                snap = sn
                best_val = v_start + res[b][3]
            for w, r in enumerate(res):
                cur, Dr, bdiff, bDr, stw = r
                dw = dict(bd)
                for k, c in cur.items():
                    v = dw.get(k, 0) - c
                    if v:
                        dw[k] = v
                    else:
                        dw.pop(k, None)
                send[w] = dw
                curv[w] = v_start + Dr
                for k in agg:
                    agg[k] += stw[k]
                temp_last = stw['temp']
                diag = [x + y for x, y in zip(diag, stw['diag'])]
            rounds += 1
            tick()
            continue
        for w, r in enumerate(res):
            cur, Dr, bdiff, bDr, stw = r
            if curv[w] + bDr > best_val + eps:
                sn = [dict(d) for d in mirrors[w]]
                _apply(sn, bdiff)
                snap = sn
                best_val = curv[w] + bDr
            _apply(mirrors[w], cur)
            curv[w] += Dr
            for k in agg:
                agg[k] += stw[k]
            temp_last = stw['temp']
            diag = [x + y for x, y in zip(diag, stw['diag'])]
        rounds += 1
        tick()
    tick()
    t_search_end = time.time() - t0
    cpu_master = time.process_time() - cpu_m0
    cpu_w = pool.close()

    def to_coo(sn):
        a = np.array([(s, m, c) for m in range(I.M) for s, c in sn[m].items() if c > 0], dtype=np.int64)
        return a[np.lexsort((a[:, 1], a[:, 0]))]
    cache, saved_coo = {}, {}
    for cp, (sn, tr, el) in saved.items():
        if id(sn) not in cache:
            cache[id(sn)] = to_coo(sn)
        saved_coo[cp] = (cache[id(sn)], tr, el)
    stats = dict(iters=agg['it'], improved=agg['imp'], accepted=agg['acc'], shifts=agg['shift'], swaps=agg['swap'],
                 failed_proposals=agg['fail'], guided=agg['guided'], rounds=rounds, T0=T0, T1=T1,
                 diag=diag,
                 temp_last=temp_last, cal_mean_worsening=mneg, v_setup=v0, val_start=val,
                 replica_end_ratios=[c / total for c in curv], cpu_master_search=cpu_master, cpu_workers=cpu_w,
                 t_search_end=t_search_end, cpu_lns=cpu_master + float(sum(cpu_w)), params=o, traj=traj,
                 saved=saved_coo)
    return to_coo(snap), best_val, stats


def run(I, st, val, T, P=1, seed=0, t_start=None, checkpoints=(), opts=None, k=None, sub_tl=None):
    opts = dict(opts or {})
    par = opts.pop('par', 'part')
    if par in ('indep', 'sync') and P > 1:
        coo, bv, stats = run_indep(I, st, val, T, P, seed, t_start, checkpoints, opts, sync=(par == 'sync'))
    else:
        coo, bv, stats = K.run_cls(I, st, val, T, P, seed, t_start, checkpoints, opts)
    stats['par'] = par
    return _Best(coo), bv, stats
