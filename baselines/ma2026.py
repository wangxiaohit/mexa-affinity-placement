"""Reproduction of Ma et al. 2026 (Operational Research 26:28, DOI 10.1007/s12351-026-01022-7):
column-generation-based diving heuristic (CGDH) with affinity-based segmentation, under our run protocol.

usage: python ma2026.py --inst PATH --T 60 --seed 20 --P 8 --out DIR [--pool 4] [--qfrac share|all]

Clock starts after core.load (as in run.py). Everything after that (Gurobi start, segmentation, CG, diving,
tailing, repair) counts against T. One process, one Gurobi environment, Gurobi Threads = P.
Choices that their paper leaves open are marked (b#), deviations for the wall-clock budget (c#). The paper's runs use
--pricing exact --pool 4 --qfrac all --seedcols 1.
"""
import argparse, os, sys, time, json, heapq, resource
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core
from core import State, affinity, check


def cg_stat():
    try:
        d = {}
        for line in open('/sys/fs/cgroup/cpu.stat'):
            k, v = line.split()
            d[k] = int(v)
        return d
    except Exception:
        return {}


def cpu_now():
    a = resource.getrusage(resource.RUSAGE_SELF)
    b = resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


def prepare(I):
    """Aggregated unordered non-self pairs, active services, machine types."""
    agg = {}
    for a, b, w in zip(I.pi.tolist(), I.pj.tolist(), I.pw.tolist()):
        if a == b:
            continue  # self pairs are realised by any placement (constant)
        key = (a, b) if a < b else (b, a)
        agg[key] = agg.get(key, 0.0) + w
    active = np.zeros(I.S, dtype=bool)
    for a, b in agg:
        active[a] = True; active[b] = True
    # machine types (b1): distinct (cpu, mem) capacity + compatibility signature
    sig = [tuple(True if al is None else bool(al[m]) for al in I.callowed) for m in range(I.M)]
    tmap, types = {}, []
    mtype = np.zeros(I.M, dtype=np.int64)
    for m in range(I.M):
        key = (float(I.cap[m, 0]), float(I.cap[m, 1]), sig[m])
        if key not in tmap:
            tmap[key] = len(types)
            types.append(dict(k=len(types), U=I.cap[m].copy(), sig=np.array(sig[m]), machines=[]))
        k = tmap[key]
        mtype[m] = k
        types[k]['machines'].append(m)
    for t in types:
        t['svc_ok'] = t['sig'][I.cgroup]  # (S,) service may use this type
    return agg, active, types, mtype


def split_machines(types, weights, rng_none=None):
    """Largest-remainder split of each type's machines over buckets with the given weights (sum <= 1;
    the remainder is the 'rest' bucket, last). Returns alloc[bucket][k] = list of machines."""
    w = list(weights) + [max(0.0, 1.0 - sum(weights))]
    nb = len(w)
    alloc = [dict() for _ in range(nb)]
    for t in types:
        ms = t['machines']
        n = len(ms)
        q = np.array(w) * n
        base = np.floor(q).astype(int)
        rem = n - base.sum()
        if rem > 0:
            for b in np.argsort(-(q - base), kind='stable')[:rem]:
                base[b] += 1
        pos = 0
        for b in range(nb):
            alloc[b][t['k']] = ms[pos:pos + base[b]]
            pos += base[b]
    return alloc


def tailing(I, types, mtype, groups_init, rd, stats):
    """Paper's tailing (sec. 3.3): largest residual demand first; best-fit group; add one pod on
    min(rd_i, |group|) machines of the group (group split). Unplaceable pods -> pending list."""
    cmax = I.cap.max(axis=0)
    G0 = len(groups_init)
    cap_g = max(16, 2 * (G0 + I.M))
    gfree = np.zeros((cap_g, 2)); gsize = np.zeros(cap_g, dtype=np.int64)
    gtype = np.zeros(cap_g, dtype=np.int64); gmach = []
    for g, (k, ms, free) in enumerate(groups_init):
        gfree[g] = free; gsize[g] = len(ms); gtype[g] = k; gmach.append(list(ms))
    G = G0
    ntypes = len(types)
    allow_tg = {}  # cgroup -> bool over types
    x = {}
    pending = []
    heap = [(-int(r), int(i)) for i, r in enumerate(rd) if r > 0]
    heapq.heapify(heap)
    rd = rd.copy()
    steps = 0
    while heap:
        nr, i = heapq.heappop(heap)
        if -nr != rd[i] or rd[i] <= 0:
            continue
        cg = int(I.cgroup[i])
        if cg not in allow_tg:
            allow_tg[cg] = np.array([types[k]['sig'][cg] for k in range(ntypes)])
        b = I.req[i]
        f = gfree[:G]
        ok = (gsize[:G] > 0) & (f[:, 0] - b[0] >= 1e-9) & (f[:, 1] - b[1] >= 1e-9) & allow_tg[cg][gtype[:G]]
        if not ok.any():
            pending.extend([i] * int(rd[i]))
            rd[i] = 0
            continue
        sc = np.where(ok, (f[:, 0] - b[0]) / cmax[0] + (f[:, 1] - b[1]) / cmax[1], np.inf)
        g = int(np.argmin(sc))
        n = int(min(rd[i], gsize[g]))
        if n == gsize[g]:
            ms = gmach[g]
            gfree[g] -= b
        else:
            ms = gmach[g][:n]
            gmach[g] = gmach[g][n:]
            gsize[g] -= n
            if G >= cap_g:
                cap_g *= 2
                gfree = np.resize(gfree, (cap_g, 2)); gsize = np.resize(gsize, cap_g); gtype = np.resize(gtype, cap_g)
                gsize[G:] = 0
            gfree[G] = gfree[g] - b; gsize[G] = n; gtype[G] = gtype[g]; gmach.append(ms)
            G += 1
        for m in ms:
            x[(i, m)] = x.get((i, m), 0) + 1
        rd[i] -= n
        steps += 1
        if rd[i] > 0:
            heapq.heappush(heap, (-int(rd[i]), i))
    stats['tail_steps'] = steps
    stats['tail_groups'] = G
    return x, pending


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--inst', required=True)
    ap.add_argument('--T', type=float, required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--P', type=int, default=8)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pool', type=int, default=4, help='extra improving pool columns per pricing (0 = strict)')
    ap.add_argument('--qfrac', default='all', choices=['share', 'all'])   # default
    ap.add_argument('--seedcols', type=int, default=1, help='seed RMP with adjustable-best-fit columns (c8)')
    ap.add_argument('--pricing', default='exact', choices=['auto', 'quad', 'exact'])  # auto = paper rule
    ap.add_argument('--seg_min', type=int, default=200)
    ap.add_argument('--hmax', type=int, default=10)
    ap.add_argument('--tag', default='')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    name = '%s_ma2026_T%d_P%d_s%d%s' % (os.path.basename(a.inst).replace('.json', ''), a.T, a.P, a.seed,
                                        ('_' + a.tag) if a.tag else '')
    final = os.path.join(a.out, name + '.json')
    if os.path.exists(final):
        print('already done, nothing was run: %s exists. To run again, delete it or choose another --out or --tag.' % final); return
    I = core.load(a.inst)
    load1 = os.getloadavg()
    cg0 = cg_stat()
    c0 = cpu_now()
    t0 = time.time()
    T = a.T
    stats = dict(lp_solves=0, pricing_calls=0, pricing_timeouts=0, cols_added=0, cg_rounds=0, dive_steps=0,
                 batch_fixed=0, dive_timeout=0, lp_flow_scaled=0.0, lp_art=0.0)
    phase = {}
    import gurobipy as gp
    from ma2026_seg import Graph, segment
    from ma2026_cg import SubsetCG, abf_seed
    env = gp.Env(empty=True)
    env.setParam('OutputFlag', 0)
    env.setParam('Threads', a.P)
    env.setParam('Seed', a.seed)
    env.start()
    phase['gurobi_env'] = time.time() - t0
    rng = np.random.default_rng(a.seed)
    try:
        agg, active, types, mtype = prepare(I)
        act = np.nonzero(active)[0]
        loc = {int(s): p for p, s in enumerate(act)}
        totw = sum(agg.values())
        scale = float(I.d[act].sum()) / totw if totw > 0 else 1.0   # (b8)
        ei = [loc[p] for p, q in agg]; ej = [loc[q] for p, q in agg]
        ew = [w * scale for w in agg.values()]
        Dall = (I.d[:, None] * I.req).sum(axis=0)
        rstar = int(np.argmax(Dall / I.cap.sum(axis=0)))
        dem_dom = I.d[act] * I.req[act, rstar] / Dall[rstar]
        G = Graph(len(act), ei, ej, ew, dem_dom)
        t1 = time.time()
        if len(act) > a.seg_min:
            lab, hstar, curve = segment(G, rng, 2, a.hmax, deadline=t0 + 0.10 * T)
            segmented = True
        else:
            lab, hstar, curve, segmented = np.zeros(len(act), dtype=np.int64), 1, [], False
        phase['segmentation'] = time.time() - t1
        subsets = [np.nonzero(lab == c)[0] for c in range(hstar)]
        subsets = [s for s in subsets if len(s)]
        # machine split (b5)
        wts = [float(dem_dom[s].sum()) for s in subsets]
        if a.qfrac == 'all':
            tot = sum(wts)
            wts = [w / tot for w in wts]
        alloc = split_machines(types, wts)
        # per-subset CGDH
        reserve = max(3.0, 0.08 * T)
        rd = I.d.astype(np.int64).copy()                 # residual demand, all services
        groups = []                                      # (type, machines, free)
        unused = {t['k']: list(alloc[-1][t['k']]) for t in types}
        order = sorted(range(len(subsets)), key=lambda c: -len(subsets[c]))
        sub_info = []
        remaining_n = sum(len(s) for s in subsets)
        for c in order:
            sl = subsets[c]
            gl = act[sl]                                  # global ids
            now = time.time()
            avail = (t0 + T - reserve) - now
            slice_s = avail * len(sl) / max(1, remaining_n)
            remaining_n -= len(sl)
            pool_c = {k: list(v) for k, v in alloc[c].items() if len(v)}
            info = dict(n=int(len(sl)), pods=int(I.d[gl].sum()), slice=slice_s, machines=sum(len(v) for v in pool_c.values()))
            if slice_s < 0.5:
                info['skipped'] = True
                for k, v in pool_c.items():
                    unused[k].extend(v)
                sub_info.append(info)
                continue
            gidx = {int(g): p for p, g in enumerate(gl)}
            pairs = []
            for (p, q), w in agg.items():
                if p in gidx and q in gidx:
                    i, j = gidx[p], gidx[q]
                    pairs.append((min(i, j), max(i, j), w * scale))
            tl = [dict(k=t['k'], U=t['U'], allowed=t['svc_ok'][gl]) for t in types if len(pool_c.get(t['k'], []))]
            Q = {k: len(v) for k, v in pool_c.items()}
            Ks = max(1, len(tl))
            tau = float(np.clip(0.03 * slice_s / Ks, 0.05, 5.0))     # (b9)
            sstats = dict(lp_solves=0, pricing_calls=0, pricing_timeouts=0, cols_added=0, cg_rounds=0,
                          dive_steps=0, batch_fixed=0, dive_timeout=0, lp_flow_scaled=0.0, lp_art=0.0)
            ts = time.time()
            quad = segmented if a.pricing == 'auto' else (a.pricing == 'quad')
            cgm = SubsetCG(env, gl, I.d[gl], I.d[gl], I.req[gl], pairs, tl, Q, quad, a.seed, a.P, a.pool, sstats)
            if a.seedcols:
                # (c8) seed the RMP with the columns of the paper's adjustable best fit (sec. 3.4.1)
                scols, sleft = abf_seed(cgm.d, cgm.req, cgm.adj, {t['k']: t['U'] for t in tl}, Q,
                                        {t['k']: t['allowed'] for t in tl}, rng, deadline=ts + 0.25 * slice_s)
                info['seed_cols'] = cgm.add_seed(scols)
                info['seed_left_pods'] = int(sleft.sum())
                info['seed_flow_ratio'] = sum(cgm.psi(i_, c_) for _, i_, c_ in scols) / scale / I.total
            info['t_build'] = time.time() - ts
            fixed = cgm.run(time.time(), slice_s - (time.time() - ts), tau)
            info['ncols'] = len(cgm.col_var)
            cgm.dispose()
            info['t_total'] = time.time() - ts
            info['tau'] = tau
            info['K'] = Ks
            info['nfixed'] = len(fixed)
            info['cg_converged'] = bool(sstats.get('cg_converged', False))
            for kk, v in sstats.items():
                if kk in stats and kk != 'cg_converged':
                    stats[kk] += v
            info.update({kk: sstats[kk] for kk in ('cg_rounds', 'dive_steps', 'batch_fixed', 'pricing_calls', 'pricing_timeouts')})
            # materialise fixed columns on physical machines of the subset's pool
            for k, idx, cnt, z in fixed:
                ms = pool_c[k][:z]
                pool_c[k] = pool_c[k][z:]
                use = (I.req[gl[idx]] * cnt[:, None]).sum(axis=0)
                groups.append((k, ms, types[k]['U'] - use, gl[idx], cnt))
                rd[gl[idx]] -= cnt * z
            for k, v in pool_c.items():
                unused[k].extend(v)
            info['placed_pods'] = int(sum(int(cnt.sum()) * z for _, _, cnt, z in fixed))
            sub_info.append(info)
        phase['cgdh'] = time.time() - t0 - phase['gurobi_env'] - phase['segmentation']
        # tailing (global): groups of fixed columns + unused machines per type
        t2 = time.time()
        ginit = [(k, ms, free) for (k, ms, free, _, _) in groups if len(ms)]
        for k, ms in unused.items():
            if ms:
                ginit.append((k, ms, types[k]['U'].copy()))
        x = {}
        for k, ms, free, gi, cnt in groups:
            for m in ms:
                for s, c in zip(gi.tolist(), cnt.tolist()):
                    x[(s, m)] = x.get((s, m), 0) + c
        stats['pods_by_cgdh'] = int(sum(x.values()))
        stats['pods_tailing'] = int(rd.sum())
        xt, pending = tailing(I, types, mtype, ginit, rd, stats)
        for key, c in xt.items():
            x[key] = x.get(key, 0) + c
        phase['tailing'] = time.time() - t2
        st = State(I, core.coo_from_dict(x))
        stats['pods_repair'] = len(pending)
        if pending:
            t3 = time.time()
            from greedy import repair
            repair(I, st, pending, a.seed)                 # (c5)
            phase['repair'] = time.time() - t3
    finally:
        env.dispose()
    wall = time.time() - t0
    core_seconds = cpu_now() - c0
    coo = st.coo()
    aff, ratio = affinity(I, coo)
    chk = check(I, coo)
    cg1 = cg_stat()
    meta = dict(inst=I.name, alg='ma2026', method='ma2026', T=T, P=a.P, seed=a.seed, tag=a.tag,
                opts=dict(pool=a.pool, qfrac=a.qfrac, seg_min=a.seg_min, hmax=a.hmax, seedcols=a.seedcols,
                          pricing=a.pricing),
                ratio=ratio, feasible=chk, wall=wall, core_seconds=core_seconds,
                loadavg_start=load1, loadavg_end=os.getloadavg(),
                cg_throttled_usec=(cg1.get('throttled_usec', 0) - cg0.get('throttled_usec', 0)) if cg0 else None,
                cg_usage_usec=(cg1.get('usage_usec', 0) - cg0.get('usage_usec', 0)) if cg0 else None,
                maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                n_active=int(len(act)), segmented=segmented, h=int(hstar), seg_curve=curve,
                lp_flow_ratio=stats['lp_flow_scaled'] / scale / I.total if I.total > 0 else None,
                phase=phase, stats=stats, subsets=sub_info, host_time=time.strftime('%Y-%m-%d %H:%M:%S'))
    np.savez_compressed(os.path.join(a.out, name + '.npz'), coo=coo)
    with open(final + '.tmp', 'w') as f:
        json.dump(meta, f, indent=1, default=float)
    os.replace(final + '.tmp', final)
    print(json.dumps({k: meta[k] for k in ('inst', 'alg', 'T', 'P', 'seed', 'ratio', 'wall', 'core_seconds', 'h')}, default=float))
    print('feasible', chk['feasible'], 'pods cgdh/tail/repair', stats['pods_by_cgdh'], stats['pods_tailing'], stats['pods_repair'])


if __name__ == '__main__':
    main()
