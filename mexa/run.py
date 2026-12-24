"""One timed run: construct + improve within a wall-clock budget T using P worker cores.

The clock starts after the instance is loaded into memory (parsing is excluded; it is the same
for every method). Construction time counts against T.

usage: python run.py --inst PATH --T 60 --P 8 --seed 0 --method hyb --k 2 --sub_tl 2 --opts '{"phi": 0.75, "cls": {"traffic": true}}' --out DIR
--method: hyb = MEXA, lns = LNS (the default), clsv = classic local search; the others are variants. Unknown names in --opts stop the run (options.py).
--cps: times in seconds at which the best placement so far is saved. MEXA saves them in Phase 2 only, so times up to phi * T are left out.
core_seconds in the output: CPU seconds of the master and all workers, construction and (for MEXA) both phases included.
"""
import argparse, os, sys, time, json, resource
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, options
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


def load_start(I, start, seed, out_dir):
    """Returns (State, construction_seconds_charged, label)."""
    t0 = time.time()
    if start == 'greedy':
        from greedy import greedy
        st, _ = greedy(I, seed=seed)
        return st, time.time() - t0, 'greedy'
    if start == 'empty':
        # nothing placed: the method builds its own placement inside its run() (time counts)
        return State(I), time.time() - t0, 'empty'
    if start == 'x0':
        return State(I, I.x0), time.time() - t0, 'x0'
    if start.startswith('file:'):
        # precomputed start: charged with the runtime recorded in its meta json
        p = start[5:]
        coo = np.load(p)['coo']
        meta = json.load(open(p.replace('.npz', '.json')))
        return State(I, coo), float(meta.get('runtime', 0.0)), 'file:' + os.path.basename(p)
    raise ValueError(start)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--inst', required=True)
    ap.add_argument('--T', type=float, required=True)
    ap.add_argument('--P', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--method', default='lns', help='hyb = MEXA; default: lns')
    ap.add_argument('--start', default='greedy')
    ap.add_argument('--k', type=int, default=6)
    ap.add_argument('--sub_tl', type=float, default=2.0)
    ap.add_argument('--cps', default='10,30,60,120,300,600', help='times (s) at which the best placement is saved; MEXA: only those in Phase 2')
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--opts', default='{}', help='method-specific json options')
    a = ap.parse_args(argv)
    options.check(a.method, a.opts)
    os.makedirs(a.out, exist_ok=True)
    name = '%s_%s_%s_T%d_P%d_s%d%s' % (os.path.basename(a.inst).replace('.json', ''), a.method,
                                        a.start.split(':')[0], a.T, a.P, a.seed, ('_' + a.tag) if a.tag else '')
    final = os.path.join(a.out, name + '.json')
    if os.path.exists(final):
        print('already done, nothing was run: %s exists. To run again, delete it or choose another --out or --tag.' % final); return
    I = core.load(a.inst)
    load1 = os.getloadavg()
    cg0 = cg_stat()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.time()
    cpu_start = time.process_time()
    st, t_constr, label = load_start(I, a.start, a.seed, a.out)
    cpu_constr = time.process_time() - cpu_start
    if label.startswith('file:'):
        t_eff0 = t0 - t_constr  # charge precomputed runtime
    else:
        t_eff0 = t0
    if a.start!="empty" and not check(I,st.coo())["feasible"]:raise RuntimeError("no feasible start")
    val, ratio0 = affinity(I, st.coo())
    cps = [float(c) for c in a.cps.split(',') if float(c) <= a.T]
    opts = json.loads(a.opts)
    if a.method == 'lns':
        from lns import run_lns
        st, val, stats = run_lns(I, st, val, a.T, P=a.P, seed=a.seed, k=a.k, sub_tl=a.sub_tl,
                                 t_start=t_eff0, checkpoints=cps)
    elif a.method == 'none':
        stats = dict(traj=[(time.time() - t_eff0, ratio0)], saved={}, cpu_lns=0.0, iters=0, improved=0)
    else:
        import importlib
        mod = importlib.import_module('m_' + a.method)
        st, val, stats = mod.run(I, st, val, a.T, P=a.P, seed=a.seed, t_start=t_eff0, checkpoints=cps,
                                 opts=opts, k=a.k, sub_tl=a.sub_tl)
    wall = time.time() - t_eff0
    cpu_search = (stats.get('cpu_lns') or 0.0) + (((stats.get('hyb') or {}).get('p1') or {}).get('cpu_lns') or 0.0)      # Phase 2 or the only phase, plus Phase 1
    coo = st.coo()
    aff, ratio = affinity(I, coo)
    chk = check(I, coo)
    cg1 = cg_stat()
    meta = dict(inst=I.name, method=a.method, start=label, T=a.T, P=a.P, seed=a.seed, k=a.k, sub_tl=a.sub_tl,
                opts=opts, tag=a.tag, ratio=ratio, ratio_tracked=val / I.total, feasible=chk, wall=wall,
                t_construct=t_constr, cpu_construct=cpu_constr, cpu_search=cpu_search,
                core_seconds=cpu_constr + cpu_search,
                iters=stats.get('iters'), improved=stats.get('improved'), start_ratio=ratio0,
                loadavg_start=load1, loadavg_end=os.getloadavg(),
                cg_throttled_usec=(cg1.get('throttled_usec', 0) - cg0.get('throttled_usec', 0)) if cg0 else None,
                cg_usage_usec=(cg1.get('usage_usec', 0) - cg0.get('usage_usec', 0)) if cg0 else None,
                maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                traj=stats.get('traj'), extra={k: v for k, v in stats.items() if k not in ('traj', 'saved', 'cpu_lns')},
                host_time=time.strftime('%Y-%m-%d %H:%M:%S'))
    # checkpoints (rescored exactly)
    cpm = {}
    for cp, (ccoo, tr, el) in sorted(stats.get('saved', {}).items()):
        ca, cr = affinity(I, ccoo)
        cpm[str(int(cp))] = dict(ratio=cr, tracked=tr, elapsed=el, feasible=check(I, ccoo)['feasible'])
        np.savez_compressed(os.path.join(a.out, name + '_cp%d.npz' % int(cp)), coo=ccoo)
    meta['checkpoints'] = cpm
    np.savez_compressed(os.path.join(a.out, name + '.npz'), coo=coo)
    with open(final + '.tmp', 'w') as f:
        json.dump(meta, f, indent=1, default=float)
    os.replace(final + '.tmp', final)
    print(json.dumps({k: meta[k] for k in ('inst', 'method', 'T', 'P', 'seed', 'ratio', 'wall', 'core_seconds')}, default=float))
    print('feasible', chk)


if __name__ == '__main__':
    main()
