"""One timed run of a general-purpose metaheuristic baseline (gb_ga, gb_pso).

Same protocol and output format as run.py: the clock starts after the instance is loaded; the greedy start
(greedy.greedy, as for every method) and all setup are charged to T; the score is the best solution held by the
master at the checkpoint T, rescored by core.affinity and checked by core.check; checkpoint placements are written as
{name}_cp{X}.npz. Core-seconds = CPU of the master process (construction included) + CPU of every worker process.

usage: python run_gb.py --alg pso|ga --inst PATH --T 60 --seed 20 --P 8 --cps 10,20,30,45,60 --params '{}' --out DIR
       [--tag TAG]   (default tag = alg)
File name: {inst}_gb_{alg}_greedy_T{T}_P{P}_s{seed}_{tag}.json / .npz / _cp{X}.npz
"""
import argparse, os, sys, time, json, resource, importlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core, options
from core import affinity, check
from greedy import greedy


def cg_stat():
    try:
        d = {}
        for line in open('/sys/fs/cgroup/cpu.stat'):
            k, v = line.split()
            d[k] = int(v)
        return d
    except Exception:
        return {}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--alg', required=True, choices=['pso', 'ga'])
    ap.add_argument('--inst', required=True)
    ap.add_argument('--T', type=float, required=True)
    ap.add_argument('--P', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cps', default='10,20,30,45,60')
    ap.add_argument('--params', default='{}')
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    tag = a.tag or a.alg
    method = 'gb_' + a.alg
    options.check(method, a.params, '--params')
    os.makedirs(a.out, exist_ok=True)
    name = '%s_%s_greedy_T%d_P%d_s%d_%s' % (os.path.basename(a.inst).replace('.json', ''), method, a.T, a.P,
                                           a.seed, tag)
    final = os.path.join(a.out, name + '.json')
    if os.path.exists(final):
        print('already done, nothing was run: %s exists. To run again, delete it or choose another --out or --tag.' % final); return
    params = json.loads(a.params)
    I = core.load(a.inst)
    load1 = os.getloadavg()
    cg0 = cg_stat()
    ruc0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    cpu0 = time.process_time()
    st, _ = greedy(I, seed=a.seed)
    t_constr = time.time() - t0
    cpu_constr = time.process_time() - cpu0
    coo_start = st.coo()
    val0, ratio0 = affinity(I, coo_start)
    cps = sorted(set([float(c) for c in a.cps.split(',') if float(c) <= a.T] + [float(a.T)]))
    mod = importlib.import_module(method)
    best, rec, stats = mod.run(I, st, val0, a.T, a.P, a.seed, t0, cps, params)
    wall = time.time() - t0
    cpu_master = time.process_time() - cpu0
    ruc1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_children = (ruc1.ru_utime + ruc1.ru_stime) - (ruc0.ru_utime + ruc0.ru_stime)
    cpu_workers = float(sum(stats['cpu_workers']))
    cg1 = cg_stat()
    # ---- outside the budget: rescoring and files (as run.py)
    import gb_common as C
    coo0d = {(int(s), int(m)): int(c) for s, m, c in coo_start.tolist()}
    chk_start = check(I, coo_start)
    cpm = {}
    final_coo = None
    for cp, (ind, tr, el) in sorted(rec.saved.items()):
        ccoo = C.cells_to_coo(coo0d, ind[0])
        ca, cr = affinity(I, ccoo)
        cpm[str(int(cp))] = dict(ratio=cr, tracked=tr, elapsed=el, feasible=check(I, ccoo)['feasible'])
        np.savez_compressed(os.path.join(a.out, name + '_cp%d.npz' % int(cp)), coo=ccoo)
        if cp == float(a.T):
            final_coo, final_tr = ccoo, tr
    if final_coo is None:   # T not reached by a checkpoint (should not happen)
        final_coo, final_tr = C.cells_to_coo(coo0d, best[0]), best[3] / I.total
    aff, ratio = affinity(I, final_coo)
    chk = check(I, final_coo)
    extra = {k: v for k, v in stats.items() if k not in ('params',)}
    extra.update(cpu_children_rusage=cpu_children, start_feasible=chk_start['feasible'],
                 maxrss_children_mb=ruc1.ru_maxrss / 1024)
    meta = dict(inst=I.name, method=method, start='greedy', T=a.T, P=a.P, seed=a.seed, k=None, sub_tl=None,
                opts=params, params=stats['params'], tag=tag, ratio=ratio, ratio_tracked=final_tr, feasible=chk,
                wall=wall, t_construct=t_constr, cpu_construct=cpu_constr,
                cpu_search=(cpu_master - cpu_constr) + cpu_workers,
                core_seconds=cpu_master + cpu_workers,
                iters=stats.get('gens', stats.get('iters_swarm')), improved=stats.get('improved'),
                start_ratio=ratio0, loadavg_start=load1, loadavg_end=os.getloadavg(), loadavg=load1,
                cg_throttled_usec=(cg1.get('throttled_usec', 0) - cg0.get('throttled_usec', 0)) if cg0 else None,
                cg_usage_usec=(cg1.get('usage_usec', 0) - cg0.get('usage_usec', 0)) if cg0 else None,
                maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                traj=rec.traj, extra=extra, host_time=time.strftime('%Y-%m-%d %H:%M:%S'), checkpoints=cpm)
    np.savez_compressed(os.path.join(a.out, name + '.npz'), coo=final_coo)
    with open(final + '.tmp', 'w') as f:
        json.dump(meta, f, indent=1, default=float)
    os.replace(final + '.tmp', final)
    print(json.dumps({k: meta[k] for k in ('inst', 'method', 'tag', 'T', 'P', 'seed', 'ratio', 'start_ratio', 'wall',
                                           'core_seconds', 'iters')}, default=float))
    print('feasible', chk['feasible'], 'cps', {k: round(v['ratio'], 4) for k, v in cpm.items()})


if __name__ == '__main__':
    main()
