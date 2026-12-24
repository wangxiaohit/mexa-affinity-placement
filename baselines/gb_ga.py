"""gb_ga: generational genetic algorithm with elitism and repair, for time-limited affinity-aware placement.

Canonical form followed: Holland (1975) / Goldberg (1989) simple GA -- population, selection, crossover with
probability pc, per-gene mutation with probability pm, generational replacement -- with De Jong's (1975) elitist
model (the best individual survives) and binary tournament selection (Goldberg & Deb 1991; fitness-proportional
selection gives almost no pressure because A differs by < 1% within a population). Constraint handling by a repair
operator (Michalewicz 1996 style): every child is made feasible before evaluation.

Encoding: chromosome = the machine sequence 0..M-1, gene m = the content of machine m (service counts).
Crossover (two-point over the machine sequence, "machine-block crossover"): the child takes machines [a, b) from
parent A and all other machines from parent B. Every machine content is feasible, so capacity holds; only demand
can be violated. Demand repair: excess containers of a service are removed from the host where the exact loss is
smallest; missing containers are inserted at the largest exact marginal gain among the hosts of the service's traffic
partners (else the machine with the most free room; else greedy.py's bounded ejection repair).
Mutation: each container (gene unit) is moved with probability pm (Binomial(N, pm) moves); a move sends a random
container to a host of a traffic partner (prob. pnb) or to a random machine, as a swap if it does not fit
(gb_common.random_move; always feasible).
Initial population: the greedy start + pop-1 random perturbations of it (pert * N random container moves each).
Parallelism: the children of a generation are built and evaluated by the P worker processes (dynamic dispatch).
"""
import time, random
import numpy as np

import gb_common as C

DEF = dict(pop=50, pc=0.6, pm=0.001, tour=2, elite=1, pert=0.002, pnb=0.8)


def _part(ind, a, b, inside):
    cells, mvm, mvv = ind[0], ind[1], ind[2]
    if len(cells) == 0:
        return cells, mvm, mvv
    mc = (cells[:, 1] >= a) & (cells[:, 1] < b)
    mm = (mvm >= a) & (mvm < b)
    if not inside:
        mc = ~mc; mm = ~mm
    return cells[mc], mvm[mm], mvv[mm]


@C.handler
def ga_child(A, B, cx, pm, pnb, seed, deadline):
    ctx = C.W.ctx
    rnd = random.Random(seed)
    nrng = np.random.default_rng(seed)
    st = {'cx': int(cx), 'exc': 0, 'dfc': 0, 'mut': 0}
    if cx:
        a, b = sorted(rnd.sample(range(C._M + 1), 2))
        ca, ma, va = _part(A, a, b, True)
        cb, mb, vb = _part(B, a, b, False)
        cells = np.concatenate([ca, cb]).reshape(-1, 3)
        mvm = np.concatenate([ma, mb]); mvv = np.concatenate([va, vb])
        child = (cells, mvm, mvv, C.ind_value(mvm, mvv))
    else:
        child = A
    ctx.begin(child)
    cells = child[0]
    if cx and len(cells):
        su, inv = np.unique(cells[:, 0], return_inverse=True)
        tot = np.bincount(inv, weights=cells[:, 2]).astype(np.int64)
        exc = [(int(s), int(t)) for s, t in zip(su.tolist(), tot.tolist()) if t > 0]
        dfc = [(int(s), int(-t)) for s, t in zip(su.tolist(), tot.tolist()) if t < 0]
        st['exc'] = sum(e for _, e in exc); st['dfc'] = sum(k for _, k in dfc)
        for s, e in exc:
            C.remove_least(ctx, s, e)
        rnd.shuffle(dfc)
        pending = []
        for s, k in dfc:
            pending += [s] * k
        if pending and not C.place_pending(ctx, pending, seed):
            ctx.revert(); return None
    nm = int(nrng.binomial(C._N, pm))
    for i in range(nm):
        if (i & 63) == 0 and time.time() > deadline:
            break
        st['mut'] += int(C.random_move(ctx, rnd, pnb))
    if time.time() > deadline:
        ctx.revert(); return None
    out = ctx.export() if ctx.ok() else None
    ctx.revert()
    return (out, st) if out is not None else None


def run(I, st, val, T, P, seed, t0, cps, params):
    p = dict(DEF); p.update(params or {})
    vm0, v0 = C.setup(I, st)
    if p.get('pmL'):                      # mutation rate given as expected mutations per child: pm = pmL / N
        p['pm'] = float(p['pmL']) / C._N
    deadline = t0 + T
    rec = C.Rec(t0, cps, I.total)
    rnd = random.Random(seed)
    start = (C.EMPTY[0], C.EMPTY[1], C.EMPTY[2], v0)
    S = dict(best=start, n_imp=0, children=0, failed=0, exc=0, dfc=0, mut=0, cx=0)
    eps = 1e-12 * I.total

    def take(r):
        if r is not None and r[3] > S['best'][3] + eps:
            S['best'] = r; S['n_imp'] += 1

    def on_init(i, r):
        take(r)
        rec.tick(S['best'][3], S['best'])

    rec.tick(v0, start)
    pool = C.Pool(P)
    cpu_m0 = time.process_time()
    kp = max(1, int(round(p['pert'] * C._N)))
    tasks = [('perturb', (seed * 1000003 + i, kp, p['pnb'], deadline)) for i in range(1, p['pop'])]
    res = C.run_tasks(pool, tasks, deadline, rec, on_init)
    popl = [start] + [r for r in res if r is not None]
    t_init = time.time() - t0
    gen = 0

    def tourn():
        k = min(p['tour'], len(popl))
        c = rnd.sample(range(len(popl)), k)
        return popl[max(c, key=lambda i: popl[i][3])]

    def on_child(i, r):
        if i is not None:
            if r is None:
                S['failed'] += 1
            else:
                S['children'] += 1
                for k in ('exc', 'dfc', 'mut', 'cx'):
                    S[k] += r[1][k]
                take(r[0])
        rec.tick(S['best'][3], S['best'])

    while time.time() < deadline:
        popl.sort(key=lambda x: -x[3])
        elites = popl[:p['elite']]
        tasks = []
        for j in range(p['pop'] - p['elite']):
            A = tourn(); B = tourn()
            cx = rnd.random() < p['pc']
            tasks.append(('ga_child', (A, B, cx, p['pm'], p['pnb'], seed * 7919 + gen * 1009 + j, deadline)))
        res = C.run_tasks(pool, tasks, deadline, rec, on_child)
        kids = [r[0] for r in res if r is not None]
        if time.time() >= deadline:
            break
        newp = elites + kids
        while len(newp) < p['pop']:
            newp.append(tourn())
        popl = newp
        gen += 1
    rec.tick(S['best'][3], S['best'])
    cpu_master = time.process_time() - cpu_m0
    cpu_w = pool.close()
    stats = dict(gens=gen, improved=S['n_imp'], children=S['children'], failed=S['failed'],
                 crossovers=S['cx'], excess_removed=S['exc'], deficit_inserted=S['dfc'], mutations=S['mut'],
                 t_init_pop=round(t_init, 3), pert_moves=kp, best_diff_cells=int(len(S['best'][0])),
                 tasks=pool.n_tasks, cpu_master_search=cpu_master, cpu_workers=cpu_w, params=p)
    return S['best'], rec, stats
