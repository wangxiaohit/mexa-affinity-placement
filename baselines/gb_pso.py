"""gb_pso: set-based discrete particle swarm optimisation for time-limited affinity-aware placement.

Canonical form followed: PSO of Kennedy & Eberhart (1995) with inertia weight (Shi & Eberhart 1998; linearly
decreasing 0.9 -> 0.4, Shi & Eberhart 1999), global-best topology, synchronous updates, in the set-based discrete
form S-PSO of Chen et al. (2010, IEEE TEVC 14(2):278-300):
    V <- w V  (+)  c1 r1 (Pbest (-) X)  (+)  c2 r2 (Gbest (-) X);   X <- build(V, X) + heuristic completion.
Adaptation to placement: the "dimension" is a service; a position is a placement
(each service's distribution over machines); Pbest (-) X = the set of services whose distribution differs between
the particle's best and its position. A velocity is a set of elements (service, possibility, source in {pbest,
gbest}); coefficient x set multiplies possibilities (clipped to 1, r drawn per element), (+) keeps the larger
possibility per service (S-PSO). Position update: each element enters the cut set with probability equal to its
possibility (S-PSO's random threshold alpha ~ U(0,1)); for every service in the cut set the particle takes the
service's whole distribution from the element's source (current pbest / gbest). Demand stays exact; machines that
become over-full are repaired by ejecting the containers with the smallest exact loss (services outside the cut set
first) and re-inserting them at the largest exact marginal gain (heuristic completion; greedy.py's ejection repair
as the last resort). Optional turbulence (`turb` > 0: Poisson(turb) random container moves per update, turbulent
PSO of Liu & Abraham 2005); canonical setting turb = 0.
Initial swarm: the greedy start + n-1 random perturbations of it (pert * N random container moves), zero velocity.
Parallelism: the n particle updates of an iteration are computed by the P worker processes; pbest/gbest are
updated by the master after each particle returns, gbest used by an iteration is the one at its start.
"""
import time, random
import numpy as np

import gb_common as C

DEF = dict(n=24, w0=0.9, w1=0.4, c1=2.0, c2=2.0, turb=0.0, pert=0.002, pnb=0.8, vmin=1e-3)
EV = (np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0, dtype=np.int64))


def _cd(ind):
    cells = ind[0]
    return {(s, m): c for s, m, c in cells.tolist()} if len(cells) else {}


def _differ(dX, dY):
    out = set()
    for k, c in dX.items():
        if dY.get(k, 0) != c:
            out.add(k[0])
    for k, c in dY.items():
        if dX.get(k, 0) != c:
            out.add(k[0])
    return out


def _bysvc(ind):
    out = {}
    if len(ind[0]):
        for s, m, c in ind[0].tolist():
            out.setdefault(s, {})[m] = c
    return out


@C.handler
def pso_update(X, V, Pb, G, w, c1, c2, turb, pnb, vmin, seed, deadline):
    W = C.W
    ctx = W.ctx
    if W.sx0 is None:
        W.sx0 = [dict(d) for d in W.st.sx]      # between tasks the worker's State is the start
    rnd = random.Random(seed)
    nrng = np.random.default_rng(seed)
    dX, dP, dG = _cd(X), _cd(Pb), _cd(G)
    # velocity update (S-PSO operators)
    vel = {}
    for s, pr, src in zip(V[0].tolist(), V[1].tolist(), V[2].tolist()):
        pr *= w
        if pr >= vmin:
            vel[s] = (pr, src)
    for src, dY, c in ((0, dP, c1), (1, dG, c2)):
        for s in _differ(dX, dY):
            pr = min(1.0, c * rnd.random())
            if pr >= vmin and pr > vel.get(s, (0.0, 0))[0]:
                vel[s] = (pr, src)
    cut = [s for s, (pr, src) in vel.items() if rnd.random() < pr]
    rnd.shuffle(cut)
    # position update
    ctx.begin(X)
    st = ctx.st
    byP, byG = _bysvc(Pb), _bysvc(G)
    sx0 = W.sx0
    grown = set()
    ncopy = 0
    for s in cut:
        dd = (byP if vel[s][1] == 0 else byG).get(s, {})
        tgt = dict(sx0[s])
        for m, c in dd.items():
            v = tgt.get(m, 0) + c
            if v:
                tgt[m] = v
            else:
                tgt.pop(m, None)
        cur = dict(st.sx[s])
        if cur == tgt:
            continue
        ncopy += 1
        for m, c in cur.items():
            t = tgt.get(m, 0)
            if t < c:
                ctx.add(s, m, t - c)
        for m, t in tgt.items():
            c = cur.get(m, 0)
            if t > c:
                ctx.add(s, m, t - c)
                grown.add(m)
    cutset = set(cut)
    pending = []
    for m in grown:
        if not C.exact_ok(C._I, st.mx[m], m):
            pending += C.eject_overload(ctx, m, cutset)
    if pending and not C.place_pending(ctx, pending, seed):
        ctx.revert(); return None
    nt = int(nrng.poisson(turb)) if turb > 0 else 0
    for i in range(nt):
        C.random_move(ctx, rnd, pnb)
    if time.time() > deadline:
        ctx.revert(); return None
    out = ctx.export() if ctx.ok() else None
    ctx.revert()
    if out is None:
        return None
    ks = list(vel.keys())
    Vn = (np.array(ks, dtype=np.int64), np.array([vel[s][0] for s in ks]),
          np.array([vel[s][1] for s in ks], dtype=np.int64))
    return out, Vn, dict(cut=len(cut), copied=ncopy, ejected=len(pending), turb=nt, vel=len(ks))


def run(I, st, val, T, P, seed, t0, cps, params):
    p = dict(DEF); p.update(params or {})
    vm0, v0 = C.setup(I, st)
    deadline = t0 + T
    rec = C.Rec(t0, cps, I.total)
    rnd = random.Random(seed)
    start = (C.EMPTY[0], C.EMPTY[1], C.EMPTY[2], v0)
    S = dict(best=start, n_imp=0, upd=0, failed=0, cut=0, copied=0, ejected=0, turb=0, vel=0)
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
    tasks = [('perturb', (seed * 1000003 + i, kp, p['pnb'], deadline)) for i in range(1, p['n'])]
    res = C.run_tasks(pool, tasks, deadline, rec, on_init)
    X = [start] + [r for r in res if r is not None]
    n = len(X)
    Pb = list(X)
    V = [EV] * n
    G = max(Pb, key=lambda x: x[3])
    t_init = time.time() - t0
    t_s = time.time()
    it = 0

    def on_upd(i, r):
        if i is not None:
            if r is None:
                S['failed'] += 1
            else:
                S['upd'] += 1
                x, v, sd = r
                X[i] = x; V[i] = v
                for k in ('cut', 'copied', 'ejected', 'turb', 'vel'):
                    S[k] += sd[k]
                if x[3] > Pb[i][3] + eps:
                    Pb[i] = x
                take(x)
        rec.tick(S['best'][3], S['best'])

    while time.time() < deadline:
        frac = min(1.0, (time.time() - t_s) / max(1e-9, deadline - t_s))
        w = p['w0'] - (p['w0'] - p['w1']) * frac
        tasks = [('pso_update', (X[i], V[i], Pb[i], G, w, p['c1'], p['c2'], p['turb'], p['pnb'], p['vmin'],
                                 seed * 7919 + it * 1009 + i, deadline)) for i in range(n)]
        C.run_tasks(pool, tasks, deadline, rec, on_upd)
        G = max(Pb, key=lambda x: x[3])
        it += 1
    rec.tick(S['best'][3], S['best'])
    cpu_master = time.process_time() - cpu_m0
    cpu_w = pool.close()
    stats = dict(iters_swarm=it, improved=S['n_imp'], updates=S['upd'], failed=S['failed'], cut_total=S['cut'],
                 copied_total=S['copied'], ejected_total=S['ejected'], turb_total=S['turb'],
                 vel_mean=S['vel'] / max(1, S['upd']), t_init_pop=round(t_init, 3), pert_moves=kp,
                 best_diff_cells=int(len(S['best'][0])), tasks=pool.n_tasks, cpu_master_search=cpu_master,
                 cpu_workers=cpu_w, params=p)
    return S['best'], rec, stats
