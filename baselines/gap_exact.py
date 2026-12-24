"""Exact affinity optimum (or proven bound) of a small instance with Gurobi.

  max  ( C + sum_e w_e sum_m z_em ) / total
  s.t. sum_m x_sm = d_s                                  (demand)
       sum_s req_sr x_sm <= cap_mr                       (capacity, r = CPU, Mem)
       z_em <= x_im / d_i,  z_em <= x_jm / d_j           (affinity linearisation)
       x_sm in Z, 0 <= x_sm <= ub_sm,  z_em >= 0
Edges e = {i, j} aggregate both directions of a traffic pair (the score is symmetric); self pairs
contribute a constant C (min(x/d, x/d) summed over m = 1). Tightening:
  * ub_sm = min(d_s, floor(cap_m / req_s) per resource), 0 where s is not allowed on m;
  * z_em only on machines where both endpoints are allowed;
  * --symbreak 1 (optional, OFF by default): machines with identical capacity and identical
    compatibility membership are interchangeable, so we order them by CPU load (load_m >= load_m'
    for consecutive machines of a class); valid because any solution can be permuted into that
    order. In a trial it gave a worse bound; the paper's runs use 0.
Warm start: greedy.greedy placement (the runners' --start greedy).

The Gurobi banner / licence lines are never printed or logged: the environment is started with
OutputFlag 0, the solver log goes through a message callback that drops lines matching
WLS|Licen[cs]e before writing.

usage: python gap_exact.py --inst PATH --T 1200 --threads 8 --out DIR [--seed 0] [--symbreak 0] [--tag x]
Writes DIR/<inst>_exact[_tag].json (+ .npz incumbent placement, .log filtered solver log).
"""
import argparse, json, os, re, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core

LIC_RE = re.compile(r'WLS|Licen[cs]e|registered to', re.I)


def edges(I):
    w = {}
    const = 0.0
    for a, b, x in zip(I.pi, I.pj, I.pw):
        a, b = int(a), int(b)
        if a == b:
            const += float(x)
            continue
        k = (min(a, b), max(a, b))
        w[k] = w.get(k, 0.0) + float(x)
    return [(a, b, x) for (a, b), x in sorted(w.items()) if x > 0], const


def machine_classes(I):
    cls = {}
    for m in range(I.M):
        sig = (float(I.cap[m, 0]), float(I.cap[m, 1]),
               tuple(bool(core.allowed(I, s, m)) for s in range(I.S)) if I.has_compat else ())
        cls.setdefault(sig, []).append(m)
    return [v for v in cls.values() if len(v) > 1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--inst', required=True)
    ap.add_argument('--T', type=float, default=1200)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--gap', type=float, default=1e-6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--symbreak', type=int, default=0)
    ap.add_argument('--warm', type=int, default=1)
    ap.add_argument('--params', default='{}', help='extra Gurobi parameters as json')
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    I = core.load(a.inst)
    name = '%s_exact%s' % (I.name, ('_' + a.tag) if a.tag else '')
    final = os.path.join(a.out, name + '.json')
    if os.path.exists(final):
        print('already done, nothing was run: %s exists. To run again, delete it or choose another --out or --tag.' % final); return
    import gurobipy as gp
    from gurobipy import GRB

    t_build0 = time.time()
    E, const = edges(I)
    tot = I.total
    ub = np.zeros((I.S, I.M))
    for s in range(I.S):
        for m in range(I.M):
            if core.allowed(I, s, m):
                k = I.d[s]
                for r in range(2):
                    if I.req[s, r] > 0:
                        k = min(k, int(np.floor(I.cap[m, r] / I.req[s, r] + 1e-9)))
                ub[s, m] = k
    env = gp.Env(empty=True)
    env.setParam('OutputFlag', 0)
    env.start()
    mdl = gp.Model('gap', env=env)
    mdl.Params.LogToConsole = 0
    mdl.Params.OutputFlag = 1
    mdl.Params.Threads = a.threads
    mdl.Params.TimeLimit = a.T
    mdl.Params.MIPGap = a.gap
    mdl.Params.MIPGapAbs = 0.0
    mdl.Params.Seed = a.seed
    for k, v in json.loads(a.params).items():
        mdl.setParam(k, v)
    x = {}
    for s in range(I.S):
        for m in range(I.M):
            if ub[s, m] > 0:
                x[s, m] = mdl.addVar(lb=0, ub=ub[s, m], vtype=GRB.INTEGER, name='x[%d,%d]' % (s, m))
    z = {}
    obj = gp.LinExpr()
    for e, (i, j, w) in enumerate(E):
        for m in range(I.M):
            if (i, m) in x and (j, m) in x:
                v = mdl.addVar(lb=0, ub=1, name='z[%d,%d]' % (e, m))
                z[e, m] = v
                mdl.addLConstr(v <= x[i, m] * (1.0 / I.d[i]))
                mdl.addLConstr(v <= x[j, m] * (1.0 / I.d[j]))
                obj.add(v, w / tot)
    mdl.setObjective(obj + const / tot, GRB.MAXIMIZE)
    for s in range(I.S):
        mdl.addLConstr(gp.quicksum(x[s, m] for m in range(I.M) if (s, m) in x) == int(I.d[s]))
    for m in range(I.M):
        for r in range(2):
            mdl.addLConstr(gp.quicksum(I.req[s, r] / I.cap[m, r] * x[s, m] for s in range(I.S) if (s, m) in x) <= 1.0)
    classes = machine_classes(I)
    n_sym = 0
    if a.symbreak:
        for ms in classes:
            for m1, m2 in zip(ms[:-1], ms[1:]):
                mdl.addLConstr(gp.quicksum(I.req[s, 0] / I.cap[m1, 0] * x[s, m1] for s in range(I.S) if (s, m1) in x)
                               >= gp.quicksum(I.req[s, 0] / I.cap[m2, 0] * x[s, m2] for s in range(I.S) if (s, m2) in x))
                n_sym += 1
    # warm start
    start_ratio = None
    t_greedy = 0.0
    if a.warm:
        from greedy import greedy
        tg = time.time()
        st, _ = greedy(I, seed=0)
        t_greedy = time.time() - tg
        coo = st.coo()
        if a.symbreak:
            # permute machines inside each class into non-increasing CPU-load order
            perm = np.arange(I.M)
            load = st.used[:, 0] / I.cap[:, 0]
            for ms in classes:
                order = sorted(ms, key=lambda m: -load[m])
                for dst, src in zip(ms, order):
                    perm[src] = dst
            coo = coo.copy(); coo[:, 1] = perm[coo[:, 1]]
        xs = np.zeros((I.S, I.M))
        for s, m, c in coo:
            xs[s, m] = c
        for (s, m), v in x.items():
            v.Start = xs[s, m]
        for (e, m), v in z.items():
            i, j, _ = E[e]
            v.Start = min(xs[i, m] / I.d[i], xs[j, m] / I.d[j])
        start_ratio = core.affinity(I, coo)[1]
    t_build = time.time() - t_build0

    logp = os.path.join(a.out, name + '.log')
    logf = open(logp, 'w')
    traj = []
    last = [-1e9]
    t_opt0 = [None]

    def cb(model, where):
        if where == GRB.Callback.MESSAGE:
            msg = model.cbGet(GRB.Callback.MSG_STRING)
            if not LIC_RE.search(msg):
                logf.write(msg)
        elif where == GRB.Callback.MIP:
            t = model.cbGet(GRB.Callback.RUNTIME)
            if t - last[0] >= 5.0:
                last[0] = t
                traj.append((round(t, 2), model.cbGet(GRB.Callback.MIP_OBJBST), model.cbGet(GRB.Callback.MIP_OBJBND),
                             model.cbGet(GRB.Callback.MIP_NODCNT)))

    t0 = time.time()
    mdl.optimize(cb)
    wall = time.time() - t0
    logf.close()
    status = {GRB.OPTIMAL: 'optimal', GRB.TIME_LIMIT: 'time_limit', GRB.INFEASIBLE: 'infeasible'}.get(mdl.Status, str(mdl.Status))
    res = dict(inst=I.name, method='exact', S=int(I.S), M=int(I.M), containers=int(I.d.sum()), edges=len(E),
               n_x=len(x), n_z=len(z), n_sym=n_sym, sym_classes=[len(c) for c in classes], symbreak=a.symbreak,
               warm=a.warm, start_ratio=start_ratio, threads=a.threads, T=a.T, mipgap_param=a.gap, seed=a.seed,
               params=json.loads(a.params), status=status, runtime=mdl.Runtime, wall=wall, t_build=t_build,
               t_greedy=t_greedy, nodes=mdl.NodeCount, solcount=mdl.SolCount,
               bound=mdl.ObjBound, gurobi_version='.'.join(map(str, gp.gurobi.version())),
               host_time=time.strftime('%Y-%m-%d %H:%M:%S'), traj=traj)
    if mdl.SolCount > 0:
        xs = {}
        for (s, m), v in x.items():
            c = int(round(v.X))
            if c > 0:
                xs[(s, m)] = c
        coo = core.coo_from_dict(xs)
        aff, ratio = core.affinity(I, coo)
        res.update(incumbent=mdl.ObjVal, ratio=ratio, feasible=core.check(I, coo), mipgap=mdl.MIPGap,
                   proven_optimal=(status == 'optimal'))
        np.savez_compressed(os.path.join(a.out, name + '.npz'), coo=coo)
    with open(final + '.tmp', 'w') as f:
        json.dump(res, f, indent=1, default=float)
    os.replace(final + '.tmp', final)
    print(json.dumps({k: res.get(k) for k in ('inst', 'status', 'incumbent', 'ratio', 'bound', 'mipgap', 'runtime',
                                              'nodes', 'start_ratio', 'n_x', 'n_z', 'n_sym')}, default=float))
    mdl.dispose(); env.dispose()


if __name__ == '__main__':
    main()
