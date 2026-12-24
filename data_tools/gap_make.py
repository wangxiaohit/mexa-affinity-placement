"""Optimality-gap sub-instances: small instances cut from M2 so that an exact MIP (gap_exact.py) can
prove (or tightly bound) the optimum, against which the heuristics are measured.

Machines: M machines, stratified by machine type (TotalCPU, TotalMem) so the type mix follows M2's
(largest-remainder quotas; ties in the remainders broken by the sampling seed); the concrete
machines within a type are drawn at random with the seed.

Services: heaviest-edge expansion over the (undirected, aggregated) call graph. The root is drawn
at random (seed) among the 50 heaviest (traffic strength) not-yet-examined services with at most
dmax containers. Then repeatedly the unselected neighbour with the largest traffic to the
selected set is examined and added whole (all its containers) if
  * total CPU demand <= occ_cpu(M2) * sub-instance CPU capacity (0.971), same for memory (0.407),
  * the container count stays <= cpm_max * M (container budget), and
  * the service has <= dmax = dmax_per_m * M containers;
otherwise it is skipped (never re-examined) and the expansion continues. When the frontier is
empty, a new heavy root is drawn. Stops when the container budget is (almost) used or no root is
left. Traffic: all pairs with both endpoints selected. Compatibility lists are kept (restricted
to the sampled machines; M2 has '*' everywhere).
Rejection: a draw is redrawn (same rng stream) unless it has >= min_edges call edges, CPU
occupancy >= occ_min and a feasible greedy placement; 100 draws max, then the feasible draw with
the highest occupancy is kept (selection_attempts / occ_cpu in the meta file show what happened).

The greedy start (greedy.greedy, the runners' --start greedy) must be feasible; its placement is
written as InitialDeployingContainers (RASA only uses that field in its before/after report).

The six instances of the paper: G10_1..3 (10 machines, seeds
1-3) and G20_4..6 (20 machines, seeds 4-6), container budget 40/machine (CPU cap binds first, at
about 28-30 containers/machine), occ_min 0.95, dmax = 1.0 * M.

usage: python gap_make.py --inst M2.json --M 10 --seed 1 --out $W/data/instances/G10_1.json [--cpm_max 40]
       python gap_make.py --all   (the six instances)
"""
import argparse, json, os, sys, heapq
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core

W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
M2 = os.path.join(W, 'data/instances/M2.json')
OUTD = os.path.join(W, 'data/instances')
STD = [(10, 1), (10, 2), (10, 3), (20, 4), (20, 5), (20, 6)]
CPM_STD = {10: 40, 20: 40}  # container budget per machine: loose, so the occupancy cap binds first


def sample_machines(I, M, rng):
    types = {}
    for m in range(I.M):
        types.setdefault((I.cap[m, 0], I.cap[m, 1]), []).append(m)
    keys = sorted(types, key=lambda k: -len(types[k]))
    share = np.array([len(types[k]) for k in keys]) * M / I.M
    q = np.floor(share).astype(int)
    rem = share - q
    tie = rng.uniform(0, 1e-9, size=len(keys))
    for t in np.argsort(-(rem + tie))[:M - q.sum()]:
        q[t] += 1
    mk = []
    for k, n in zip(keys, q):
        if n:
            mk += list(rng.choice(types[k], size=n, replace=False))
    return np.sort(np.array(mk, dtype=np.int64)), {str(tuple(float(v) / core.L for v in k)): int(n) for k, n in zip(keys, q) if n}


def select_services(I, cap_sel, budget, rng, n_roots=50, dmax=None):
    occ = (I.d[:, None] * I.req).sum(0) / I.cap.sum(0)
    lim = occ * cap_sel * 1.0000001
    dmax = dmax or max(1, budget // 4)
    strength = np.array([sum(I.adj[s].values()) for s in range(I.S)])
    # roots: the n_roots heaviest not-yet-examined services (the pool slides down the strength order
    # when a component is exhausted, so the expansion can keep filling to the occupancy cap)
    elig = [s for s in np.argsort(-strength) if strength[s] > 0 and I.d[s] <= dmax]
    chosen, seen = [], set()
    dem = np.zeros(2)
    ncont = 0
    roots_used = []
    key = {}
    heap = []
    while True:
        if not heap:
            cand = [s for s in elig if s not in seen][:n_roots]
            if not cand or ncont >= 0.98 * budget:
                break
            r = int(rng.choice(cand))
            roots_used.append(r)
            heap = [(-np.inf, r)]
            key[r] = np.inf
        _, s = heapq.heappop(heap)
        if s in seen:
            continue
        seen.add(s)
        need = I.d[s] * I.req[s]
        if I.d[s] <= dmax and ncont + I.d[s] <= budget and ((dem + need) <= lim).all():
            chosen.append(int(s)); dem += need; ncont += int(I.d[s])
            for t, w in I.adj[s].items():
                if t not in seen:
                    key[t] = key.get(t, 0.0) + w
                    heapq.heappush(heap, (-key[t], int(t)))
        if ncont >= 0.98 * budget:
            break
    return sorted(chosen), dem, occ, roots_used


def build(js, I, chosen, mk):
    names = set(I.svc_names[s] for s in chosen)
    ips = set(I.ips[m] for m in mk)
    svc = []
    for s in chosen:
        x = dict(js['ServiceList'][s])
        if x['CompatibleMachines'] != '*':
            x['CompatibleMachines'] = [ip for ip in x['CompatibleMachines'] if ip in ips]
        svc.append(x)
    mach = [dict(js['MachineList'][m], InitialDeployingContainers=[]) for m in mk]
    traf = [t for t in js['TrafficList'] if t['Service1'] in names and t['Service2'] in names]
    return svc, mach, traf


def make(inst, M, seed, out, cpm_max=6, dmax_per_m=0.4, min_edges=24, occ_min=0.0):
    js = json.load(open(inst))
    I = core.load(inst)
    rng = np.random.default_rng(seed)
    mk, mix = sample_machines(I, M, rng)
    cap_sel = I.cap[mk].sum(0)
    budget = int(cpm_max * M)
    dmax = max(1, int(round(dmax_per_m * M)))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + '.tmp.json'
    from greedy import greedy
    # rejection step: redraw the root (same rng stream) until the selection has >= min_edges call edges,
    # CPU occupancy >= occ_min and a feasible greedy placement (100 draws max; else the best draw by
    # occupancy among those with a feasible greedy is kept and flagged)
    best = None
    for attempt in range(1, 101):
        chosen, dem, occ, roots = select_services(I, cap_sel, budget, rng, dmax=dmax)
        cs = set(chosen)
        ne = sum(1 for s in chosen for t in I.adj[s] if t in cs) // 2
        occ_cpu = dem[0] / cap_sel[0]
        if ne < min_edges or (best is not None and occ_cpu <= best[0]):
            continue
        svc, mach, traf = build(js, I, chosen, mk)
        json.dump(dict(ServiceList=svc, MachineList=mach, TrafficList=traf), open(tmp, 'w'))
        J = core.load(tmp, use_cache=False)
        st, _ = greedy(J, seed=0)
        coo = st.coo()
        chk = core.check(J, coo)
        if not chk['feasible']:
            continue
        best = (occ_cpu, chosen, dem, occ, roots, svc, mach, traf, J, coo, chk, attempt)
        if occ_cpu >= occ_min:
            break
    if best is None:
        raise SystemExit('no draw with >= %d edges and a feasible greedy in 100 attempts (M=%d seed=%d dmax=%d)'
                         % (min_edges, M, seed, dmax))
    occ_cpu, chosen, dem, occ, roots, svc, mach, traf, J, coo, chk, attempt = best
    aff, gratio = core.affinity(J, coo)
    by_m = {m: [] for m in range(J.M)}
    nxt = [0] * J.S
    for s, m, c in coo:
        by_m[int(m)] += J.cont_names[int(s)][nxt[s]:nxt[s] + int(c)]
        nxt[s] += int(c)
    for m in range(J.M):
        mach[m]['InitialDeployingContainers'] = by_m[m]
    json.dump(dict(ServiceList=svc, MachineList=mach, TrafficList=traf), open(out, 'w'))
    os.remove(tmp)
    J = core.load(out, use_cache=False)
    # statistics
    adjn = sum(len(a) for a in J.adj) // 2
    comps, seen = [], set()
    for s in range(J.S):
        if s in seen:
            continue
        q, c = [s], 0
        seen.add(s)
        while q:
            u = q.pop(); c += 1
            for v in J.adj[u]:
                if v not in seen:
                    seen.add(v); q.append(v)
        comps.append(c)
    one_cpu = J.cap[:, 0].max()
    meta = dict(name=J.name, src=os.path.basename(inst), M=int(J.M), sample_seed=int(seed), cpm_max=cpm_max,
                container_budget=budget, service_dmax=dmax, min_edges=min_edges, occ_min=occ_min, selection_attempts=attempt, machine_mix=mix, machine_types=len(mix),
                S=int(J.S), containers=int(J.d.sum()), containers_per_machine=float(J.d.sum() / J.M),
                d_max=int(J.d.max()), d_mean=float(J.d.mean()),
                traffic_pairs=int(len(J.pw)), undirected_edges=int(adjn), components=sorted(comps, reverse=True),
                occ_cpu=float(dem[0] / cap_sel[0]), occ_mem=float(dem[1] / cap_sel[1]),
                occ_cap_cpu=float(occ[0]), occ_cap_mem=float(occ[1]),
                demand_in_largest_machines_cpu=float(dem[0] / one_cpu),
                traffic_share_of_M2=float(sum(t['Traffic'] for t in traf) / I.total),
                roots=[I.svc_names[r] for r in roots],
                greedy_feasible=bool(chk['feasible']), greedy_ratio=float(gratio))
    json.dump(meta, open(out.replace('.json', '.meta.json'), 'w'), indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inst', default=M2)
    ap.add_argument('--M', type=int); ap.add_argument('--seed', type=int); ap.add_argument('--out')
    ap.add_argument('--cpm_max', type=float, default=0, help='container budget per machine (0: standard per M)')
    ap.add_argument('--dmax_per_m', type=float, default=1.0,
                    help='max containers of one service = this * M (0.4: no 24-edge draw at M=10; 2-4: fewer, '
                         'bigger services, 25-48 edges and lower density)')
    ap.add_argument('--min_edges', type=int, default=24)
    ap.add_argument('--occ_min', type=float, default=0.95, help='redraw selections with lower CPU occupancy')
    ap.add_argument('--all', action='store_true')
    a = ap.parse_args()
    jobs = [(M, s, os.path.join(OUTD, 'G%d_%d.json' % (M, s))) for M, s in STD] if a.all else [(a.M, a.seed, a.out)]
    metas = []
    for M, s, out in jobs:
        cpm = a.cpm_max if a.cpm_max > 0 else CPM_STD.get(M, 40)
        m = make(a.inst, M, s, out, cpm, a.dmax_per_m, a.min_edges, a.occ_min)
        metas.append(m)
        print(json.dumps({k: m[k] for k in ('name', 'M', 'S', 'containers', 'containers_per_machine', 'undirected_edges',
                                            'occ_cpu', 'occ_mem', 'components', 'd_max', 'selection_attempts',
                                            'greedy_feasible', 'greedy_ratio')}))
    if a.all:
        json.dump(metas, open(os.path.join(OUTD, 'manifest.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
