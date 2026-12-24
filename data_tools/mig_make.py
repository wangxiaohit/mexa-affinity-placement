"""Build the perturbed instances of the incremental re-placement experiment. The paper uses P1 (scale-out)
from this script and the drain P3 of mig_drain.py; P2 is not in the paper. mig_start.py runs this script for the paper's seeds.

Current placement x_cur = MEXA's 60-s placement of seed s on the base instance (mig_common.BASES).
RNG = numpy default_rng([s, 1]) for P1 and default_rng([s, 2]) for P2.
P1 scale-out: round(5%) (at least 1) of the services with non-self traffic (I.adj non-empty) are drawn without
   replacement; each gains ceil(0.2 d_s) containers (new names <svc>__mig<k>, same requests). Then copies of machines
   drawn uniformly (with replacement) from the original machines are appended (IP MIGADD_<k>, same TotalCPU/TotalMem)
   until total-demand / total-capacity is no higher than before for both CPU and memory. Old containers keep their
   machines, new containers are unplaced.
P2 drain: round(2%) (at least 1) of the machines are drawn without replacement and removed; for each a new empty
   machine of the same type (same TotalCPU/TotalMem; IP MIGREP_<k>) is appended. Retained machines keep their order.
   Containers of drained machines are unplaced.
(Compatibility: both bases use CompatibleMachines '*' everywhere; asserted.)
The perturbed JSON lists x0 (the mapped current placement) as InitialDeployingContainers, so core.load(...).x0 == x0
(asserted). RASA's repo reads that field only for its own before/after report.
Also builds the repair-only placement (mig_common.do_repair) and checks it with core.check.
usage: python mig_make.py [--only M2_P2_b200,...]
"""
import os, sys, json, math, time, argparse
import numpy as np

W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core
import mig_common as MC


def occ(I_d, req, cap):
    return (I_d[:, None] * req).sum(0) / cap.sum(0)


def make(base, pert, seed):
    src, resp = MC.BASES[base]
    name = MC.inst_name(base, pert, seed)
    P = MC.paths(name)
    js = json.load(open(src))
    I = core.load(src)
    assert all(s['CompatibleMachines'] == '*' for s in js['ServiceList'])
    cur = np.load(resp % seed + '.npz')['coo']
    a_cur, r_cur = core.affinity(I, cur)
    chk_cur = core.check(I, cur)
    assert chk_cur['feasible'], chk_cur
    r_json = json.load(open(resp % seed + '.json'))['ratio']
    rng = np.random.default_rng([seed, 1 if pert == 'P1' else 2])
    occ0 = occ(I.d, I.req, I.cap)
    svcs = [dict(s) for s in js['ServiceList']]
    mach_old = js['MachineList']
    st = dict(base=base, pert=pert, seed=seed, name=name, S=I.S, M_old=I.M, N_old=int(I.d.sum()),
              A_cur_orig=r_cur, A_cur_orig_json=r_json, occ_before=occ0.tolist())
    if pert == 'P1':
        tr = [s for s in range(I.S) if I.adj[s]]
        k = max(1, int(round(0.05 * len(tr))))
        chosen = sorted(int(s) for s in rng.choice(tr, size=k, replace=False))
        add = {s: int(math.ceil(0.2 * I.d[s])) for s in chosen}
        d1 = I.d.copy()
        for s, a in add.items():
            d1[s] += a
            svcs[s]['ContainerList'] = list(svcs[s]['ContainerList']) + ['%s__mig%d' % (svcs[s]['Service'], j)
                                                                        for j in range(a)]
        dem1 = (d1[:, None] * I.req).sum(0)
        capt = I.cap.sum(0).copy()
        added = []
        while (dem1 / capt > occ0).any():
            m = int(rng.integers(I.M))
            added.append(m)
            capt += I.cap[m]
        keep = list(range(I.M))
        new_src = added
        new_ip = ['MIGADD_%d' % j for j in range(len(added))]
        x0 = cur.copy()
        st.update(services_traffic=len(tr), services_scaled=k, containers_added=int(sum(add.values())),
                  machines_added=len(added), machines_drained=0, scaled_services=chosen,
                  added_from=added)
    else:
        nd = max(1, int(round(0.02 * I.M)))
        drained = sorted(int(m) for m in rng.choice(I.M, size=nd, replace=False))
        ds = set(drained)
        keep = [m for m in range(I.M) if m not in ds]
        new_src = drained
        new_ip = ['MIGREP_%d' % j for j in range(nd)]
        nidx = {m: i for i, m in enumerate(keep)}
        x0 = np.array([(s, nidx[m], c) for s, m, c in cur if int(m) in nidx], dtype=np.int64)
        x0 = x0[np.lexsort((x0[:, 1], x0[:, 0]))]
        on_drained = int(sum(c for s, m, c in cur if int(m) in ds))
        st.update(services_scaled=0, containers_added=0, machines_added=0, machines_drained=nd,
                  drained=drained, drained_nonempty=int(len(set(int(m) for s, m, c in cur) & ds)),
                  containers_on_drained=on_drained)
    # machine list in the new index order: retained (old order) then new
    mlist = []
    for m in keep:
        mo = mach_old[m]
        mlist.append(dict(MachineIP=mo['MachineIP'], TotalCPU=mo['TotalCPU'], TotalMem=mo['TotalMem'],
                          InitialDeployingContainers=[]))
    for ip, m in zip(new_ip, new_src):
        mo = mach_old[m]
        mlist.append(dict(MachineIP=ip, TotalCPU=mo['TotalCPU'], TotalMem=mo['TotalMem'],
                          InitialDeployingContainers=[]))
    nxt = [0] * I.S       # x0 containers take each service's first (old) container names
    for s, m, c in x0:
        s, m, c = int(s), int(m), int(c)
        names = svcs[s]['ContainerList'][nxt[s]:nxt[s] + c]
        assert len(names) == c
        nxt[s] += c
        mlist[m]['InitialDeployingContainers'].extend(names)
    out = dict(ServiceList=svcs, MachineList=mlist, TrafficList=js['TrafficList'])
    os.makedirs(MC.DATA, exist_ok=True)
    tmp = P['json'] + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f)
    os.replace(tmp, P['json'])
    np.savez_compressed(P['x0'], coo=x0)
    I2 = core.load(P['json'])
    assert I2.S == I.S and np.array_equal(I2.x0, x0), 'x0 mismatch'
    assert len(set(I2.ips)) == I2.M
    occ1 = occ(I2.d, I2.req, I2.cap)
    pend = MC.unplaced_list(I2, x0)
    a_x0, r_x0 = core.affinity(I2, x0)
    st.update(M_new=I2.M, N_new=int(I2.d.sum()), unplaced=len(pend), unplaced_frac=len(pend) / float(I2.d.sum()),
              occ_after=occ1.tolist(), A_x0_partial=r_x0, cbar=MC.cbar(I2), total_traffic=I2.total)
    # repair-only placement
    try:
        rep, dt, ej = MC.do_repair(I2, x0, seed)
        chk = core.check(I2, rep)
        a_r, r_r = core.affinity(I2, rep)
        st.update(repair_ok=True, repair_time=dt, repair_moved=ej, repair_A=r_r, repair_feasible=chk['feasible'],
                  repair_check=chk)
        np.savez_compressed(P['rep'], coo=rep)
        json.dump(dict(runtime=0.0, repair_runtime=dt, method='repair', inst=name, ratio=r_r, moved=ej,
                       note='runtime 0: a search from this start (run.py --start file:) gets its full T; repair time is reported '
                            'by the repair-only job'), open(P['repj'], 'w'), indent=1)
    except Exception as e:      # report, keep going
        st.update(repair_ok=False, repair_error=repr(e))
    json.dump(st, open(P['meta'], 'w'), indent=1, default=float)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    only = set(x for x in a.only.split(',') if x)
    rows = []
    for base in MC.BASES:
        for pert in MC.PERTS:
            for s in MC.SEEDS:
                n = MC.inst_name(base, pert, s)
                if only and n not in only:
                    continue
                t = time.time()
                st = make(base, pert, s)
                rows.append(st)
                print('%-14s A_cur=%.4f scaled=%d +cont=%d +mach=%d drained=%d unplaced=%d (%.2f%%) '
                      'occ %.4f/%.4f -> %.4f/%.4f | repair ok=%s feas=%s moved=%s A=%.4f t=%.2fs | %.0fs' % (
                          n, st['A_cur_orig'], st['services_scaled'], st['containers_added'], st['machines_added'],
                          st['machines_drained'], st['unplaced'], 100 * st['unplaced_frac'], st['occ_before'][0],
                          st['occ_before'][1], st['occ_after'][0], st['occ_after'][1], st.get('repair_ok'),
                          st.get('repair_feasible'), st.get('repair_moved'), st.get('repair_A', float('nan')),
                          st.get('repair_time', float('nan')), time.time() - t), flush=True)
    bad = [r['name'] for r in rows if not (r.get('repair_ok') and r.get('repair_feasible'))]
    print('repair failures / infeasible:', bad or 'none')


if __name__ == '__main__':
    main()
