"""Relaxed occupancy: lowers the CPU occupancy of an instance by adding copies of randomly chosen existing machines
(in the paper: A21-1 and A22-1 at 0.90 and 0.80; the examples below use M2).

CPU occupancy = sum_s d_s * RequestCPU_s / sum_m TotalCPU_m (raw RASA units; the L = 1e5 scaling cancels).
One RNG stream (numpy default_rng(seed), seed 0): repeatedly draw an ORIGINAL machine uniformly and append a copy
(same TotalCPU / TotalMem, new unique MachineIP 'occ.<n>', InitialDeployingContainers = []), until occupancy <= target.
The targets are processed in decreasing order on the same stream, so M2o90 = M2o94 + further copies (nested).
Services, containers, traffic and compatibility lists are unchanged (M2 has CompatibleMachines '*' for every service).

usage: python make_occ.py --src M2.json --out_dir DIR --targets 0.94,0.90 --names M2o94,M2o90 [--seed 0] [--verify_seed 100]
Writes DIR/<name>.json, DIR/SHA256SUMS (appended/updated) and DIR/make_occ_report.json; with --verify_seed it loads each
instance with core.load (cache redirected to $W/tmp) and checks that the greedy start (greedy.greedy, that seed) is
feasible (core.check).
"""
import argparse, copy, hashlib, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))


def occ(js):
    sv = js['ServiceList']
    dc = sum(len(s['ContainerList']) * float(s['RequestCPU']) for s in sv)
    dm = sum(len(s['ContainerList']) * float(s['RequestMem']) for s in sv)
    cc = sum(float(m['TotalCPU']) for m in js['MachineList'])
    cm = sum(float(m['TotalMem']) for m in js['MachineList'])
    return dc / cc, dm / cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True); ap.add_argument('--out_dir', required=True)
    ap.add_argument('--targets', default='0.94,0.90'); ap.add_argument('--names', default='M2o94,M2o90')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--verify_seed', type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    js = json.load(open(a.src))
    orig = js['MachineList']
    ips = set(m['MachineIP'] for m in orig)
    compat_lists = sum(1 for s in js['ServiceList'] if s['CompatibleMachines'] != '*')
    rng = np.random.default_rng(a.seed)
    c0, m0 = occ(js)
    rep = dict(src=a.src, seed=a.seed, n_machines=len(orig), occ_cpu=c0, occ_mem=m0,
               services_with_compat_lists=compat_lists, out={})
    targets = [float(x) for x in a.targets.split(',')]
    names = a.names.split(',')
    order = sorted(range(len(targets)), key=lambda i: -targets[i])
    cur = copy.deepcopy(js)
    added = []
    for i in order:
        tgt, name = targets[i], names[i]
        while occ(cur)[0] > tgt:
            k = int(rng.integers(len(orig)))
            m = dict(orig[k])
            ip = 'occ.%d' % len(added)
            assert ip not in ips
            m['MachineIP'] = ip
            m['InitialDeployingContainers'] = []
            cur['MachineList'].append(m)
            added.append(k)
        oc, om = occ(cur)
        path = os.path.join(a.out_dir, name + '.json')
        with open(path, 'w') as f:
            json.dump(cur, f)
        h = hashlib.sha256(open(path, 'rb').read()).hexdigest()
        rep['out'][name] = dict(path=path, target=tgt, n_machines=len(cur['MachineList']), n_added=len(added),
                                occ_cpu=oc, occ_mem=om, sha256=h, copied_from=list(added))
    # SHA256SUMS (replace lines of these names)
    sp = os.path.join(a.out_dir, 'SHA256SUMS')
    old = [l for l in (open(sp).read().splitlines() if os.path.exists(sp) else [])
           if not any(l.endswith('  ' + n + '.json') for n in names)]
    old += ['%s  %s.json' % (rep['out'][n]['sha256'], n) for n in names]
    open(sp, 'w').write('\n'.join(old) + '\n')
    if a.verify_seed is not None:
        W = os.environ.get('W', '.')
        os.environ['W'] = os.path.join(W, 'tmp')  # core.load writes its pickle cache under $W/data/inst_cache
        import core
        core.CACHE = os.path.join(os.environ['W'], 'data', 'inst_cache')
        from greedy import greedy
        for n in names:
            I = core.load(rep['out'][n]['path'])
            t0 = time.time()
            st, _ = greedy(I, seed=a.verify_seed)
            tg = time.time() - t0
            coo = st.coo()
            chk = core.check(I, coo)
            rep['out'][n]['verify'] = dict(seed=a.verify_seed, S=int(I.S), M=int(I.M), greedy_time=tg,
                                           greedy_A=core.affinity(I, coo)[1], check=chk)
    for n in names:
        rep['out'][n].pop('copied_from', None) if len(rep['out'][n]['copied_from']) > 2000 else None
    json.dump(rep, open(os.path.join(a.out_dir, 'make_occ_report.json'), 'w'), indent=1, default=float)
    print(json.dumps({n: {k: v for k, v in rep['out'][n].items() if k != 'copied_from'} for n in names},
                     indent=1, default=float))
    print('source occupancy cpu %.4f mem %.4f, machines %d, services with compat lists %d' % (c0, m0, len(orig),
                                                                                             compat_lists))


if __name__ == '__main__':
    main()
