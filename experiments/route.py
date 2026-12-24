"""Rescore saved placements under two routers other than the one A assumes; writes routing.csv.
A           : a call is served on the caller's machine as far as the callee's replica shares allow: sum_m min(p_a(m), p_b(m))
local first : a call from a to b stays on the caller's machine whenever a replica of b runs there (load ignored):
              sum_m p_a(m) [x_b(m) > 0], which is at least the pair's share in A in either direction
round robin : the callee's replica is drawn in proportion to replica counts: sum_m p_a(m) p_b(m)
Directions of the calls. Alibaba instances: as recorded in the trace, each pair weighted by its calls in each direction
($W/data/trace/dir2021.csv, dir2022.csv from data_tools/call_directions.py). RASA's instances list each pair once and do not say which service calls:
local_first takes the service listed first (Service1) as the caller, local_first_reversed the one listed second (Service2).
Placements: the main runs of MEXA, METIS+LNS and LNS (seeds 300-304) and the saved 60-s placements of every other method,
all read from $W/runs (infeasible ones are skipped). Writes $W/results/routing.csv.
"""
import sys, os, re, glob, json, csv, numpy as np, scipy.sparse as sp
W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md'); DIRS = W + '/data/trace'; OUT = W + '/results/routing.csv'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core
base = {i: W + '/data/instances/%s.json' % i for i in ['M1', 'M2', 'M3', 'M4', 'F21_full', 'F21_1', 'F21_2', 'F21_3', 'F22_L', 'H22_1', 'H22_2', 'H22_3']}
name = {'M1': 'M1', 'M2': 'M2', 'M3': 'M3', 'M4': 'M4', 'F21_full': 'A21-full', 'F21_1': 'A21-1', 'F21_2': 'A21-2',
        'F21_3': 'A21-3', 'H22_1': 'A22-1', 'H22_2': 'A22-2', 'H22_3': 'A22-3', 'F22_L': 'A22-L'}
arms = {'traffic': 'MEXA', 'ml': 'METIS+LNS', 'lns': 'LNS'}
others = {'RASA': 'rasa', 'Ma et al.': 'ma', 'METIS': 'metis', 'classic LS': 'ls', 'Lv et al.': 'lv', 'GA': 'ga', 'PSO': 'pso', 'POP': 'pop',
          'Hu et al.': 'applsci19', 'K8s+': 'k8splus'}
calls = {y: {(r['um'], r['dm']): int(r['n']) for r in csv.DictReader(open('%s/dir%s.csv' % (DIRS, y)))} for y in ('2021', '2022')}


def forward(i, I):
    """Share of each listed pair's calls made by its first service; None on RASA's instances."""
    if i[0] == 'M': return None
    c = calls['2021' if i.startswith('F21') else '2022']; nm = I.svc_names
    f = np.array([c.get((nm[a], nm[b]), 0) for a, b in zip(I.pi, I.pj)], float)
    g = np.array([c.get((nm[b], nm[a]), 0) for a, b in zip(I.pi, I.pj)], float)
    assert (f + g > 0).all() and np.allclose((f + g) / (f + g).sum(), I.pw / I.total, rtol=1e-9)
    return f / (f + g)


def score(I, th, coo):
    P = sp.csr_matrix((coo[:, 2] / I.d[coo[:, 0]], (coo[:, 0], coo[:, 1])), shape=(I.S, I.M))
    Pa, Pb = P[I.pi], P[I.pj]; w = I.pw / I.total
    loc, rr, ab, ba = (np.asarray(x.sum(axis=1)).ravel() for x in (Pa.minimum(Pb), Pa.multiply(Pb), Pa.multiply(Pb > 0), Pb.multiply(Pa > 0)))
    assert (ab >= loc - 1e-12).all() and (ba >= loc - 1e-12).all()
    lf, rev = (float(w @ ab), float(w @ ba)) if th is None else (float(w @ (th * ab + (1 - th) * ba)), '')
    return float(w @ loc), lf, rev, float(w @ rr)


rows = []
for i in name:
    I = core.load(base[i]); th = forward(i, I)
    for arm, meth in arms.items():
        for s in range(300, 305):
            fs = [f for f in glob.glob('%s/runs/V_%s_%s_%d/solve/*.npz' % (W, i, arm, s)) if not f.endswith('_cp60.npz')]
            if not fs: continue  # not run
            assert len(fs) == 1, fs
            r = score(I, th, np.load(fs[0])['coo'])
            assert abs(r[0] - json.load(open(fs[0].replace('.npz', '.json')))['ratio']) < 1e-9
            rows.append((name[i], meth, s, *r))
    for meth, t in others.items():
        for d in sorted(glob.glob('%s/runs/eq_%s_%s_*' % (W, i, t))):
            for f in glob.glob(d + '/solve/*.npz'):
                if re.search(r"_cp\d+\.npz$", f): continue  # intermediate checkpoints
                coo = np.load(f)['coo']
                if len(coo) == 0 or not core.check(I, coo)['feasible']: continue
                rows.append((name[i], meth, int(d.rsplit('_', 1)[1]), *score(I, th, coo)))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w', newline='') as fh:
    wr = csv.writer(fh); wr.writerow(['instance', 'method', 'seed', 'A', 'local_first', 'local_first_reversed', 'round_robin'])
    for r in rows: wr.writerow([r[0], r[1], r[2]] + [str(v) for v in r[3:]])
