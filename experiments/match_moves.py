"""Containers that a re-placement search moves, at fixed machine IDs and after matching machines of equal capacity (Tables 7 and S18).
moves_fixed   : containers of the placement in force that are on another machine (mig_common.moved); containers of drained machines and new
                containers do not count
moves_matched : the same after renaming machines within each capacity type so that as many containers as possible stay (assignment problem)
Reads the runs of experiments/run_study.py --study replacement; writes $W/results/replacement-moves.csv.
usage: python match_moves.py [BASE ...]   (default M2 F21_1 H22_1)"""
import csv, glob, json, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core
from mig_common import moved, DATA as D
NAME = {'M2': 'M2', 'F21_1': 'A21-1', 'H22_1': 'A22-1'}; CH = {'P1': 'scale-out', 'P3': 'drain'}
ARM = {'repair': 'repair only', 'inc_mu1': 'both phases', 'p2_mu1': 'Phase 2 only', 'lns_mu1': 'LNS', 'scratch': 'from scratch'}
rows = []
for b in sys.argv[1:] or NAME:
    for p in CH:
        for s in range(300, 305):
            n = '%s_%s_b%d' % (b, p, s); I = core.load(D + '/' + n + '.json'); x = np.load(D + '/' + n + '_x0.npz')['coo']; Sa = core.State(I, x); N = int(I.d.sum()); ty = np.unique(I.cap, axis=0, return_inverse=True)[1].ravel()
            for arm in ARM:
                g = glob.glob('%s/runs/mig_%s_%s_%d/solve/*_mig.json' % (W, n, arm, s))
                if not g: print('no run', n, ARM[arm]); continue
                m = json.load(open(g[0])); z = np.load(g[0].replace('_mig.json', '.npz'))['coo']; assert core.check(I, z)['feasible']; A = float(core.affinity(I, z)[1]); assert abs(A - m['ratio']) < 1e-9
                Sb = core.State(I, z); L = np.zeros((I.M, I.M), np.int64)
                for a, c in zip(Sa.sx, Sb.sx):
                    if a and c: L[np.ix_(list(a), list(c))] += np.minimum.outer(list(a.values()), list(c.values()))
                fx = int(moved(z, x)); assert x[:, 2].sum() - L.trace() == fx; stay = 0
                for k in np.unique(ty):
                    q = np.flatnonzero(ty == k); G = L[np.ix_(q, q)]; u, w = linear_sum_assignment(G, maximize=True); stay += G[u, w].sum()
                mt = int(x[:, 2].sum() - stay); rows.append([NAME[b], CH[p], s, ARM[arm], repr(A), N, int(N - x[:, 2].sum()), fx, mt, 100 * fx / N, 100 * mt / N]); print(*rows[-1], flush=True)
os.makedirs(W + '/results', exist_ok=True)
with open(W + '/results/replacement-moves.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow('instance,change,base_seed,search,A,population_after,added_or_displaced,moves_fixed,moves_matched,fixed_percent,matched_percent'.split(',')); w.writerows(rows)
