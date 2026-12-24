"""Targets that can gain (Table 9 of the paper): share of the drawn targets where a partner of the moving service has a larger share.
Placements: the greedy start and the final placement of a 60-s run of MEXA. Eight random disjoint machine sets are drawn as in Phase 1.
A target h of a container of s can gain if some traffic partner t of s has a larger share on h than s (x_th/d_t - x_sh/d_s > 0).
uniform: random own machine, random resident s, random own target. rule: edge by traffic, random orientation, up to three own hosts of t,
largest gap. random: the same hosts, a random one. usage: target_stats.py INSTANCE SEED   (paper: M2, M4 and F21_1 with seed 300)"""
import sys, json, glob, random
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import numpy as np, core
from greedy import greedy
W = (os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')) + '/'; WR = W
INST, SEED = sys.argv[1], int(sys.argv[2])
P = {k: W + 'data/instances/%s.json' % k for k in ('M2', 'M4', 'F21_1')}
N = 200000
for inst, f in ((INST, P[INST]),):
    I = core.load(f)
    fn = glob.glob(WR + 'runs/V_%s_traffic_%d' % (inst, SEED) + '/solve/%s_hyb_greedy_T60_P8_s%d.npz' % (inst, SEED)); assert len(fn) == 1, fn; fn = fn[0]
    for name, st in (('start', None), ('final', core.State(I, np.load(fn)['coo']))):
        if st is None:
            r = greedy(I, seed=SEED); st = r[0] if isinstance(r, tuple) else r
            if not hasattr(st, 'sx'): st = core.State(I, st)
        rnd = random.Random(0); perm = list(range(I.M)); rnd.shuffle(perm); own = np.empty(I.M, int)
        for k, m in enumerate(perm): own[m] = k % 8
        sets = [[m for m in range(I.M) if own[m] == w] for w in range(8)]
        share = lambda s, m: st.mx[m].get(s, 0) / I.d[s]
        def useful(s, h): return any(t in I.adj[s] and c / I.d[t] > share(s, h) for t, c in st.mx[h].items())
        u = n = 0
        for i in range(N):
            M = sets[i % 8]; g = rnd.choice(M)
            if not st.mx[g]: continue
            R = list(st.mx[g]); s = rnd.choice(R)
            for _ in range(3):                                  # as cls_kern.propose_uniform: redraw up to 3 times for a service with partners
                if I.adj[s]: break
                s = rnd.choice(R)
            h = rnd.choice(M)
            if h == g: continue
            n += 1; u += useful(s, h)
        E = [(a, b, w) for a in range(I.S) for b, w in I.adj[a].items() if a < b]
        ls = np.array([w for a, b, w in E], float)   # MEXA draws edges by traffic
        ks = np.random.default_rng(0).choice(len(E), size=N, p=ls / ls.sum()); r1 = r2 = nr = 0
        hosts = {}
        for i, k in enumerate(ks):
            a, b, w = E[k]; s, t = (a, b) if rnd.random() < .5 else (b, a); o = i % 8
            if (t, o) not in hosts: hosts[t, o] = [m for m in st.sx[t] if own[m] == o]
            H = hosts[t, o]
            if not H: continue
            q = rnd.sample(H, min(3, len(H))); nr += 1
            gp = [share(t, m) - share(s, m) for m in q]; r1 += max(gp) > 0; r2 += rnd.choice(gp) > 0
        print(SEED, 'A %.6f' % json.load(open(fn[:-4] + '.json')).get('ratio', -1), inst, name, 'uniform %.6f' % (u / n), 'rule %.6f' % (r1 / nr), 'random host of partner %.6f' % (r2 / nr), 'no own host %.4f' % (1 - nr / N), flush=True)
