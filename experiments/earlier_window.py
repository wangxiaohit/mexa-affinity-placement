"""Scores the 60-s placements of the Alibaba 2021 instances (calls of the trace window 5:00-5:05) on the calls of the window five hours earlier
(0:00-0:05), without a new search (Table S13). The traffic of the earlier window is built as build_ali2.py builds TrafficList: call counts between
the instance's services, normalised by their sum. Services, containers and machines stay the same, so the placements stay feasible.
Needs agg.pkl of both windows, which build_ali2.py leaves next to the trace files, and the placements in $W/runs (study equal).
Writes $W/results/earlier-window.csv. usage: python earlier_window.py"""
import csv, glob, json, os, statistics as st, sys
import numpy as np, pandas as pd
W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core
OUT = W + '/results'; os.makedirs(OUT, exist_ok=True); NAME = {'F21_full': 'A21-full', 'F21_1': 'A21-1', 'F21_2': 'A21-2', 'F21_3': 'A21-3'}
c0, c60 = (pd.read_pickle(W + '/data/trace/%s/agg.pkl' % d)['calls'] for d in ('ali2021_w0', 'ali2021_w60'))
RUNS = {'MEXA': 'V_{i}_traffic_{s}', 'METIS+LNS': 'V_{i}_ml_{s}', 'LNS': 'V_{i}_lns_{s}', 'Ma et al.': 'eq_{i}_ma_{s}', 'METIS': 'eq_{i}_metis_{s}', 'classic LS': 'eq_{i}_ls_{s}', 'Lv et al.': 'eq_{i}_lv_{s}', 'GA': 'eq_{i}_ga_{s}', 'PSO': 'eq_{i}_pso_{s}'}; rows = []
for i in NAME:
    p = W + '/data/instances/%s.json' % i; js = json.load(open(p)); names = set(s['Service'] for s in js['ServiceList'])
    c = c0[c0.a.isin(names) & c0.b.isin(names)]; tot = float(c.n.sum()); k = c60[c60.a.isin(names) & c60.b.isin(names)]; s0, s60 = set(zip(c.a, c.b)), set(zip(k.a, k.b))
    p0 = OUT + '/%s_earlier_window.json' % i
    json.dump(dict(js, TrafficList=[dict(Service1=str(r.a), Service2=str(r.b), Traffic=float(r.n) / tot) for r in c.itertuples()]), open(p0, 'w')); I, I0 = core.load(p), core.load(p0)
    print('%s: pairs %d/%d/%d; pairs of the solved window carry %.1f%% of the earlier traffic' % (NAME[i], len(s60), len(s0), len(s60 & s0), 100 * float(c[[q in s60 for q in zip(c.a, c.b)]].n.sum()) / tot)); A = {}; miss = []
    for m, pat in RUNS.items():
        for s in range(300, 305):
            g = [f for f in glob.glob('%s/runs/%s/solve/*.npz' % (W, pat.format(i=i, s=s))) if '_cp' not in os.path.basename(f)]
            if len(g) != 1: miss.append('%s %d' % (m, s)); continue
            x = np.load(g[0])['coo']; assert core.check(I, x)['feasible']; a = [float(core.affinity(q, x)[1]) for q in (I, I0)]; rows.append([NAME[i], m, s, *map(repr, a)]); A.setdefault(m, []).append(a)
    if miss: print('  no placement in $W/runs: ' + ', '.join(miss))
    for m, v in A.items(): print('  %-10s solved window %.4f, earlier window %.4f' % (m, *(st.mean(q) for q in zip(*v))))
with open(OUT + '/earlier-window.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['instance', 'method', 'seed', 'A_solved_window', 'A_earlier_window']); w.writerows(rows)
