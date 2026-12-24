"""Checks the 60 placements of the main runs of MEXA with the feasibility checker, recomputes their scores and compares them with
placements/scores.csv and results/scores/main-runs.csv. Needs the twelve instances in $W/data/instances (data_tools/DATA.md); instances that are
not there are skipped and named. usage: python check_placements.py [INSTANCE ...]"""
import csv, hashlib, os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
sys.path.insert(0, R + '/mexa')
import core
main = {(r['instance'], r['seed']): float(r['A_final']) for r in csv.DictReader(open(R + '/results/scores/main-runs.csv', encoding='utf-8-sig', newline='')) if r['method'] == 'MEXA'}
X = list(csv.DictReader(open(R + '/placements/scores.csv', newline=''))); ok = bad = 0; skip = set(); last = None
for r in X:
    if sys.argv[1:] and r['instance'] not in sys.argv[1:]: continue
    p = W + '/data/instances/%s.json' % r['instance']
    if not os.path.exists(p): skip.add(r['instance']); continue
    if last != r['instance']: I = core.load(p); last = r['instance']
    f = R + '/placements/' + r['file']; x = np.load(f)['coo']; A = float(core.affinity(I, x)[1]); c = core.check(I, x)
    good = bool(c['feasible']) and abs(A - float(r['A'])) < 1e-12 and abs(A - main[r['paper_instance'], r['seed']]) < 1e-12 and hashlib.sha256(open(f, 'rb').read()).hexdigest() == r['sha256']
    ok += good; bad += not good; print('%-22s A %.12f  %s' % (r['file'], A, 'feasible, agrees' if good else 'DIFFERS: feasible %s, listed %s' % (c['feasible'], r['A'])))
print('%d placements agree, %d differ%s' % (ok, bad, '; instance files missing: ' + ', '.join(sorted(skip)) if skip else '')); sys.exit(bool(bad or skip))
