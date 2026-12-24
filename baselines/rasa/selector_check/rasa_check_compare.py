"""Step 3: compare the original (torch+dgl) and our numpy GCN scores per sub-problem.

usage: python rasa_check_compare.py score_orig.json score_ours.json [DUMP_DIR]
Prints a per-instance table (all seeds pooled, and seed 20 alone): #sub-problems scored (unique inputs
and total), max |logit diff|, max |softmax-prob diff|, #label mismatches, and the smallest |logit margin|.
"""
import sys, json, os
from collections import defaultdict
import numpy as np

A = json.load(open(sys.argv[1]))
B = json.load(open(sys.argv[2]))
ka = {(r['instance'], r['seed'], r['cut_id']): r for r in A['results']}
kb = {(r['instance'], r['seed'], r['cut_id']): r for r in B['results']}
assert ka.keys() == kb.keys()
dump_dir = sys.argv[3] if len(sys.argv) > 3 else None


def sm(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


rows = defaultdict(lambda: dict(n=0, n_ff=0, uniq=set(), dl=0.0, dp=0.0, mis=0, mis_ff=0, margin=np.inf,
                                labels=defaultdict(int)))
for k in sorted(ka):
    a, b = ka[k], kb[k]
    if a['label'] is None:
        assert b['label'] is None
        continue
    sig = None
    if dump_dir:
        D = json.load(open(os.path.join(dump_dir, 'dump_%s_s%d.json' % (k[0].replace('.json', ''), k[1]))))
        sig = json.dumps(D['cuts'][k[2]]['edges'])
    for g in (k[0], 'ALL') if k[1] != 20 else (k[0], 'ALL', k[0] + ' seed20', 'ALL seed20'):
        R = rows[g]
        R['n'] += 1
        R['n_ff'] += a['passes_ff']
        R['uniq'].add(sig if sig is not None else k)
        R['dl'] = max(R['dl'], float(np.max(np.abs(np.subtract(a['logits'], b['logits'])))))
        R['dp'] = max(R['dp'], float(np.max(np.abs(sm(a['logits']) - sm(b['logits'])))))
        R['mis'] += a['label'] != b['label']
        R['mis_ff'] += (a['label'] != b['label']) and a['passes_ff']
        R['margin'] = min(R['margin'], abs(a['logits'][1] - a['logits'][0]))
        R['labels'][a['label']] += 1
print('| group | sub-problems scored (unique inputs) | of which pass FF filter | max abs logit diff | '
      'max abs prob diff | label mismatches (FF-passing) | min orig logit margin | orig labels |')
print('|---|---|---|---|---|---|---|---|')
for g in sorted(rows, key=lambda s: (s.startswith('ALL'), 'seed20' not in s, s)):
    R = rows[g]
    print('| %s | %d (%d) | %d | %.3g | %.3g | %d (%d) | %.3g | %s |' % (
        g, R['n'], len(R['uniq']), R['n_ff'], R['dl'], R['dp'], R['mis'], R['mis_ff'], R['margin'],
        ', '.join('%s %d' % kv for kv in sorted(R['labels'].items()))))
