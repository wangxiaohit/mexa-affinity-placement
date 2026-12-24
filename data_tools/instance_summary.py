"""Table 1 of the paper from the instance files. usage: python instance_summary.py [NAME ...]   (default: the twelve instances)
With calls: containers of services with at least one traffic edge. Types: distinct machine capacities, on M1 together with the compatibility
sets a machine belongs to. Pairs: unordered pairs of different services with traffic. Occupancy: total request / total capacity."""
import os, sys
import numpy as np
W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core
NAME = {'F21_full': 'A21-full', 'F21_1': 'A21-1', 'F21_2': 'A21-2', 'F21_3': 'A21-3', 'H22_1': 'A22-1', 'H22_2': 'A22-2', 'H22_3': 'A22-3', 'F22_L': 'A22-L'}
print('%-10s %9s %11s %11s %9s %6s %7s  %s' % ('instance', 'services', 'containers', 'with calls', 'machines', 'types', 'pairs', 'occupancy (CPU/memory)'))
for i in sys.argv[1:] or ['M1', 'M2', 'M3', 'M4'] + list(NAME):
    I = core.load(W + '/data/instances/%s.json' % i); e = [(min(a, b), max(a, b)) for a, b in zip(I.pi.tolist(), I.pj.tolist()) if a != b]; q = np.unique(np.array(e))
    masks = [np.asarray(a, bool) for a in I.callowed if a is not None]; t = np.column_stack([I.cap] + masks) if masks else I.cap
    o = (I.d[:, None] * I.req).sum(0) / I.cap.sum(0)
    print('%-10s %9d %11d %11d %9d %6d %7d  %.3f/%.3f' % (NAME.get(i, i), I.S, I.d.sum(), I.d[q].sum(), I.M, len(np.unique(t, axis=0)), len(set(e)), *o))
