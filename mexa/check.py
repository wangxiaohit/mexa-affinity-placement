"""Check one placement file with the feasibility checker of core.py and recompute its affinity ratio.
usage: python check.py --inst INSTANCE.json --placement RUN.npz"""
import argparse, json, os, sys
import numpy as np
import core

ap = argparse.ArgumentParser()
ap.add_argument('--inst', required=True); ap.add_argument('--placement', required=True)
a = ap.parse_args()
for f in (a.inst, a.placement):
    if not os.path.exists(f): sys.exit('no such file: ' + f)
I = core.load(a.inst)
coo = np.load(a.placement)['coo']
if len(coo) and (coo.min() < 0 or coo[:, 0].max() >= I.S or coo[:, 1].max() >= I.M):
    sys.exit('This placement does not belong to this instance: it uses service index %d and machine index %d, but %s has %d services and %d machines '
             '(indices start at 0).' % (coo[:, 0].max(), coo[:, 1].max(), I.name, I.S, I.M))
chk = core.check(I, coo)
print(json.dumps({'check': {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in chk.items()},
                  'affinity_ratio': float(core.affinity(I, coo)[1])}, indent=1))
if not chk['demand']:
    n = np.bincount(coo[:, 0].astype(int), weights=coo[:, 2], minlength=I.S) if len(coo) else np.zeros(I.S)
    print('%d of %d services have another number of containers than in the instance: the placement is incomplete or belongs to another instance.'
          % ((n != I.d).sum(), I.S), file=sys.stderr)
