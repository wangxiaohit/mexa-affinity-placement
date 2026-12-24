"""Repair-only run (minimal-migration reference): keep x0, place the unplaced containers with greedy.repair. Timed
from after instance loading to the complete placement (serial; no time limit). Writes <name>_repair_s<seed>.json
(run.py-style fields) + .npz, then <...>_mig.json via mig_score.
usage: python mig_repair.py --inst $W/data/replacement/<name>.json --seed S --out DIR
"""
import os, sys, json, time, argparse, resource
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
import mig_common as MC
import mig_score
from run import cg_stat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inst', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    I = core.load(a.inst)
    final = os.path.join(a.out, '%s_repair_s%d.json' % (I.name, a.seed))
    if os.path.exists(final):
        print('already done, nothing was run: %s exists. To run again, delete it or choose another --out.' % final)
        mig_score.score(final)
        return
    x0 = MC.load_x0(I.name)
    cg0 = cg_stat()
    c0 = time.process_time()
    coo, dt, ej = MC.do_repair(I, x0, a.seed)
    cpu = time.process_time() - c0
    cg1 = cg_stat()
    aff, ratio = core.affinity(I, coo)
    chk = core.check(I, coo)
    meta = dict(inst=I.name, method='repair', start='x0', T=None, P=1, seed=a.seed, opts={}, ratio=ratio,
                feasible=chk, wall=dt, core_seconds=cpu, moved_by_ejection=ej,
                cg_throttled_usec=(cg1.get('throttled_usec', 0) - cg0.get('throttled_usec', 0)) if cg0 else None,
                maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                host_time=time.strftime('%Y-%m-%d %H:%M:%S'))
    np.savez_compressed(final[:-5] + '.npz', coo=coo)
    with open(final + '.tmp', 'w') as f:
        json.dump(meta, f, indent=1, default=float)
    os.replace(final + '.tmp', final)
    mig_score.score(final)


if __name__ == '__main__':
    main()
