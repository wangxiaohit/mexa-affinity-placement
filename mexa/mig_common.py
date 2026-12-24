"""Shared helpers of the incremental re-placement experiment (mig_*; migration cost after a perturbation).

Names: a perturbed instance is <base>_<pert>_b<seed> (base in {M2, F21_1, H22_1}; pert: P1 = scale-out, P3 = drain
of the paper, P2 = drain with replacement machines, not in the paper; seed = seed of the base placement).
Files in $MIG_DATA (default $W/data/replacement):
  <name>.json          perturbed instance (RASA format; InitialDeployingContainers = the mapped current placement x0)
  <name>_x0.npz        coo of x0 on the perturbed instance (retained machines, old containers only)
  <name>_meta.json     perturbation statistics
  <name>_repair.npz/json  repair-only placement (start of the re-placement searches; meta 'runtime' = 0 so run.py does not charge it)
Migration count of a placement x against x0: moved = sum_{s,m} max(0, x0_sm - x_sm) (x0 lives on retained machines only,
so containers of drained machines and new scale-out containers never count).
"""
import os, json, time
import numpy as np

W = os.environ.get('W', '.')
DATA = os.environ.get('MIG_DATA') or os.path.join(W, 'data', 'replacement')
RES = os.environ.get('MIG_RES') or os.path.join(W, 'results', 'mig')
BASE = os.environ.get('MIG_BASE') or os.path.join(W, 'data', 'replacement_base')   # where the base placements of MEXA are read from
BASES = {
    'M2': (W + '/data/instances/M2.json', BASE + '/F1/M2_hyb_greedy_T60_P8_s%d_ours'),
    'H22_1': (W + '/data/instances/H22_1.json', BASE + '/F4/H22_1_hyb_greedy_T60_P8_s%d_ours'),
    'F21_1': (W + '/data/instances/F21_1.json', BASE + '/F3/F21_1_hyb_greedy_T60_P8_s%d_ours'),
}
PERTS = ('P1', 'P2')
SEEDS = (200, 201, 202)


def inst_name(base, pert, seed):
    return '%s_%s_b%d' % (base, pert, seed)


def parse_name(name):
    """'M2_P2_b200' -> ('M2', 'P2', 200); 'H22_1_P1_b201' -> ('H22_1', 'P1', 201)."""
    head, b = name.rsplit('_b', 1)
    base, pert = head.rsplit('_', 1)
    return base, pert, int(b)


def paths(name):
    p = os.path.join(DATA, name)
    return dict(json=p + '.json', x0=p + '_x0.npz', meta=p + '_meta.json', rep=p + '_repair.npz',
                repj=p + '_repair.json')


def load_x0(name):
    return np.load(paths(name)['x0'])['coo']


def moved(coo, x0):
    """sum_{s,m} max(0, x0_sm - x_sm)."""
    x = {}
    for s, m, c in coo:
        x[(int(s), int(m))] = x.get((int(s), int(m)), 0) + int(c)
    mv = 0
    for s, m, c in x0:
        r = int(c) - x.get((int(s), int(m)), 0)
        if r > 0:
            mv += r
    return mv


def unplaced_list(I, x0):
    """One entry per container of the instance that x0 does not place (service index, repeated)."""
    have = np.zeros(I.S, dtype=np.int64)
    for s, m, c in x0:
        have[int(s)] += int(c)
    miss = I.d - have
    assert (miss >= 0).all()
    out = []
    for s in np.nonzero(miss)[0]:
        out += [int(s)] * int(miss[s])
    return out


def do_repair(I, x0, seed):
    """Repair-only: keep x0, place every unplaced container with greedy.repair (most-free feasible machine; bounded
    ejection if nothing fits). Returns (coo, seconds, n_ejected_moves_vs_x0)."""
    import core, greedy
    t0 = time.time()
    st = core.State(I, x0)
    pend = unplaced_list(I, x0)
    if pend:
        greedy.repair(I, st, pend, seed)
    dt = time.time() - t0
    coo = st.coo()
    return coo, dt, moved(coo, x0)


def cbar(I):
    """Average traffic per container: total traffic weight / number of containers (objective-numerator units)."""
    return float(I.total) / float(I.d.sum())
