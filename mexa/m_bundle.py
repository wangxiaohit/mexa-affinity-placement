"""Phase 2 of MEXA: service exchanges and bundle moves in the master, two-machine sub-MIPs in P - 1 workers.

The exchange search is m_ref with tmatch 0 -> m_echx -> m_echo. During the call, the master's kernel m_echx.EchoX is
replaced by bundle_kern.EchoB (a subclass); m_echx._search / m_echo.run are used as they are (same start, P - 1 sub-MIP
workers + master, Recorder checkpoints, cpu_lns with child CPU, sub-MIP exact_ok guard, final core.check with
fallback). EchoB.slice interleaves bundle moves of pairs of large services with the exchange sweeps;
EchoB.traffic_recipes is m_ref's tmatch variant.

Defaults of the exchange search here: start greedy, recipes traffic, fill 1, hc_core 1, tmatch 0; opts given on the command
line override them. Bundle options (defaults: bundle_kern.BDDEF): bd_share (initial time share; 0 = no bundles), bd_adaptive,
bd_kappa, bd_min, bd_max, bd_tau, bd_warm, bd_amin, bd_rtot, bd_tol, bd_shapes, bd_pairs, bd_apply, bd_rset, bd_ritems,
bd_cool, bd_decay, bd_probe (1: loss by pair class of the final placement, computed after the search, outside the
budget). Diagnostics: stats['bundle'] (-> run json extra.bundle).
"""
import time
import numpy as np

import m_echx
from bundle_kern import EchoB, BDDEF

RSTAR = dict(start='greedy', recipes='traffic', fill=1, hc_core=1, tmatch=0)


def class_loss(I, coo):
    """Loss of a placement by pair class (big-big, big-other, rest); for the statistics of a run (bd_probe 1, the default); uses where.py."""
    from where import realised, classes
    E, r, sx = realised(I, coo)
    w = np.array([e[2] for e in E]) / I.total
    cl, big = classes(I, E)
    loss = w * (1 - r)
    bb = cl == 'big-big'; bo = cl == 'big-other'
    return dict(bb=float(loss[bb].sum()), bo=float(loss[bo].sum()), rest=float(loss[~(bb | bo)].sum()))


def run(I, st, val, T, P, seed, t_start, checkpoints, opts, k, sub_tl):
    o = dict(RSTAR)
    o.update(BDDEF)
    o.update(opts or {})
    orig = m_echx.EchoX
    m_echx.EchoX = EchoB
    EchoB.LAST = None
    try:
        st, val, stats = m_echx.run(I, st, val, T, P, seed, t_start, checkpoints, o, k, sub_tl)
    finally:
        m_echx.EchoX = orig
    if EchoB.LAST is not None:
        stats['bundle'] = EchoB.LAST.summary()
    if int(o.get('bd_probe', 0)):
        tp = time.time()
        cl = class_loss(I, st.coo())
        cl['time'] = round(time.time() - tp, 3)
        stats.setdefault('bundle', {})['loss_end'] = cl
    return st, val, stats
