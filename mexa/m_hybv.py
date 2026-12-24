"""run.py hook: MEXA with one Phase-1 component replaced (variant "no annealing" of the ablation = descent). The
replacement is installed in cls_kern in the master before the workers are forked, and removed before Phase 2.
opts = the opts of method hyb plus {"variant": "descent" | "none"}:
  descent : temperature 0 for the whole of Phase 1: only moves that do not lower the objective are accepted.
  none    : no replacement (must equal method hyb; used as a test).
"""
import cls_kern as K
import m_hyb
import m_clsv

def run(I, st, val, T, P=1, seed=0, t_start=None, checkpoints=(), opts=None, k=None, sub_tl=None):
    o = dict(opts or {})
    v = o.pop('variant', 'none')
    oc, orun = K.calibrate, m_clsv.run

    def phase1(*a, **kw):
        try:
            if v == 'descent':
                K.calibrate = lambda n, oo, s: (0.0,) + tuple(oc(n, oo, s))[1:]
            elif v != 'none':
                raise ValueError(v)
            return orun(*a, **kw)
        finally:
            K.calibrate = oc

    m_clsv.run = phase1
    try:
        s3, v3, s = m_hyb.run(I, st, val, T, P, seed, t_start, checkpoints, o, k, sub_tl)
    finally:
        m_clsv.run = orun
    s = dict(s); s['variant'] = v
    return s3, v3, s
