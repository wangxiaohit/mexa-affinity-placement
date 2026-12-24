"""run.py hook: MEXA with the target drawn from all own machines in Phase 1 (variant "any target" of the ablation).
MEXA samples up to 3 own hosts of the partner t and moves toward the allowed one with the largest share gap
x_tm/d_t - x_sm/d_s. Here up to 3 machines are sampled uniformly from all own machines instead; everything else (edge
draw, number of samples, choice by the gap, source host, shift or swap, acceptance, calibration) is the kernel's own source.
"""
import inspect
import cls_kern as K
import m_hyb
import m_clsv

_POOL = "        qs = _pick_own(SX[t], kq, rnd, -1)\n"
_LINE = "            df = Xt[m] / dt - Xs.get(m, 0) / ds\n"


def _make():
    src = inspect.getsource(K.propose_guided)
    assert src.count(_POOL) == 1 and src.count(_LINE) == 1
    src = src.replace(_POOL, "        qs = rnd.sample(g.own, min(kq, len(g.own)))\n")
    src = src.replace(_LINE, "            df = Xt.get(m, 0) / dt - Xs.get(m, 0) / ds\n").replace("def propose_guided(", "def _propose_anytarget(")
    ns = K.__dict__
    exec(compile(src, "propose_anytarget", "exec"), ns)
    return ns.pop("_propose_anytarget")


def run(I, st, val, T, P=1, seed=0, t_start=None, checkpoints=(), opts=None, k=None, sub_tl=None):
    o = dict(opts or {})
    op, orun = K.propose_guided, m_clsv.run

    def phase1(*a, **kw):
        try:
            K.propose_guided = _make()
            return orun(*a, **kw)
        finally:
            K.propose_guided = op

    m_clsv.run = phase1
    try:
        s3, v3, s = m_hyb.run(I, st, val, T, P, seed, t_start, checkpoints, o, k, sub_tl)
    finally:
        m_clsv.run = orun
    s = dict(s); s['variant'] = 'anytarget'
    return s3, v3, s
