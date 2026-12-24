"""Phase 1 of MEXA for re-placement: cls_kern's annealing on machine sets (exact two-machine shift/swap gains) with a
per-container migration penalty, for incremental re-placement. Registered as run.py method 'miginc' by mig_run.py;
the re-placement of the paper uses it through mig_inc2.py ("both phases").

Objective maximised:  F(x) = sum_e w_e sum_m min(x_im/d_i, x_jm/d_j)  -  pen * sum_m sum_s max(0, x0_sm - x_sm),
pen = mu * cbar, cbar = total traffic weight / number of containers (mig_common.cbar). The penalty is machine-separable
(x0 = 0 on machines new to the instance), so the kernel's two-machine gains stay exact and the P workers' disjoint
machine partitions still add exactly.

Implementation: a private copy of cls_kern is loaded from the same file as a separate module object ('mig_cls_kern',
own globals G), and four of its functions are wrapped:
  dv(mxm, s, c)        affinity change (original) + penalty change of x_sm -> x_sm + c on that machine;
  dv_swap(mxm, o, i)   original dv_swap (which calls the module-level, i.e. penalised, dv for the leaving container o)
                       + penalty change of the arriving container i (i != o, so x_i is unaffected by o leaving);
  apply(s, m, c)       original exact update + penalty change (the returned gain drives Dr / best tracking);
  setup(I, st)         original setup, then machine-dict id -> index map; returns v0 - pen * moved(start).
The machine of a dict is found by id(G.MX[m]); the dicts are created once in setup and only mutated in place
afterwards (also in the forked workers), so the map stays valid. The copy's cls_round is the gb_common 'cls_round'
handler while the run is active (forked workers inherit it); the previous handler is restored afterwards.
Every candidate's delta (and the SA temperature calibration on sampled deltas) is therefore the exact change of F.

Schedule (warm start): the Phase-1 options of MEXA; T0 is calibrated as before on sampled candidates' mean worsening (now penalised
deltas), T0 = mean_worsening / ln(1/chi0), tf = 1e-3, geometric cooling over the whole T. Default chi0 = 1e-30
(T0 = mean worsening / 69) instead of 0.6. In trial runs (T = 10, P = 2, four instances), chi0 = 0.1 destroyed the
start: the mean worsening is heavy-tailed (T0 = 1.2..750 x pen), the walk drifted
2-6 points of A below the start and the best stayed at the start (A unchanged, 0-3 moves). chi0 = 1e-30 improved
on all 4. Override with opts {"chi0": ...}.
Output: the best placement by F (exact tracking); the stats carry its exact A, moved, F and the tracking error.
opts: {"x0": path to <name>_x0.npz (required), "mu": float (required), ...any Phase-1 option override}
"""
import os, sys, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core
import mig_common as MC

R3S_WARM = {"acc": "sa", "chi0": 1e-30, "tf": 0.001, "pu": 0.0, "rl": 1.0, "kp": 3, "kq": 3, "ku": 3, "ncal": 3000}


class _Best:
    def __init__(self, coo):
        self._coo = coo

    def coo(self):
        return self._coo


def x0_by_machine(M, x0):
    X0 = [dict() for _ in range(M)]
    for s, m, c in x0:
        X0[int(m)][int(s)] = int(c)
    return X0


def load_kernel(X0, pen):
    """Private penalised copy of cls_kern. Returns the module; call restore_handler(K) when done."""
    import gb_common as C
    prev = C._HANDLERS.get('cls_round')
    spec = importlib.util.spec_from_file_location('mig_cls_kern', os.path.join(HERE, 'cls_kern.py'))
    K = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(K)          # its import-time line registers K.cls_round as gb_common 'cls_round'
    C._HANDLERS['cls_round'] = K.cls_round
    K._prev_handler = prev
    od, ods, oa, osu = K.dv, K.dv_swap, K.apply, K.setup
    MID = {}

    def pd(m, s, x, c):
        """Change of -pen * max(0, x0_sm - x_sm) when x_sm goes x -> x + c."""
        x0 = X0[m].get(s)
        if not x0:
            return 0.0
        a = x0 - x
        b = a - c
        return -pen * ((b if b > 0 else 0) - (a if a > 0 else 0))

    def dv(mxm, s, c):
        return od(mxm, s, c) + pd(MID[id(mxm)], s, mxm.get(s, 0), c)

    def dv_swap(mxm, out, inn):
        return ods(mxm, out, inn) + pd(MID[id(mxm)], inn, mxm.get(inn, 0), 1)

    def apply(s, m, c, log=True):
        p = pd(m, s, K.G.MX[m].get(s, 0), c)
        return oa(s, m, c, log) + p

    def setup(I, st):
        v = osu(I, st)
        MID.clear()
        MID.update({id(d): m for m, d in enumerate(K.G.MX)})
        mv = 0
        for m in range(I.M):
            mxm = K.G.MX[m]
            for s, c0 in X0[m].items():
                r = c0 - mxm.get(s, 0)
                if r > 0:
                    mv += r
        K.G.pen = pen
        K.G.moved0 = mv
        return v - pen * mv

    K.dv, K.dv_swap, K.apply, K.setup = dv, dv_swap, apply, setup
    K._pd = pd
    return K


def restore_handler(K):
    import gb_common as C
    if K._prev_handler is not None:
        C._HANDLERS['cls_round'] = K._prev_handler
    else:
        C._HANDLERS.pop('cls_round', None)


def run(I, st, val, T, P=1, seed=0, t_start=None, checkpoints=(), opts=None, k=None, sub_tl=None):
    o = dict(opts or {})
    x0 = np.load(o.pop('x0'))['coo']
    mu = float(o.pop('mu'))
    co = dict(R3S_WARM)
    co.update(o)
    cb = MC.cbar(I)
    pen = mu * cb
    K = load_kernel(x0_by_machine(I.M, x0), pen)
    try:
        coo, bv, stats = K.run_cls(I, st, val, T, P, seed, t_start, checkpoints, co)
    finally:
        restore_handler(K)
    aff, ratio = core.affinity(I, coo)
    mv = MC.moved(coo, x0)
    F = aff - pen * mv
    stats['mig'] = dict(mu=mu, cbar=cb, pen=pen, moved=mv, moved_frac=mv / float(I.d.sum()), A=ratio,
                        F_exact=F, F_tracked=bv, track_err_rel=abs(F - bv) / I.total,
                        start_moved=MC.moved(st.coo(), x0), start_A=val / I.total,
                        note='checkpoint "tracked" ratios and traj are F/total (penalised)')
    return _Best(coo), aff, stats
