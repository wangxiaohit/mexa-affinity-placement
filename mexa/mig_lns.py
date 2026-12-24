"""LNS from the placement in force with the migration penalty of mig_inc ("LNS" of the re-placement tables); run.py method 'miglns'.

Same search as lns.py (its source is loaded and patched here, lns.py itself is unchanged). Objective, as in mig_inc:
  F(x) = sum_e w_e sum_m min(x_im/d_i, x_jm/d_j) - pen * sum_{s,m} max(0, x0_sm - x_sm),  pen = mu * cbar.
Each sub-MIP gets one continuous r_sm >= x0_sm - x_sm, r_sm >= 0, with objective -pen * r_sm, for every service s of the
subset and machine m in it with x0_sm > 0 (services absent from the subset cannot move there, so they add a constant).
A result is applied when it raises F; the returned placement is the final one, whose F is the best seen.
opts: {"x0": path, "mu": float}; |B| = --k, sub-MIP limit = --sub_tl.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core
import mig_common as MC
from mig_inc import x0_by_machine, _Best


def _patched(X0, pen):
    src = open(os.path.join(HERE, 'lns.py')).read()

    def sub(a, b, n=1):
        nonlocal src
        assert src.count(a) == n, (src.count(a), a)
        src = src.replace(a, b)
    sub("    if not E:\n        return loc, old_val, old_val, 'nopairs'\n",
        "    if not E:\n        return loc, old_val, old_val, 'nopairs'\n"
        "    R = [(a, k, _X0[m][s]) for a, s in enumerate(svcs) for k, m in enumerate(K) if s in _X0[m]]\n"
        "    nr = len(R)\n"
        "    old_val -= _PEN * sum(max(0, c0 - loc[K[k]].get(svcs[a], 0)) for a, k, c0 in R)\n")
    sub("    nv = nx + nz\n", "    nv = nx + nz + nr\n")
    sub("    lp.col_cost_ = cost\n",
        "    for i, (a, k, c0) in enumerate(R):\n        cost[nx + nz + i] = -_PEN\n        ub[nx + nz + i] = c0\n"
        "    lp.col_cost_ = cost\n")
    sub("    lp.num_row_ = r\n",
        "    for i, (a, k, c0) in enumerate(R):\n"
        "        ri += [r, r]; ci += [nx + nz + i, a * nK + k]; vv += [1.0, 1.0]\n"
        "        rows_lo.append(float(c0)); rows_hi.append(inf); r += 1\n"
        "    lp.num_row_ = r\n")
    sub("[highspy.HighsVarType.kContinuous] * nz", "[highspy.HighsVarType.kContinuous] * (nz + nr)")
    sub("    sol = highspy.HighsSolution()\n",
        "    for i, (a, k, c0) in enumerate(R):\n        x0[nx + nz + i] = max(0.0, c0 - x0[a * nK + k])\n"
        "    sol = highspy.HighsSolution()\n")
    sub("    for a, s in enumerate(svcs):\n        if sum(new_loc[m].get(s, 0) for m in K) != n[a]:\n",
        "    new_val -= _PEN * sum(max(0, c0 - new_loc[K[k]].get(svcs[a], 0)) for a, k, c0 in R)\n"
        "    for a, s in enumerate(svcs):\n        if sum(new_loc[m].get(s, 0) for m in K) != n[a]:\n")
    import types
    mod = types.ModuleType('mig_lns_kern')
    mod.__file__ = os.path.join(HERE, 'lns.py')
    mod._X0, mod._PEN = X0, pen
    sys.modules['mig_lns_kern'] = mod
    exec(compile(src, 'mig_lns_kern(lns.py patched)', 'exec'), mod.__dict__)
    return mod


def run(I, st, val, T, P=1, seed=0, t_start=None, checkpoints=(), opts=None, k=2, sub_tl=2.0):
    x0 = np.load(opts['x0'])['coo']
    mu = float(opts['mu'])
    pen = mu * MC.cbar(I)
    L = _patched(x0_by_machine(I.M, x0), pen)
    F0 = val - pen * MC.moved(st.coo(), x0)
    start_moved = MC.moved(st.coo(), x0)
    st, F, stats = L.run_lns(I, st, F0, T, P=P, seed=seed, k=k, sub_tl=sub_tl, t_start=t_start, checkpoints=checkpoints)
    coo = st.coo()
    aff, ratio = core.affinity(I, coo)
    mv = MC.moved(coo, x0)
    Fx = aff - pen * mv
    stats['mig'] = dict(mu=mu, cbar=MC.cbar(I), pen=pen, moved=mv, moved_frac=mv / float(I.d.sum()), A=ratio,
                        F_exact=Fx, F_tracked=F, track_err_rel=abs(Fx - F) / I.total, start_moved=start_moved,
                        note='checkpoint "tracked" ratios and traj are F/total (penalised)')
    return _Best(coo), aff, stats
