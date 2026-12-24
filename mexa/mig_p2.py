"""Incremental re-placement with Phase 2 of MEXA only: mig_inc2.run without its Phase 1; same start, penalty, budget and Phase-2 options.
Used through this file as a run.py wrapper (method migp2), like mig_run2.py."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, mig_common as MC, mig_inc2
from mig_inc import x0_by_machine, _Best

def run(I, st, val, T, P=1, seed=0, t_start=None, checkpoints=(), opts=None, k=2, sub_tl=2.0):
    import m_hyb, m_bundle
    o = dict(opts); x0 = np.load(o.pop("x0"))["coo"]; mu = float(o.pop("mu")); assert not o, o
    t0 = t_start if t_start is not None else time.time()
    X0 = x0_by_machine(I.M, x0); pen = mu * MC.cbar(I); start_moved = MC.moved(st.coo(), x0)
    F1 = val - pen * start_moved
    undo = mig_inc2._patch_phase2(I, X0, pen)
    try: st3, F3, s2 = m_bundle.run(I, st, F1, T, P, seed, t0, list(checkpoints), dict(m_hyb.TAPS), k, sub_tl)
    finally: undo()
    coo = st3.coo(); aff, ratio = core.affinity(I, coo); mv = MC.moved(coo, x0); F = aff - pen * mv
    s2 = dict(s2); s2["mig"] = dict(mu=mu, pen=pen, moved=mv, moved_frac=mv / float(I.d.sum()), A=ratio, F_exact=F, F_tracked=F3,
                                    track_err_rel=abs(F - F3) / I.total, start_moved=start_moved, start_A=val / I.total)
    return _Best(coo), aff, s2

if __name__ == "__main__":
    sys.modules["m_migp2"] = sys.modules["__main__"]
    import run as R, mig_score
    from mig_run import result_path
    R.main(sys.argv[1:]); mig_score.score(result_path(sys.argv[1:]))
