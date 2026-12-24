"""Re-placement with both phases of MEXA, split as in the full method ("both phases" in the paper).
Registered as run.py method 'miginc2' by mig_run2.py. Every patch below is made for the call and undone afterwards.

Objective (as mig_inc / mig_lns): F(x) = sum_e w_e sum_m min(x_im/d_i, x_jm/d_j) - pen * sum_{s,m} max(0, x0_sm - x_sm),
pen = mu * cbar.

Phase 1 (fraction phi = 0.75 of T, minus time already spent): mig_inc's penalised annealing (cls_kern copy, R3S_WARM
options, chi0 = 1e-30 unless overridden), unchanged except for its length.
Phase 2 (until t_start + T): m_bundle with m_hyb's Phase-2 options (service-swap sweeps, bundle moves, P - 1 two-machine
sub-MIP workers, |B| = --k, sub-MIP limit = --sub_tl), with the same F:
  sub-MIPs     m_echo.build_and_solve -> mig_lns's patched lns.build_and_solve (exact r_sm penalty variables);
  swaps        echo_kern.half_gain + exact penalty change (screening); Echo._apply re-scores p, q with the penalty
               (acceptance: F gain > eps and exact capacity check, as before);
  bundles      bundle_kern.bundle_delta and EchoB._in_gain + exact penalty change of s, t (screening);
               EchoB._commit re-scores p, q with the penalty over every service it changes (acceptance).
  The resident matching-set estimate (unit_delta) leaves the penalty out; the commit decides exactly.
The value carried through phase 2 is F, so every accepted step raises F and the final placement is the best by F.
opts: {"x0": path (required), "mu": float (required), "phi": 0.75, ...phase-1 (R3S_WARM) overrides}
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core
import mig_common as MC
import mig_inc
import mig_lns
from mig_inc import x0_by_machine, _Best


def _patch_phase2(I, X0, pen):
    """Install the penalised phase-2 pieces. Returns an undo function."""
    import echo_kern, bundle_kern, m_echo
    from starrf_mip import loc_value
    home = {}
    for m, d in enumerate(X0):
        for s, c in d.items():
            home.setdefault(int(s), {})[m] = int(c)

    def pdv(s, M, x, dc):
        """Change of -pen * max(0, x0_sm - x_sm) on each machine of M when x_sm goes x -> x + dc."""
        h = home.get(int(s))
        if not h or len(M) == 0:
            return 0.0
        x0 = np.fromiter((h.get(int(m), 0) for m in M), dtype=np.float64, count=len(M))
        a = x0 - x
        return -pen * (np.maximum(a - dc, 0.0) - np.maximum(a, 0.0))

    def mov(st, ms, svcs):
        v = 0
        for m in ms:
            mx = st.mx[m]
            for s in svcs:
                h = home.get(int(s))
                if h:
                    r = h.get(m, 0) - mx.get(s, 0)
                    if r > 0:
                        v += r
        return v

    o_hg, o_bd = echo_kern.half_gain, bundle_kern.bundle_delta
    o_apply, o_commit, o_in = echo_kern.Echo._apply, bundle_kern.EchoB._commit, bundle_kern.EchoB._in_gain
    o_bs = m_echo.build_and_solve

    def half_gain(I_, st, MR, s_out, s_in, P):
        g = o_hg(I_, st, MR, s_out, s_in, P)
        xo = np.fromiter((st.sx[s_out].get(int(p), 0) for p in P), dtype=np.float64, count=len(P))
        xi = np.fromiter((st.sx[s_in].get(int(p), 0) for p in P), dtype=np.float64, count=len(P))
        return g + pdv(s_out, P, xo, -1) + pdv(s_in, P, xi, 1)

    def bundle_delta(I_, MR, s, t, da, db, M):
        g = o_bd(I_, MR, s, t, da, db, M)
        xs = MR.X[MR.row[s], M].astype(np.float64)
        xt = MR.X[MR.row[t], M].astype(np.float64)
        return g + pdv(s, M, xs, da) + pdv(t, M, xt, db)

    def _in_gain(self, s, t, shapes, lp):
        Q, out = o_in(self, s, t, shapes, lp)
        if len(Q) == 0:
            return Q, out
        xs = np.fromiter((self.st.sx[s].get(int(q), 0) for q in Q), dtype=np.float64, count=len(Q))
        xt = np.fromiter((self.st.sx[t].get(int(q), 0) for q in Q), dtype=np.float64, count=len(Q))
        return Q, [R + pdv(s, Q, xs, a) + pdv(t, Q, xt, b) for (a, b), R in zip(shapes, out)]

    def _apply(self, a, b, p, q):
        st = self.st
        mp, mq = st.mx[p], st.mx[q]
        if mp.get(a, 0) < 1 or mq.get(b, 0) < 1:
            return None
        v0 = loc_value(I, mp) + loc_value(I, mq) - pen * mov(st, (p, q), (a, b))
        st.add(a, p, -1); st.add(b, p, 1); st.add(b, q, -1); st.add(a, q, 1)
        v1 = loc_value(I, st.mx[p]) + loc_value(I, st.mx[q]) - pen * mov(st, (p, q), (a, b))
        if v1 - v0 > self.eps and echo_kern.exact_ok(I, st.mx[p], p) and echo_kern.exact_ok(I, st.mx[q], q):
            MR = self.MR
            MR.update(a, p, -1); MR.update(b, p, 1); MR.update(b, q, -1); MR.update(a, q, 1)
            return v1 - v0
        st.add(a, q, -1); st.add(b, q, 1); st.add(b, p, -1); st.add(a, p, 1)
        return None

    def _commit(self, s, t, a, b, p, q, res):
        st = self.st
        mp, mq = st.mx[p], st.mx[q]
        if mp.get(s, 0) < a or mp.get(t, 0) < b or any(mq.get(u, 0) < k for u, k in res):
            return None, 'stale'
        svcs = {s, t} | {u for u, _ in res}
        v0 = loc_value(I, mp) + loc_value(I, mq) - pen * mov(st, (p, q), svcs)
        ch = [(s, p, -a), (t, p, -b), (s, q, a), (t, q, b)]
        for u, k in res:
            ch.append((u, q, -k)); ch.append((u, p, k))
        for u, m, c in ch:
            st.add(u, m, c)
        v1 = loc_value(I, st.mx[p]) + loc_value(I, st.mx[q]) - pen * mov(st, (p, q), svcs)
        okc = bundle_kern.exact_ok(I, st.mx[p], p) and bundle_kern.exact_ok(I, st.mx[q], q)
        if v1 - v0 > self.eps and okc:
            for u, m, c in ch:
                self.MR.update(u, m, c)
            return v1 - v0, 'ok'
        for u, m, c in reversed(ch):
            st.add(u, m, -c)
        return None, ('cap' if not okc else 'value')

    Lk = mig_lns._patched(X0, pen)
    echo_kern.half_gain, bundle_kern.bundle_delta = half_gain, bundle_delta
    echo_kern.Echo._apply, bundle_kern.EchoB._commit, bundle_kern.EchoB._in_gain = _apply, _commit, _in_gain
    m_echo.build_and_solve = Lk.build_and_solve

    def undo():
        echo_kern.half_gain, bundle_kern.bundle_delta = o_hg, o_bd
        echo_kern.Echo._apply, bundle_kern.EchoB._commit, bundle_kern.EchoB._in_gain = o_apply, o_commit, o_in
        m_echo.build_and_solve = o_bs
    return undo


def run(I, st, val, T, P=1, seed=0, t_start=None, checkpoints=(), opts=None, k=2, sub_tl=2.0):
    o = dict(opts or {})
    x0 = np.load(o.pop('x0'))['coo']
    mu = float(o.pop('mu'))
    phi = float(o.pop('phi', 0.75))
    t0 = t_start if t_start is not None else time.time()
    X0 = x0_by_machine(I.M, x0)
    cb = MC.cbar(I)
    pen = mu * cb
    start_moved = MC.moved(st.coo(), x0)
    # ---- phase 1: mig_inc's penalised annealing for phi * T (construction time already spent counts against it)
    co = dict(mig_inc.R3S_WARM)
    co.update(o)
    T1 = phi * T - (time.time() - t0)
    K = mig_inc.load_kernel(X0, pen)
    try:
        coo1, bv1, s1 = K.run_cls(I, st, val, max(1.0, T1), P, seed, time.time(), [], co)
    finally:
        mig_inc.restore_handler(K)
    t1 = time.time() - t0
    aff1, ratio1 = core.affinity(I, coo1)
    mv1 = MC.moved(coo1, x0)
    F1 = aff1 - pen * mv1
    # ---- phase 2: m_bundle with the penalised pieces, until t0 + T
    import m_hyb, m_bundle
    st2 = core.State(I, coo1)
    cps2 = [c for c in checkpoints if c > phi * T]
    undo = _patch_phase2(I, X0, pen)
    try:
        st3, F3, s2 = m_bundle.run(I, st2, F1, T, P, seed, t0, cps2, dict(m_hyb.TAPS), k, sub_tl)
    finally:
        undo()
    coo = st3.coo()
    aff, ratio = core.affinity(I, coo)
    mv = MC.moved(coo, x0)
    F = aff - pen * mv
    s2 = dict(s2)
    s2['hyb'] = dict(phi=phi, phase1_ratio=ratio1, phase1_F=F1 / I.total, phase1_moved=mv1, phase1_end=t1,
                     phase1_iters=s1.get('iters'), phase1_track_err_rel=abs(F1 - bv1) / I.total, p1=dict(cpu_lns=s1.get('cpu_lns')))
    s2['traj'] = list(s1.get('traj') or []) + list(s2.get('traj') or [])
    s2['mig'] = dict(mu=mu, cbar=cb, pen=pen, moved=mv, moved_frac=mv / float(I.d.sum()), A=ratio,
                     F_exact=F, F_tracked=F3, track_err_rel=abs(F - F3) / I.total, start_moved=start_moved,
                     start_A=val / I.total, phase2_gain_F=(F - F1) / I.total,
                     note='phase-2 checkpoint "tracked" ratios and traj are F/total (penalised)')
    return _Best(coo), aff, s2
