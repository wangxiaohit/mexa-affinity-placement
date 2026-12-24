"""MEXA: both phases inside one budget T (run.py method "hyb").
Phase 1 (until phi * T): simulated annealing on disjoint machine sets, one worker per set (cls_kern via m_clsv, pu = 0).
Phase 2 (rest of T), from the best placement of Phase 1: service exchanges and bundle moves in the master, two-machine
sub-MIPs in the workers (m_bundle). Both phases end at the same wall-clock deadline t_start + T; the cooling schedule of
Phase 1 is tied to its own budget phi * T, so it cools fully before Phase 2 starts.
opts: {"phi": 0.5, "cls": {Phase-1 options}, "taps": {Phase-2 options}}; the dictionaries below hold the defaults.
THE PAPER USES --k 2 --sub_tl 2 --opts '{"phi": 0.75, "cls": {"traffic": true}}': phi is the Phase-1 share lambda, and
"traffic" draws edges by traffic. Without "traffic", edges are drawn by lost traffic (the lost-traffic draw of the paper).
"""
import time
import core

R3S = {"acc": "sa", "chi0": 0.6, "tf": 0.001, "pu": 0.0, "rl": 1.0, "kp": 3, "kq": 3, "ku": 3, "ncal": 3000}
TAPS = {"start": "greedy", "recipes": "traffic", "fill": 1, "hc_core": 1, "tmatch": 0}


def run(I, st, val, T, P=1, seed=0, t_start=None, checkpoints=(), opts=None, k=None, sub_tl=None):
    o = dict(opts or {})
    phi = float(o.get('phi', 0.5))
    co = dict(R3S); co.update(o.get('cls', {}))
    to = dict(TAPS); to.update(o.get('taps', {}))
    t0 = t_start if t_start is not None else time.time()
    T1 = phi * T - (time.time() - t0)          # construction time already spent counts against phase 1
    import m_clsv
    cps1 = [c for c in checkpoints if c <= phi * T]
    if I.total<=0:raise ValueError("nonpositive traffic")
    if T1>0 and val<I.total:
        best, bv, s1 = m_clsv.run(I, st, val, phi*T, P, seed, t0, [], co)
    else:
        best,bv,s1=st,val,{}
    end1=time.time()-t0
    if end1>=T or bv>=I.total:
        return best,bv,s1
    st2 = core.State(I, best.coo())
    val2, _ = core.affinity(I, best.coo())
    import m_bundle
    import bundle_kern
    cps2 = [c for c in checkpoints if c > phi * T]
    nosweep = bool(int(to.pop('nosweep', 0)))     # variant "bundles only": no service exchanges
    orig_pick = bundle_kern.EchoB.pick
    if nosweep:
        bundle_kern.EchoB.pick = lambda self, now: (None, False)
    try:
        st3, val3, s2 = m_bundle.run(I, st2, val2, T, P, seed, t0, cps2, to, k, sub_tl)
    finally:
        bundle_kern.EchoB.pick = orig_pick
    s2 = dict(s2)
    s2['hyb'] = dict(phi=phi, phase1_ratio=float(bv) / I.total, phase1_end=end1, p1={key:s1.get(key) for key in ["iters","failed_proposals","improved","accepted","diag","merge_s","sync_s","rounds","best_from_combined","t_search_end","cpu_lns","svc_reported_gain","svc_true_gain"]},
                     phase1_iters=s1.get('iters'))
    traj1 = s1.get('traj') or []
    s2['traj'] = [(round(t + (T1 and 0), 3), r) for t, r in traj1] + list(s2.get('traj') or [])
    return st3, val3, s2
