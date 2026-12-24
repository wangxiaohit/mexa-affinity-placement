"""Where a placement loses traffic. m_bundle.class_loss uses it after the search, outside the budget, for the statistics of a run.

usage: python where.py --inst PATH --npz PLACEMENT.npz [--npz2 OTHER.npz]
Per traffic pair e = (i, j): realised fraction a_e = sum_m min(x_im/d_i, x_jm/d_j); loss_e = w_e (1 - a_e) / total.
Pair classes (first match): big-big, big-other, hub-small, hub-other, single, other, with
  big  = must spread: d * req > the largest machine capacity in some resource,
  hub  = degree >= 50, small = d <= 3, single = an endpoint with d = 1.
Also: loss by traffic rank, spread of big services (containers per host vs. what one machine could hold),
and the "spread ceiling" max_m-feasible overlap ignored (pairwise upper bound is 1 for every pair except
must-spread pairs, where it is min(1, cap-limited share)); with --npz2, the per-class change between the two placements.
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core


def realised(I, coo):
    sx = [dict() for _ in range(I.S)]
    for s, m, c in coo:
        sx[int(s)][int(m)] = sx[int(s)].get(int(m), 0) + int(c)
    E = [(s, t, w) for s in range(I.S) for t, w in I.adj[s].items() if t > s]
    a = np.zeros(len(E))
    for e, (s, t, w) in enumerate(E):
        A, B = sx[s], sx[t]
        da, db = I.d[s], I.d[t]
        if len(A) > len(B):
            A, B, da, db = B, A, db, da
        acc = 0.0
        for m, c in A.items():
            c2 = B.get(m)
            if c2:
                acc += min(c / da, c2 / db)
        a[e] = acc
    return E, a, sx


def classes(I, E):
    maxcap = I.cap.max(axis=0)
    big = ((I.d[:, None] * I.req) > maxcap[None, :]).any(axis=1)
    deg = np.array([len(x) for x in I.adj])
    hub = deg >= 50
    small = I.d <= 3
    single = I.d == 1
    out = []
    for s, t, w in E:
        if big[s] and big[t]:
            c = 'big-big'
        elif big[s] or big[t]:
            c = 'big-other'
        elif (hub[s] and small[t]) or (hub[t] and small[s]):
            c = 'hub-small'
        elif hub[s] or hub[t]:
            c = 'hub-other'
        elif single[s] or single[t]:
            c = 'single'
        else:
            c = 'other'
        out.append(c)
    return np.array(out), big


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inst', required=True); ap.add_argument('--npz', required=True); ap.add_argument('--npz2')
    a = ap.parse_args()
    I = core.load(a.inst)
    E, r1, sx1 = realised(I, np.load(a.npz)['coo'])
    w = np.array([e[2] for e in E]) / I.total
    cl, big = classes(I, E)
    loss1 = w * (1 - r1)
    # self pairs (i, i) are always fully realised, so A = 1 - total loss
    print('A = %.4f  total loss %.4f  pairs %d  self-pair share %.4f' % (1 - loss1.sum(), loss1.sum(), len(E), 1 - w.sum()))
    if a.npz2:
        _, r2, _ = realised(I, np.load(a.npz2)['coo'])
        loss2 = w * (1 - r2)
    print('%-10s %6s %7s %7s %7s %s' % ('class', 'pairs', 'traffic', 'loss', 'share', 'realised' + ('   loss2   delta' if a.npz2 else '')))
    for c in ['big-big', 'big-other', 'hub-small', 'hub-other', 'single', 'other']:
        k = cl == c
        extra = ''
        if a.npz2:
            extra = '   %.4f  %+.4f' % (loss2[k].sum(), loss2[k].sum() - loss1[k].sum())
        print('%-10s %6d %7.4f %7.4f %6.1f%% %.3f%s' % (c, k.sum(), w[k].sum(), loss1[k].sum(), 100 * loss1[k].sum() / loss1.sum(),
                                                   (w[k] * r1[k]).sum() / max(w[k].sum(), 1e-12), extra))
    o = np.argsort(-w)
    for lo, hi in ((0, 10), (10, 100), (100, 1000), (1000, len(E))):
        k = o[lo:hi]
        extra = '  loss2 %.4f' % loss2[k].sum() if a.npz2 else ''
        print('rank %5d-%-5d traffic %.4f loss %.4f%s' % (lo, hi, w[k].sum(), loss1[k].sum(), extra))
    # spread of big services
    maxcap = I.cap.max(axis=0)
    fit1 = np.floor((maxcap[None, :] / np.maximum(I.req, 1e-12)).min(axis=1))
    bs = np.nonzero(big & (np.array([len(x) for x in I.adj]) > 0))[0]
    if len(bs):
        per = np.array([I.d[s] / max(len(sx1[s]), 1) for s in bs])
        print('big traffic services %d: median d %.0f, containers per host median %.2f, one machine could hold median %.0f'
              % (len(bs), np.median(I.d[bs]), np.median(per), np.median(fit1[bs])))
    # top-loss services
    ls = np.zeros(I.S)
    for e, (s, t, _) in enumerate(E):
        ls[s] += loss1[e] / 2; ls[t] += loss1[e] / 2
    top = np.argsort(-ls)[:8]
    print('top-loss services: ' + ', '.join('%d(d=%d,deg=%d,hosts=%d,%.4f)' % (s, I.d[s], len(I.adj[s]), len(sx1[s]), ls[s]) for s in top))


if __name__ == '__main__':
    main()
