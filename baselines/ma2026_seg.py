"""Affinity-based segmentation of Ma et al. 2026 (Operational Research 26:28), section 3.1.

Reproduced from the paper's text; choices the paper leaves open are marked (b#).
"""
import time
import numpy as np


class Graph:
    """Undirected aggregated flow graph over n local nodes."""

    def __init__(self, n, ei, ej, ew, dem):
        self.n = n
        nb = [[] for _ in range(n)]
        wt = [[] for _ in range(n)]
        for a, b, w in zip(ei, ej, ew):
            nb[a].append(b); wt[a].append(w)
            nb[b].append(a); wt[b].append(w)
        self.nb, self.wt = nb, wt
        self.ei, self.ej, self.ew = np.asarray(ei), np.asarray(ej), np.asarray(ew, dtype=float)
        self.deg = np.zeros(n)
        np.add.at(self.deg, self.ei, self.ew)
        np.add.at(self.deg, self.ej, self.ew)
        self.total = float(self.ew.sum())
        self.dem = np.asarray(dem, dtype=float)  # dominant-resource demand, for ties (b4)


def assign(G, cores, order):
    """Step 2: every non-core service (in `order`) joins the subset with the largest flow increment."""
    h = len(cores)
    label = np.full(G.n, -1, dtype=np.int64)
    load = np.zeros(h)
    for c, v in enumerate(cores):
        label[v] = c
        load[c] += G.dem[v]
    nb, wt = G.nb, G.wt
    for v in order:
        if label[v] >= 0:
            continue
        inc = [0.0] * h
        any_pos = False
        for u, w in zip(nb[v], wt[v]):
            lu = label[u]
            if lu >= 0:
                inc[lu] += w
                any_pos = True
        if any_pos:
            c = max(range(h), key=inc.__getitem__)
            if inc[c] <= 0:
                c = int(np.argmin(load))
        else:
            c = int(np.argmin(load))  # (b4) zero increment everywhere -> least-loaded subset
        label[v] = c
        load[c] += G.dem[v]
    return label


def loss_of(G, label):
    return float(G.ew[label[G.ei] != label[G.ej]].sum())


def new_cores(G, label, h):
    """Step 3: per subset the member with the largest in+out flow inside the subset (b4)."""
    internal = np.zeros(G.n)
    same = label[G.ei] == label[G.ej]
    np.add.at(internal, G.ei[same], G.ew[same])
    np.add.at(internal, G.ej[same], G.ew[same])
    cores = []
    for c in range(h):
        mem = np.nonzero(label == c)[0]
        if len(mem) == 0:
            cores.append(None)
            continue
        key = internal[mem] + 1e-12 * G.deg[mem]
        cores.append(int(mem[np.argmax(key)]))
    return cores


def segment_h(G, h, rng, iters=20, patience=3, deadline=None):
    """Steps 1-3 for a fixed h. Returns (best label, best loss)."""
    order = list(np.argsort(-G.deg, kind='stable'))          # step 1: degree order
    cores = [int(v) for v in rng.choice(G.n, size=h, replace=False)]  # step 1: random cores
    best_lab, best_loss = None, np.inf
    noimp = 0
    for it in range(iters):
        lab = assign(G, cores, order)
        ls = loss_of(G, lab)
        if ls < best_loss - 1e-12:
            best_lab, best_loss, noimp = lab, ls, 0
        else:
            noimp += 1
        nc = new_cores(G, lab, h)
        cores = [c if c is not None else cores[k] for k, c in enumerate(nc)]
        if len(set(cores)) < h:  # degenerate (empty subset) -> keep distinct cores
            seen, fixed = set(), []
            for c in cores:
                while c in seen:
                    c = int(rng.integers(G.n))
                seen.add(c); fixed.append(c)
            cores = fixed
        if noimp >= patience:
            # keep cores, randomly reorder the other services
            cs = set(cores)
            rest = [v for v in range(G.n) if v not in cs]
            order = [int(v) for v in rng.permutation(rest)]
            noimp = 0
        if deadline is not None and time.time() > deadline and best_lab is not None:
            break
    return best_lab, best_loss


def elbow(hs, ys):
    """(b4) Kneedle-style elbow: largest distance between the normalised curve and its chord."""
    hs = np.asarray(hs, float); ys = np.asarray(ys, float)
    if len(hs) < 3:
        return int(hs[0])
    x = (hs - hs[0]) / (hs[-1] - hs[0])
    yr = ys.max() - ys.min()
    if yr <= 0:
        return int(hs[0])
    y = (ys - ys.min()) / yr
    # chord from first to last point
    x0, y0, x1, y1 = x[0], y[0], x[-1], y[-1]
    dist = np.abs((y1 - y0) * x - (x1 - x0) * y + x1 * y0 - y1 * x0) / np.hypot(y1 - y0, x1 - x0)
    return int(hs[int(np.argmax(dist))])


def segment(G, rng, hmin=2, hmax=10, deadline=None):
    """Try h = hmin..hmax (stops early at the deadline), choose h* by the elbow method.
    Returns (label, h*, curve) where curve = [(h, retained ratio, loss)]."""
    curve, labs = [], {}
    hmax = min(hmax, G.n)
    for h in range(hmin, hmax + 1):
        lab, ls = segment_h(G, h, rng, deadline=deadline)
        labs[h] = lab
        curve.append((h, 1.0 - ls / G.total if G.total > 0 else 1.0, ls))
        if deadline is not None and time.time() > deadline:
            break
    hs = [c[0] for c in curve]
    ys = [c[1] for c in curve]
    hstar = elbow(hs, ys) if len(hs) >= 3 else hs[0]
    return labs[hstar], hstar, curve
