"""Column generation + diving (CGDH) of Ma et al. 2026, sections 3.2-3.3, for one subset of services.

Model (S): max sum psi(a_l) z_l  s.t. sum_l a_il z_l = d_i (i), sum_{l of type k} z_l <= Q_k (k), z integer.
RMP = LP relaxation over generated columns (+ artificial slacks with a big-M penalty on the demand rows,
choice b7). Pricing per machine type with Gurobi: exact (eq. 15, MILP) or bilinear approximation
(eq. 22, non-convex MIQP). Diving: largest z first, round up, decrement until feasible, update demand
(eq. 25), re-activate CG. Deviations for the wall-clock budget are marked (c#).
"""
import math, time
import numpy as np
import gurobipy as gp
from gurobipy import GRB

EPS_CAP = 1e-7      # safety margin on capacities (solver tolerances / float sums)
EPS_RC = 1e-7       # reduced cost threshold (normalised units)


def abf_seed(d, req, adj, types, pool, allowed, rng, deadline=None):
    """Adjustable best fit of the paper (sec. 3.4.1; the paper uses it as the start of its baselines),
    used here only to seed the RMP with columns of a feasible packing (deviation c8).
    d: (n,) demand; req: (n,2); adj: list of [(j, w)]; types: {k: U}; pool: {k: n_machines}.
    Machines are filled one at a time: first pod = highest-degree service with pods left that fits, then
    repeatedly the pod with the best incremental flow that fits (ties / no positive gain: highest degree
    that fits); a full machine is closed and a new one opened (first: largest CPU, then random).
    Returns (columns [(k, idx, cnt)], residual demand)."""
    n = len(d)
    deg = np.array([sum(w for _, w in a) for a in adj]) if n else np.zeros(0)
    order = np.argsort(-deg, kind='stable')
    rank = np.empty(n, dtype=np.int64); rank[order] = np.arange(n)
    left = np.asarray(d, dtype=np.int64).copy()
    machines = [k for k, c in pool.items() for _ in range(c)]
    if not machines:
        return [], left
    big = max(range(len(machines)), key=lambda q: types[machines[q]][0])
    rest = [q for q in range(len(machines)) if q != big]
    rng.shuffle(rest)
    seq = [big] + rest
    cols = []
    for q in seq:
        if left.sum() == 0 or (deadline is not None and time.time() > deadline):
            break
        k = machines[q]
        free = np.array(types[k], dtype=float) - EPS_CAP
        cnt = {}
        gain = {}
        while True:
            # best positive-gain candidate that fits
            pick = None
            for j, g in sorted(gain.items(), key=lambda kv: (-kv[1], rank[kv[0]])):
                if g <= 0:
                    break
                if left[j] > 0 and allowed[k][j] and (req[j] <= free).all():
                    pick = j
                    break
            if pick is None:
                fit = (left > 0) & allowed[k] & (req <= free).all(axis=1)
                if not fit.any():
                    break
                cand = np.nonzero(fit)[0]
                pick = int(cand[np.argmin(rank[cand])])
            cnt[pick] = cnt.get(pick, 0) + 1
            left[pick] -= 1
            free = free - req[pick]
            # update gains of pick and its neighbours
            for t in [pick] + [j for j, _ in adj[pick]]:
                ct = cnt.get(t, 0)
                if ct >= d[t] or left[t] <= 0:
                    gain.pop(t, None)
                    continue
                a0, a1 = ct / d[t], (ct + 1) / d[t]
                g = 0.0
                for u, w in adj[t]:
                    cu = cnt.get(u, 0)
                    if cu:
                        fu = cu / d[u]
                        if fu > a0:
                            g += w * (min(a1, fu) - a0)
                if g > 0:
                    gain[t] = g
                else:
                    gain.pop(t, None)
        if cnt:
            idx = np.array(sorted(cnt), dtype=np.int64)
            cols.append((k, idx, np.array([cnt[i] for i in idx], dtype=np.int64)))
    return cols, left


class SubsetCG:
    def __init__(self, env, svc, d, dres, req, pairs, types, Q, quad, seed, P, pool, stats):
        """svc: global ids (local index = position); d: original demand (local); dres: residual demand;
        req: (n,2) per-pod resources; pairs: list of (li, lj, w) with li < lj (scaled flow);
        types: list of dicts {k, U(2,), allowed(n,) bool}; Q: dict k -> machines available."""
        self.env, self.svc = env, np.asarray(svc)
        self.n = len(svc)
        self.d = np.asarray(d, dtype=float)
        self.dres = np.asarray(dres, dtype=np.int64).copy()
        self.req = np.asarray(req, dtype=float)
        self.types = [t for t in types if Q.get(t['k'], 0) > 0]
        self.Q = {t['k']: int(Q[t['k']]) for t in self.types}
        self.quad = quad
        self.seed, self.P, self.pool = seed, P, pool
        self.stats = stats
        self.adj = [[] for _ in range(self.n)]
        for a, b, w in pairs:
            self.adj[a].append((b, w)); self.adj[b].append((a, w))
        self.pairs = pairs
        # big-M (b7): 10 x the largest flow a single pod can carry, + 1
        perpod = np.zeros(self.n)
        for a, b, w in pairs:
            perpod[a] += w / self.d[a]; perpod[b] += w / self.d[b]
        self.M = 10.0 * (perpod.max() if self.n else 0.0) + 1.0
        # max pods of i on type k
        self.cap = {}
        for t in self.types:
            with np.errstate(divide='ignore', invalid='ignore'):
                r = np.where(self.req > 0, (t['U'][None, :] - EPS_CAP) / np.maximum(self.req, 1e-300), np.inf)
            c = np.floor(r.min(axis=1))
            c = np.where(np.isfinite(c), c, 1e9)
            c[~t['allowed']] = 0
            self.cap[t['k']] = np.maximum(c, 0).astype(np.int64)
        self.col_k, self.col_idx, self.col_cnt, self.col_psi, self.col_var = [], [], [], [], []
        self.seen = set()
        self.fixed = []
        self.last_col = {}
        self.pricing = {}
        self._build_rmp()

    # ------------------------------------------------------------------ RMP
    def _build_rmp(self):
        m = gp.Model(env=self.env)
        m.Params.OutputFlag = 0
        m.Params.Threads = self.P
        m.Params.Seed = self.seed
        m.ModelSense = GRB.MAXIMIZE
        self.art = [m.addVar(lb=0.0, obj=-self.M) for _ in range(self.n)]
        m.update()
        self.dem = [m.addLConstr(gp.LinExpr(1.0, self.art[i]), GRB.EQUAL, float(self.dres[i])) for i in range(self.n)]
        self.av = {t['k']: m.addLConstr(gp.LinExpr(), GRB.LESS_EQUAL, float(self.Q[t['k']])) for t in self.types}
        self.rmp = m
        # elementary columns: one service per machine type, a_i = min(floor(U/b), d_i)
        for t in self.types:
            k = t['k']
            for i in range(self.n):
                a = int(min(self.cap[k][i], self.dres[i]))
                if a >= 1:
                    self.add_col(k, np.array([i]), np.array([a]))
        m.update()

    def add_seed(self, cols):
        n0 = len(self.col_var)
        for k, idx, cnt in cols:
            if k in self.av:
                self.add_col(k, idx, cnt)
        self.rmp.update()
        return len(self.col_var) - n0

    def psi(self, idx, cnt):
        amap = dict(zip(idx.tolist(), cnt.tolist()))
        v = 0.0
        d = self.d
        for i, ai in amap.items():
            fi = ai / d[i]
            for j, w in self.adj[i]:
                if j > i:
                    aj = amap.get(j)
                    if aj:
                        v += w * min(fi, aj / d[j])
        return v

    def add_col(self, k, idx, cnt, psi=None):
        key = (k, idx.tobytes(), cnt.tobytes())
        if key in self.seen:
            return False
        self.seen.add(key)
        if psi is None:
            psi = self.psi(idx, cnt)
        col = gp.Column([float(c) for c in cnt] + [1.0], [self.dem[i] for i in idx] + [self.av[k]])
        v = self.rmp.addVar(lb=0.0, obj=psi, column=col)
        self.col_k.append(k); self.col_idx.append(idx); self.col_cnt.append(cnt)
        self.col_psi.append(psi); self.col_var.append(v)
        return True

    def solve_lp(self):
        self.rmp.optimize()
        self.stats['lp_solves'] += 1
        return self.rmp.Status == GRB.OPTIMAL

    def flow_value(self):
        """LP flow part (scaled units) and artificial total."""
        z = self.rmp.getAttr('X', self.col_var)
        s = self.rmp.getAttr('X', self.art)
        return float(np.dot(z, self.col_psi)), float(np.sum(s))

    # ------------------------------------------------------------------ pricing
    def _pricing_model(self, t):
        k = t['k']
        if k in self.pricing:
            return self.pricing[k]
        m = gp.Model(env=self.env)
        m.Params.OutputFlag = 0
        m.Params.Threads = self.P
        m.Params.Seed = self.seed
        m.ModelSense = GRB.MAXIMIZE
        ok = np.nonzero(self.cap[k] > 0)[0]
        loc = {int(i): p for p, i in enumerate(ok)}
        a = m.addVars(len(ok), lb=0.0, vtype=GRB.INTEGER)
        av = [a[p] for p in range(len(ok))]
        m.addLConstr(gp.LinExpr(self.req[ok, 0].tolist(), av), GRB.LESS_EQUAL, float(t['U'][0] - EPS_CAP))
        m.addLConstr(gp.LinExpr(self.req[ok, 1].tolist(), av), GRB.LESS_EQUAL, float(t['U'][1] - EPS_CAP))
        if self.quad:
            # eq. 22: sum_ij W_ij / (d_i d_j) a_i a_j  (non-convex integer QP)
            q = gp.QuadExpr()
            for i, j, w in self.pairs:
                if i in loc and j in loc:
                    q.add(av[loc[i]] * av[loc[j]], w / (self.d[i] * self.d[j]))
            m.setObjective(q)
            m.Params.NonConvex = 2
        else:
            # eq. 15 with (8)-(9) linearised: phi_ij <= W_ij a_i/d_i, phi_ij <= W_ij a_j/d_j
            lin = gp.LinExpr()
            for i, j, w in self.pairs:
                if i in loc and j in loc:
                    ph = m.addVar(lb=0.0, ub=w)
                    m.addLConstr(ph <= (w / self.d[i]) * av[loc[i]])
                    m.addLConstr(ph <= (w / self.d[j]) * av[loc[j]])
                    lin.add(ph, 1.0)
            m.setObjective(lin)
        m.Params.PoolSolutions = max(1, self.pool + 1)
        m.update()
        self.pricing[k] = (m, ok, av)
        return self.pricing[k]

    def price(self, pi, mu, tau, deadline):
        """One CG round over all machine types; returns number of columns added."""
        added = 0
        order = sorted(self.types, key=lambda t: -self.Qres(t['k']))
        for t in order:
            k = t['k']
            if self.Qres(k) <= 0:
                continue
            now = time.time()
            if now >= deadline:
                break
            m, ok, av = self._pricing_model(t)
            ub = np.minimum(self.cap[k][ok], self.dres[ok]).astype(float)
            if ub.max(initial=0) <= 0:
                continue
            m.setAttr('UB', av, ub.tolist())
            m.setAttr('Obj', av, (-pi[ok]).tolist())
            st = np.zeros(len(ok))
            if k in self.last_col:
                li, lc = self.last_col[k]
                pos = np.searchsorted(ok, li)
                st[pos] = np.minimum(lc, ub[pos])
            m.setAttr('Start', av, st.tolist())
            m.Params.TimeLimit = max(0.01, min(tau, deadline - now))
            m.optimize()
            self.stats['pricing_calls'] += 1
            if m.Status == GRB.TIME_LIMIT:
                self.stats['pricing_timeouts'] += 1
            nsol = min(m.SolCount, self.pool + 1)
            cands = []
            for s in range(nsol):
                m.Params.SolutionNumber = s
                x = np.rint(np.array(m.getAttr('Xn', av))).astype(np.int64)
                x = np.minimum(np.maximum(x, 0), ub.astype(np.int64))
                nz = np.nonzero(x)[0]
                if len(nz) == 0:
                    continue
                idx = ok[nz]; cnt = x[nz]
                use = (self.req[idx] * cnt[:, None]).sum(axis=0)
                if (use > t['U'] - 1e-9).any():
                    continue
                ps = self.psi(idx, cnt)
                rc = ps - float(np.dot(pi[idx], cnt)) - mu[k]
                if rc > EPS_RC:
                    cands.append((rc, idx, cnt, ps))
            cands.sort(key=lambda c: -c[0])
            if cands:
                self.last_col[k] = (cands[0][1], cands[0][2])
            for rc, idx, cnt, ps in cands:
                if self.add_col(k, idx, cnt, ps):
                    added += 1
        self.stats['cols_added'] += added
        return added

    def Qres(self, k):
        return self._qres[k]

    def duals(self):
        pi = np.array(self.rmp.getAttr('Pi', self.dem))
        mu = {k: c.Pi for k, c in self.av.items()}
        return pi, mu

    def cg(self, deadline, tau, max_rounds=None):
        """Column generation until no column prices out (or deadline / max_rounds)."""
        rounds = 0
        while True:
            if not self.solve_lp():
                return False
            if time.time() >= deadline or (max_rounds is not None and rounds >= max_rounds):
                return False
            pi, mu = self.duals()
            added = self.price(pi, mu, tau, deadline)
            rounds += 1
            self.stats['cg_rounds'] += 1
            if added == 0:
                if time.time() < deadline:
                    self.solve_lp()
                    return True   # converged (up to the pricing time limit)
                return False

    # ------------------------------------------------------------------ diving
    def _fix(self, c, z):
        k, idx, cnt = self.col_k[c], self.col_idx[c], self.col_cnt[c]
        self.fixed.append((k, idx, cnt, int(z)))
        self.dres[idx] -= cnt * int(z)
        self._qres[k] -= int(z)
        self.rmp.setAttr('RHS', [self.dem[i] for i in idx], [float(self.dres[i]) for i in idx])
        self.av[k].RHS = float(self._qres[k])
        # (b11) residual-size elementary columns where the residual dropped below the elementary size
        for i in idx:
            r = int(self.dres[i])
            if r <= 0:
                continue
            for t in self.types:
                kk = t['k']
                if self.cap[kk][i] > r and self._qres[kk] > 0:
                    self.add_col(kk, np.array([i]), np.array([r]))

    def _round_pass(self, zv, single):
        """Largest z first; round up; decrease until demand/availability hold. Returns #fixed."""
        order = np.argsort(-zv, kind='stable')
        nfix = 0
        for c in order:
            if zv[c] <= 1e-6:
                break
            k, idx, cnt = self.col_k[c], self.col_idx[c], self.col_cnt[c]
            zc = int(math.ceil(zv[c] - 1e-9))
            zd = int((self.dres[idx] // cnt).min())
            zf = min(zc, zd, self._qres[k])
            if zf >= 1:
                self._fix(c, zf)
                nfix += 1
                if single:
                    return nfix
        return nfix

    def run(self, t_start, slice_s, tau):
        """CG (<=50% of the slice), then diving with CG re-activation (pricing until 85%)."""
        self._qres = dict(self.Q)
        t_cg = t_start + 0.5 * slice_s
        t_price = t_start + 0.85 * slice_s
        t_end = t_start + slice_s
        conv = self.cg(t_cg, tau)
        self.stats['cg_converged'] = self.stats.get('cg_converged', True) and conv
        fl, art = self.flow_value()
        self.stats['lp_flow_scaled'] += fl
        self.stats['lp_art'] += art
        steps = 0
        while True:
            if time.time() >= t_end:
                # (c1) out of time: one rounding pass with the current LP values, no re-solves
                zv = np.array(self.rmp.getAttr('X', self.col_var))
                self.stats['batch_fixed'] += self._round_pass(zv, single=False)
                self.stats['dive_timeout'] += 1
                break
            zv = np.array(self.rmp.getAttr('X', self.col_var))
            if self._round_pass(zv, single=True) == 0:
                break
            steps += 1
            if time.time() < t_price:
                self.cg(min(t_price, t_end), tau, max_rounds=3)   # (b11) capped re-activation
            else:
                self.solve_lp()
            if self.rmp.Status != GRB.OPTIMAL:
                break
        self.stats['dive_steps'] += steps
        return self.fixed

    def dispose(self):
        for m, _, _ in self.pricing.values():
            m.dispose()
        self.rmp.dispose()
