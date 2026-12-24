"""Value of a machine's contents (loc_value), used by MEXA, and a cell-masked sub-MIP that MEXA does not use.

The sub-MIP:

Neighbourhood: machines N, current assignment loc = {m: {s: c}}, and free cells free = {m: set(s)}.
Cells not free keep their value and enter as constants. For every service with a free cell, the
total over its free cells is fixed (not per machine), so a service's footprint can move between the
machines where it is free.

  max  sum_{e=(i,j)} w_e sum_{m in N} z_em
  s.t. z_em <= x_im/d_i  (free cell)   or   z_em <= x0_im/d_i  (frozen cell: upper bound of z)
       sum_{m: (s,m) free} x_sm = sum_{m: (s,m) free} x0_sm
       sum_{s free on m} req_s x_sm <= cap_m - frozen load of m
       x_sm = 0 if s not allowed on m; x integer; MIP start = x0.
Pairs with both endpoints frozen on m are constant and dropped. The returned values are re-scored
exactly on the whole machines (all pairs), so the move composes with moves on other machines.
"""
import numpy as np
import highspy

from core import allowed


def loc_value(I, l):
    """Affinity realised on one machine given its assignment dict l (traffic units)."""
    v = 0.0
    items = list(l.items())
    d = I.d
    for x in range(len(items)):
        s, c = items[x]
        adj = I.adj[s]
        if not adj:
            continue
        fs = c / d[s]
        for y in range(x + 1, len(items)):
            t, c2 = items[y]
            w = adj.get(t)
            if w:
                ft = c2 / d[t]
                v += w * (fs if fs < ft else ft)
    return v


def solve_masked(I, N, loc, free, time_limit=1.0, seed=0):
    """Returns (new_loc, old_val, new_val, info). new_loc covers all machines of N."""
    old_val = sum(loc_value(I, loc[m]) for m in N)
    # totals over free cells
    n = {}
    for m in N:
        for s in free.get(m, ()):
            n[s] = n.get(s, 0) + loc[m].get(s, 0)
    # cells: only services with a positive free total
    cells = []
    cid = {}
    frozen_load = {}
    for m in N:
        fm = free.get(m, ())
        fl = np.zeros(2)
        for s, c in loc[m].items():
            if s not in fm or n.get(s, 0) == 0:
                fl += c * I.req[s]
        frozen_load[m] = fl
        for s in sorted(fm):
            if n.get(s, 0) > 0:
                cid[(s, m)] = len(cells)
                cells.append((s, m))
    if not cells:
        return loc, old_val, old_val, 'nocells'
    nx = len(cells)
    ub_x = np.zeros(nx)
    for j, (s, m) in enumerate(cells):
        if not allowed(I, s, m):
            continue
        u = float(n[s])
        room = I.cap[m] - frozen_load[m]
        for r in range(2):
            if I.req[s, r] > 0:
                u = min(u, np.floor((room[r] + 1e-7) / I.req[s, r]))
        ub_x[j] = max(u, float(loc[m].get(s, 0)))  # never cut off the current value
    # z variables: (endpoint a, endpoint b, machine, weight)
    zs = []  # (ja or -1, fa, jb or -1, fb, w, ubz)  ja = x column of a if free else -1
    for m in N:
        l = loc[m]
        fm = [s for s in free.get(m, ()) if (s, m) in cid and I.adj[s]]
        if not fm:
            continue
        fset = set(fm)
        cand = set(fm)
        for s in l:
            if I.adj[s]:
                cand.add(s)
        for s in fm:
            adj = I.adj[s]
            for t in cand:
                if t == s:
                    continue
                tf = t in fset
                if tf and t < s:
                    continue
                w = adj.get(t)
                if not w:
                    continue
                ja = cid[(s, m)]
                if tf:
                    zs.append((ja, I.d[s], cid[(t, m)], I.d[t], w, 1.0))
                else:
                    zs.append((ja, I.d[s], -1, 0, w, min(1.0, l[t] / I.d[t])))
    if not zs:
        return loc, old_val, old_val, 'nopairs'
    nz = len(zs)
    nv = nx + nz
    cost = np.zeros(nv)
    lb = np.zeros(nv)
    ub = np.zeros(nv)
    ub[:nx] = ub_x
    ri, ci, vv, rlo, rhi = [], [], [], [], []
    inf = highspy.kHighsInf
    r = 0
    for e, (ja, da, jb, db, w, ubz) in enumerate(zs):
        j = nx + e
        cost[j] = w
        ub[j] = ubz
        ri += [r, r]; ci += [j, ja]; vv += [1.0, -1.0 / da]
        rlo.append(-inf); rhi.append(0.0); r += 1
        if jb >= 0:
            ri += [r, r]; ci += [j, jb]; vv += [1.0, -1.0 / db]
            rlo.append(-inf); rhi.append(0.0); r += 1
    # totals over free cells
    by_s = {}
    for j, (s, m) in enumerate(cells):
        by_s.setdefault(s, []).append(j)
    for s, js in by_s.items():
        for j in js:
            ri.append(r); ci.append(j); vv.append(1.0)
        rlo.append(float(n[s])); rhi.append(float(n[s])); r += 1
    # capacity
    by_m = {}
    for j, (s, m) in enumerate(cells):
        by_m.setdefault(m, []).append(j)
    for m, js in by_m.items():
        room = I.cap[m] - frozen_load[m]
        for res in range(2):
            for j in js:
                ri.append(r); ci.append(j); vv.append(I.req[cells[j][0], res])
            rlo.append(-inf); rhi.append(float(room[res])); r += 1
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.setOptionValue('threads', 1)
    h.setOptionValue('time_limit', float(time_limit))
    h.setOptionValue('mip_rel_gap', 1e-6)
    h.setOptionValue('random_seed', int(seed) % 2147483647)
    lp = highspy.HighsLp()
    lp.num_col_ = nv
    lp.col_cost_ = cost
    lp.col_lower_ = lb
    lp.col_upper_ = ub
    lp.sense_ = highspy.ObjSense.kMaximize
    lp.num_row_ = r
    lp.row_lower_ = np.array(rlo)
    lp.row_upper_ = np.array(rhi)
    ri = np.array(ri); ci = np.array(ci); vv = np.array(vv)
    o = np.lexsort((ri, ci))
    ri, ci, vv = ri[o], ci[o], vv[o]
    start = np.zeros(nv + 1, dtype=np.int64)
    np.add.at(start, ci + 1, 1)
    start = np.cumsum(start).astype(np.int32)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = start
    lp.a_matrix_.index_ = ri.astype(np.int32)
    lp.a_matrix_.value_ = vv
    lp.a_matrix_.num_col_ = nv
    lp.a_matrix_.num_row_ = r
    lp.integrality_ = [highspy.HighsVarType.kInteger] * nx + [highspy.HighsVarType.kContinuous] * nz
    h.passModel(lp)
    x0 = np.zeros(nv)
    for j, (s, m) in enumerate(cells):
        x0[j] = loc[m].get(s, 0)
    for e, (ja, da, jb, db, w, ubz) in enumerate(zs):
        v = min(x0[ja] / da, ubz)
        if jb >= 0:
            v = min(v, x0[jb] / db)
        x0[nx + e] = v
    sol = highspy.HighsSolution()
    sol.col_value = list(x0)
    sol.value_valid = True
    h.setSolution(sol)
    h.run()
    status = str(h.getModelStatus())
    try:
        xv = np.array(h.getSolution().col_value)
    except Exception:
        return loc, old_val, old_val, 'nosol'
    if len(xv) != nv:
        return loc, old_val, old_val, 'nosol'
    xi = np.rint(xv[:nx]).astype(np.int64)
    new_loc = {}
    for m in N:
        fm = free.get(m, ())
        new_loc[m] = {s: c for s, c in loc[m].items() if (s, m) not in cid}
    for j, (s, m) in enumerate(cells):
        if xi[j] > 0:
            new_loc[m][s] = int(xi[j])
    # feasibility guard and exact re-evaluation
    for s, js in by_s.items():
        if sum(int(xi[j]) for j in js) != n[s]:
            return loc, old_val, old_val, 'demandviol'
    for m in N:
        used = np.zeros(2)
        for s, c in new_loc[m].items():
            if c < 0 or (c > 0 and not allowed(I, s, m)):
                return loc, old_val, old_val, 'compatviol'
            used += c * I.req[s]
        if (used > I.cap[m] + 1e-7).any():
            return loc, old_val, old_val, 'capviol'
    new_val = sum(loc_value(I, new_loc[m]) for m in N)
    return new_loc, old_val, new_val, status + '|nx=%d|nz=%d' % (nx, nz)
