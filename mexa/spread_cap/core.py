"""Instance loading, placement state, feasibility and affinity scoring.

Semantics follow the RASA repo (commit ccfc689) source_code/utility/preprocess_data.py and
result_check.py:
  * resources are scaled by L = 1e5 (as in the repo);
  * traffic p is a dict keyed by ordered (i, j); a later duplicate key overwrites an earlier one;
  * total traffic = sum(p.values());
  * affinity(x) = sum_{(i,j)} p_ij * sum_m min(x_im/d_i, x_jm/d_j);  ratio = affinity / total.
Compatibility: a service may use machine m iff CompatibleMachines == '*' or m's IP is listed.
(The repo assigns every machine ONE random node level, which is stricter; we use the raw lists.)
"""
import json, os, pickle, hashlib
import numpy as np

L = 100000.0
CACHE = os.path.join(os.environ.get('W', '.'), 'data', 'inst_cache')


class Instance:
    pass


def load(path, use_cache=True):
    I = _load(path, use_cache)
    a = os.environ.get('SPREAD')
    I.spread = float(a) if a else None
    I.ucap = np.maximum(1, np.ceil(I.spread * I.d - 1e-9)).astype(np.int64) if a else I.d.copy()
    I.ucapl = I.ucap.tolist()
    return I


def _load(path, use_cache=True):
    path = os.path.abspath(path)
    key = hashlib.sha1((path + str(os.path.getsize(path)) + str(os.path.getmtime(path))).encode()).hexdigest()[:12]
    cp = os.path.join(CACHE, os.path.basename(path) + '.' + key + '.pkl')
    if use_cache and os.path.exists(cp):
        with open(cp, 'rb') as f:
            return pickle.load(f)
    with open(path, 'r', encoding='utf-8') as f:
        js = json.load(f)
    I = Instance()
    I.name = os.path.basename(path).replace('.json', '')
    I.src = path
    svc = js['ServiceList']
    I.S = len(svc)
    I.svc_names = [s['Service'] for s in svc]
    sidx = {n: i for i, n in enumerate(I.svc_names)}
    I.d = np.array([len(s['ContainerList']) for s in svc], dtype=np.int64)
    I.req = np.array([[float(s['RequestCPU']), float(s['RequestMem'])] for s in svc]) * L
    cont2svc = {}
    I.cont_names = []
    for i, s in enumerate(svc):
        for c in s['ContainerList']:
            cont2svc[c] = i
        I.cont_names.append(list(s['ContainerList']))
    mach = js['MachineList']
    I.M = len(mach)
    I.ips = [m['MachineIP'] for m in mach]
    midx = {ip: k for k, ip in enumerate(I.ips)}
    I.cap = np.array([[float(m['TotalCPU']), float(m['TotalMem'])] for m in mach]) * L
    # compatibility groups
    groups = {}
    I.cgroup = np.zeros(I.S, dtype=np.int64)
    I.callowed = []  # list of bool arrays (None = all)
    for i, s in enumerate(svc):
        cm = s['CompatibleMachines']
        k = '*' if cm == '*' else hashlib.sha1(json.dumps(sorted(cm)).encode()).hexdigest()
        if k not in groups:
            groups[k] = len(groups)
            if cm == '*':
                I.callowed.append(None)
            else:
                a = np.zeros(I.M, dtype=bool)
                for ip in cm:
                    if ip in midx:
                        a[midx[ip]] = True
                I.callowed.append(a)
        I.cgroup[i] = groups[k]
    I.has_compat = any(a is not None for a in I.callowed)
    # initial placement
    x0 = {}
    for k, m in enumerate(mach):
        for c in m['InitialDeployingContainers']:
            s = cont2svc[c]
            x0[(s, k)] = x0.get((s, k), 0) + 1
    I.x0 = coo_from_dict(x0)
    # traffic: dict semantics (last wins)
    p = {}
    for t in js['TrafficList']:
        p[(sidx[t['Service1']], sidx[t['Service2']])] = float(t['Traffic'])
    I.total = sum(p.values())
    keys = list(p.keys())
    I.pi = np.array([a for a, b in keys], dtype=np.int64)
    I.pj = np.array([b for a, b in keys], dtype=np.int64)
    I.pw = np.array([p[k] for k in keys])
    I.self_pair = (I.pi == I.pj)
    # adjacency (undirected, aggregated, excluding self pairs) for heuristics
    adj = [dict() for _ in range(I.S)]
    for a, b, w in zip(I.pi, I.pj, I.pw):
        if a == b:
            continue
        adj[a][b] = adj[a].get(b, 0.0) + w
        adj[b][a] = adj[b].get(a, 0.0) + w
    I.adj = adj
    os.makedirs(CACHE, exist_ok=True)
    with open(cp, 'wb') as f:
        pickle.dump(I, f, protocol=4)
    return I


def coo_from_dict(x):
    if not x:
        return np.zeros((0, 3), dtype=np.int64)
    a = np.array([(s, m, c) for (s, m), c in x.items() if c > 0], dtype=np.int64)
    return a[np.lexsort((a[:, 1], a[:, 0]))]


def allowed(I, s, m):
    a = I.callowed[I.cgroup[s]]
    return True if a is None else bool(a[m])


# ---------------------------------------------------------------- placement state
class State:
    """x stored twice: by machine (mx[m] = {s: c}) and by service (sx[s] = {m: c})."""

    def __init__(self, I, coo=None):
        self.I = I
        self.mx = [dict() for _ in range(I.M)]
        self.sx = [dict() for _ in range(I.S)]
        self.used = np.zeros((I.M, 2))
        if coo is not None:
            for s, m, c in coo:
                self.add(int(s), int(m), int(c))

    def add(self, s, m, c):
        if c == 0:
            return
        v = self.mx[m].get(s, 0) + c
        if v == 0:
            del self.mx[m][s]; del self.sx[s][m]
        else:
            self.mx[m][s] = v; self.sx[s][m] = v
        self.used[m] += c * self.I.req[s]

    def coo(self):
        rows = [(s, m, c) for m in range(self.I.M) for s, c in self.mx[m].items()]
        a = np.array(rows, dtype=np.int64) if rows else np.zeros((0, 3), dtype=np.int64)
        return a[np.lexsort((a[:, 1], a[:, 0]))] if len(a) else a

    def copy(self):
        st = State(self.I)
        st.mx = [dict(d) for d in self.mx]
        st.sx = [dict(d) for d in self.sx]
        st.used = self.used.copy()
        return st


def machine_value(I, st, m, pairs_by_svc=None):
    """Affinity (traffic units) realised on machine m."""
    loc = st.mx[m]
    v = 0.0
    for s, c in loc.items():
        for t, w in I.adj[s].items():
            if t > s and t in loc:
                v += w * min(c / I.d[s], loc[t] / I.d[t])
    return v


def affinity(I, coo):
    """Exact repo-equivalent score. Returns (affinity, ratio in [0,1])."""
    sx = [dict() for _ in range(I.S)]
    for s, m, c in coo:
        sx[int(s)][int(m)] = sx[int(s)].get(int(m), 0) + int(c)
    tot = 0.0
    for a, b, w in zip(I.pi, I.pj, I.pw):
        A, B = sx[a], sx[b]
        if len(A) > len(B):
            A, B, da, db = B, A, I.d[b], I.d[a]
        else:
            da, db = I.d[a], I.d[b]
        acc = 0.0
        for m, c in A.items():
            c2 = B.get(m)
            if c2:
                acc += min(c / da, c2 / db)
        tot += w * acc
    return tot, (tot / I.total if I.total > 0 else 0.0)


def check(I, coo, tol=0.0):
    """Feasibility as in repo result_check (integer, resources >= 0, demand, compatibility).
    Returns dict of booleans and the min free resource."""
    if len(coo) and (not np.isfinite(coo).all() or not np.equal(coo,np.floor(coo)).all() or np.min(coo)<0 or np.max(coo[:,0])>=I.S or np.max(coo[:,1])>=I.M):
        return dict(integer=False,resources=False,compat=False,demand=False,feasible=False)
    x_s = np.zeros(I.S, dtype=np.int64)
    used = np.zeros((I.M, 2))
    compat_ok = True
    cell = {}
    int_ok = True
    for s, m, c in coo:
        s, m, c = int(s), int(m), int(c)
        if c < 0:
            int_ok = False
        x_s[s] += c
        used[m] += c * I.req[s]
        cell[(s, m)] = cell.get((s, m), 0) + c
        if c > 0 and not allowed(I, s, m):
            compat_ok = False
    free = I.cap - used
    over = sum(v > I.ucap[s] for (s, m), v in cell.items())     # cells above the spread cap
    return dict(integer=int_ok, resources=bool(free.min() >= -tol), min_free=float(free.min()),
                demand=bool((x_s == I.d).all()), compat=compat_ok, spread=I.spread, spread_over=int(over),
                feasible=bool(int_ok and free.min() >= -tol and (x_s == I.d).all() and compat_ok and over == 0))


def save_placement(path, coo, meta):
    np.savez_compressed(path, coo=coo)
    with open(path.replace('.npz', '') + '.json', 'w') as f:
        json.dump(meta, f, indent=1)


def schedule_to_coo(I, schedule):
    """Repo output format {ip: [container names]} -> coo."""
    cont2svc = {}
    for s, names in enumerate(I.cont_names):
        for c in names:
            cont2svc[c] = s
    midx = {ip: k for k, ip in enumerate(I.ips)}
    x = {}
    for ip, conts in schedule.items():
        m = midx[ip]
        for c in conts:
            s = cont2svc[c]
            x[(s, m)] = x.get((s, m), 0) + 1
    return coo_from_dict(x)
