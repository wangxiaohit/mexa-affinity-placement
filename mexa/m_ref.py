"""Exchange partner of the traffic recipes: a thin wrapper around m_echx.py and echx_kern.py.

With none of the options below set, `--method ref` == `--method echx`. MEXA uses tmatch 0. Options:
  tmatch 1 (default) : traffic recipe partner a = resident of t's host with the smallest L1 request distance to s
                       among <= 8 sampled residents.
  tmatch 0           : a = one uniformly random resident of that host (no size matching).
  tsample N          : number of residents sampled for the size match (default 8).
"""
import numpy as np

import m_echx
import echx_kern
from echx_kern import EchoX

_orig = EchoX.traffic_recipes


def _traffic_recipes_var(self, n):
    I, st, rng = self.I, self.st, self.rng
    tm = int(self.o.get('tmatch', 1))
    ns = int(self.o.get('tsample', 8))
    out = []
    tries = 0
    if self.ts is None or self.ts.p is None:
        return out
    while len(out) < n and tries < 20 * n + 20:
        tries += 1
        s, t = self.ts.pair()
        if rng.random() < 0.5:
            s, t = t, s
        if s == t or not st.sx[t]:
            continue
        hosts = sorted(st.sx[t])
        p = hosts[int(rng.integers(len(hosts)))]
        res = sorted(a for a in st.mx[p] if a != s and a != t)
        if not res:
            continue
        if tm == 0:
            a = res[int(rng.integers(len(res)))]
        else:
            if len(res) > ns:
                res = [res[i] for i in sorted(rng.choice(len(res), size=ns, replace=False))]
            dist = np.abs(I.req[res] - I.req[s]).sum(axis=1)
            a = res[int(np.argmin(dist))]
        out.append((a, s))
    self.xt['traffic_made'] += len(out)
    self.xt['traffic_tries'] += tries
    return out


def run(I, st, val, T, P, seed, t_start, checkpoints, opts, k, sub_tl):
    o = dict(opts or {})
    patched = ('tmatch' in o and int(o['tmatch']) != 1) or ('tsample' in o and int(o['tsample']) != 8)
    if patched:
        EchoX.traffic_recipes = _traffic_recipes_var
    try:
        return m_echx.run(I, st, val, T, P, seed, t_start, checkpoints, o, k, sub_tl)
    finally:
        EchoX.traffic_recipes = _orig
