"""Service exchanges chosen by lost traffic: a subclass of echo_kern.Echo.

Options (all off by default, so EchoX == Echo when they are absent):
  recipes 'traffic' : loss-weighted traffic recipes (pairs sampled by w_e (1 - a_e)).
      Draw a traffic pair (s, t) with an own lns.PairSampler on Echo's rng (its weights are copied from
      the master's sampler at every master refresh, i.e. every 2 s, instead of being recomputed); swap the
      roles of s and t with prob. 0.5; pick a random host p of t; draw up to 8 residents a of p
      (a not in {s, t}) and keep the one with the smallest L1 request distance to s. Recipe = (a, s):
      "s replaces a next to its partner". Used both on accepted sub-MIPs (in place of the mined list, the
      same count, as recipes 'random' does) and by `fill`.
  fill 1 : when the queue is empty and the table has no eligible re-sweep, generate fill_n (40) recipes of
      the chosen kind ('random' or 'traffic') on demand, so the supply is not tied to accepted sub-MIPs.
"""
import numpy as np

from lns import PairSampler
from echo_kern import Echo


class EchoX(Echo):
    def __init__(self, I, st, o, rng):
        super().__init__(I, st, o, rng)
        self.ts = PairSampler(I, rng) if o.get('recipes') == 'traffic' else None
        self.xt = dict(traffic_made=0, traffic_tries=0, fill_calls=0, fill_made=0)

    # ------------------------------------------------------------ traffic recipes
    def sync(self, sampler):
        """Copy the loss weights of the master's (just refreshed) PairSampler."""
        if self.ts is not None and sampler.p is not None:
            self.ts.p = sampler.p
            self.ts.cdf = sampler.cdf

    def traffic_recipes(self, n):
        I, st, rng = self.I, self.st, self.rng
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
            if len(res) > 8:
                res = [res[i] for i in sorted(rng.choice(len(res), size=8, replace=False))]
            dist = np.abs(I.req[res] - I.req[s]).sum(axis=1)
            a = res[int(np.argmin(dist))]
            out.append((a, s))
        self.xt['traffic_made'] += len(out)
        self.xt['traffic_tries'] += tries
        return out

    def _gen(self, n):
        return self.traffic_recipes(n) if self.o.get('recipes') == 'traffic' else self.random_recipes(n)

    # ------------------------------------------------------------ recipes from accepted sub-MIPs
    def mine(self, K, old_loc, new_loc):
        if self.o.get('recipes') != 'traffic':
            return super().mine(K, old_loc, new_loc)
        # same count as the mined list would have (as recipes 'random' does), traffic recipes instead
        seen = set()
        for m in K[:1] if len(K) == 2 else K:
            ol, nl = old_loc[m], new_loc[m]
            dl = {s: nl.get(s, 0) - ol.get(s, 0) for s in set(ol) | set(nl)}
            for a in (s for s, v in dl.items() if v < 0):
                for b in (s for s, v in dl.items() if v > 0):
                    seen.add((a, b) if a < b else (b, a))
        recs = self.traffic_recipes(min(len(seen), self.o['max_recipes']))
        for r in recs:
            self.add(r)
        return len(recs)

    # ------------------------------------------------------------ on-demand supply
    def _fill_on(self):
        return bool(self.o.get('fill')) and self.o.get('recipes') in ('random', 'traffic')

    def pick(self, now):
        key, new = super().pick(now)
        if key is None and self._fill_on():
            recs = self._gen(int(self.o.get('fill_n', 40)))
            self.xt['fill_calls'] += 1
            self.xt['fill_made'] += len(recs)
            for r in recs:
                self.add(r)
            key, new = super().pick(now)
        return key, new

    def has_work(self, now):
        return True if self._fill_on() else super().has_work(now)
