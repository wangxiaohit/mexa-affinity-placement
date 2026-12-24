"""Directed call counts behind an Alibaba instance family, for the local-first router of experiments/route.py.
build_ali2.py pools the two directions of each service pair; this script counts them separately from the same trace file
(um = caller, dm = callee, as recorded) and checks that they add up to the pooled counts in agg.pkl.

usage: python call_directions.py TRACE_DIR 'MSCallGraph_*.tar.gz' dir2021.csv     (Alibaba 2022: 'CallGraph_*.tar.gz' dir2022.csv)
"""
import sys, glob, tarfile, numpy as np, pandas as pd
src, pat, out = sys.argv[1:4]
obj = pd.read_pickle(src + "/agg.pkl"); names = set(obj["pods"].msname)
pooled = {k: int(n) for k, n in zip(zip(obj["calls"].a, obj["calls"].b), obj["calls"].n)}
parts = []
with tarfile.open(glob.glob(src + "/" + pat)[0]) as tf:
    fh = tf.extractfile([m for m in tf.getmembers() if m.isfile()][0])
    for ch in pd.read_csv(fh, usecols=["um", "dm"], chunksize=2_000_000):
        ch = ch[(ch.um != ch.dm) & ch.um.isin(names) & ch.dm.isin(names)]
        parts.append(ch.value_counts().rename("n").reset_index())
d = pd.concat(parts).groupby(["um", "dm"])["n"].sum().reset_index()
D = {(r.um, r.dm): int(r.n) for r in d.itertuples()}
und = {}
for (u, v), n in D.items():
    k = (min(u, v), max(u, v)); und[k] = und.get(k, 0) + n
assert und == pooled, "directed and pooled counts differ"
main = sum(max(D.get(k, 0), D.get((k[1], k[0]), 0)) for k in und)
print("pairs %d; share of the calls in the main direction of their pair %.4f" % (len(und), main / sum(und.values())))
d.to_csv(out, index=False)
