"""Instances from the Alibaba microservice traces of 2021 and 2022.

Two sources:
  --fmt 2022 : v2022 trace, files CallGraph_<i>.tar.gz (um, dm = 'MS_x' names) and MSMetricsUpdate_<j>.tar.gz
               (msname, msinstanceid, nodeid, cpu_utilization, memory_utilization).
  --fmt 2021 : v2021 trace, files MSCallGraph_<i>.tar.gz (um, dm = hashed service names) and MSResource_<j>.tar.gz
               (msname, msinstanceid, nodeid, cpu/memory utilization); --max_rows bounds the resource rows read.
Real: services, their containers and the nodes they ran on, service-to-service call counts (um != dm, both services
present in the resource table). Synthetic (the traces have no requests or capacities): per-container request = the
service's mean utilisation, floored at 0.01; identical machines whose capacity makes the slice's CPU occupancy rho_cpu
and memory occupancy rho_mem (raised so that every container fits).
Slices: a random subset of nodes with all containers that ran there, n_mach machines. Output: RASA JSON schema.

usage: python build_ali2.py --src DIR --fmt 2022 --n_mach 2000 --seed 0 --rho_cpu 0.97 --rho_mem 0.9 --out X.json
       python build_ali2.py --src DIR --fmt 2022 --stats
"""
import argparse, os, json, tarfile, glob
import numpy as np
import pandas as pd


def read_tar_csv(path, usecols, chunksize=None, max_rows=None):
    tf = tarfile.open(path)
    f = tf.extractfile(tf.getmembers()[0])
    if chunksize is None:
        return pd.read_csv(f, usecols=usecols, nrows=max_rows)
    return pd.read_csv(f, usecols=usecols, chunksize=chunksize, nrows=max_rows)


def aggregate(src, fmt, max_rows):
    cache = os.path.join(src, 'agg.pkl')
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    if fmt == '2022':
        mfile = glob.glob(os.path.join(src, 'MSMetricsUpdate_*.tar.gz'))[0]
        cfile = glob.glob(os.path.join(src, 'CallGraph_*.tar.gz'))[0]
    else:
        mfile = glob.glob(os.path.join(src, 'MSResource_*.tar.gz'))[0]
        cfile = glob.glob(os.path.join(src, 'MSCallGraph_*.tar.gz'))[0]
    cols = ['msname', 'msinstanceid', 'nodeid', 'cpu_utilization', 'memory_utilization']
    if fmt == '2021':  # MSResource names the utilisation columns instance_cpu_usage / instance_memory_usage
        cols = ['msname', 'msinstanceid', 'nodeid', 'instance_cpu_usage', 'instance_memory_usage']
    parts = []
    for ch in read_tar_csv(mfile, cols, chunksize=2_000_000, max_rows=max_rows):
        ch = ch.rename(columns={'instance_cpu_usage': 'cpu_utilization', 'instance_memory_usage': 'memory_utilization'})
        parts.append(ch.groupby('msinstanceid').agg(msname=('msname', 'first'), nodeid=('nodeid', 'first'),
                                                    cs=('cpu_utilization', 'sum'), ms=('memory_utilization', 'sum'),
                                                    n=('cpu_utilization', 'count')))
    g = pd.concat(parts).groupby(level=0).agg(msname=('msname', 'first'), nodeid=('nodeid', 'first'),
                                              cs=('cs', 'sum'), ms=('ms', 'sum'), n=('n', 'sum'))
    pods = pd.DataFrame({'msinstanceid': g.index, 'msname': g.msname.values, 'nodeid': g.nodeid.values,
                         'cpu': (g.cs / g.n.clip(lower=1)).values, 'mem': (g.ms / g.n.clip(lower=1)).values})
    names = set(pods.msname)
    calls = []
    for ch in read_tar_csv(cfile, ['um', 'dm'], chunksize=2_000_000):
        ch = ch[(ch.um != ch.dm) & ch.um.isin(names) & ch.dm.isin(names)]
        a = np.where(ch.um < ch.dm, ch.um, ch.dm)
        b = np.where(ch.um < ch.dm, ch.dm, ch.um)
        calls.append(pd.DataFrame({'a': a, 'b': b}).value_counts().rename('n').reset_index())
    calls = pd.concat(calls).groupby(['a', 'b'])['n'].sum().reset_index()
    obj = dict(pods=pods, calls=calls)
    pd.to_pickle(obj, cache)
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True); ap.add_argument('--fmt', choices=['2021', '2022'], required=True)
    ap.add_argument('--max_rows', type=int, default=None)
    ap.add_argument('--n_mach', type=int, default=2000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rho_cpu', type=float, default=0.97); ap.add_argument('--rho_mem', type=float, default=0.9)
    ap.add_argument('--out'); ap.add_argument('--stats', action='store_true')
    a = ap.parse_args()
    obj = aggregate(a.src, a.fmt, a.max_rows)
    pods, calls = obj['pods'], obj['calls']
    if a.stats:
        print('pods', len(pods), 'services', pods.msname.nunique(), 'nodes', pods.nodeid.nunique(), 'pairs', len(calls))
        print('pods per node', pods.groupby('nodeid').size().describe().round(1).to_dict())
        print('pods per service', pods.groupby('msname').size().describe().round(1).to_dict())
        tr = set(calls.a) | set(calls.b)
        print('services with traffic', len(tr), 'pods of services with traffic', int(pods.msname.isin(tr).sum()))
        return
    rng = np.random.default_rng(a.seed)
    nodes = np.array(sorted(pods.nodeid.dropna().unique()))
    sel = set(rng.choice(nodes, size=min(a.n_mach, len(nodes)), replace=False))
    p = pods[pods.nodeid.isin(sel)].copy()
    ms = p.groupby('msname').agg(cpu=('cpu', 'mean'), mem=('mem', 'mean')).reset_index()
    ms['cpu'] = ms.cpu.fillna(0).clip(lower=0.01); ms['mem'] = ms.mem.fillna(0).clip(lower=0.01)
    req = ms.set_index('msname')
    cnt = p.groupby('msname').size()
    dem_cpu = float((cnt * req.cpu.reindex(cnt.index)).sum()); dem_mem = float((cnt * req.mem.reindex(cnt.index)).sum())
    nm = len(sel)
    cap_cpu = dem_cpu / (a.rho_cpu * nm); cap_mem = dem_mem / (a.rho_mem * nm)
    cap_cpu = max(cap_cpu, req.cpu.max() * 1.0001); cap_mem = max(cap_mem, req.mem.max() * 1.0001)
    svc = []
    for name, grp in p.groupby('msname'):
        svc.append(dict(Service=str(name), RequestCPU=float(req.loc[name, 'cpu']), RequestMem=float(req.loc[name, 'mem']),
                        ContainerList=[str(x) for x in grp.msinstanceid], CompatibleMachines='*'))
    by_node = p.groupby('nodeid').msinstanceid.apply(list).to_dict()
    mach = [dict(MachineIP=str(n), TotalCPU=cap_cpu, TotalMem=cap_mem, InitialDeployingContainers=[str(x) for x in by_node.get(n, [])])
            for n in sorted(sel)]
    names = set(ms.msname)
    c = calls[calls.a.isin(names) & calls.b.isin(names)]
    tot = float(c.n.sum())
    traf = [dict(Service1=str(r.a), Service2=str(r.b), Traffic=float(r.n) / tot) for r in c.itertuples()]
    json.dump(dict(ServiceList=svc, MachineList=mach, TrafficList=traf), open(a.out, 'w'))
    print(json.dumps(dict(out=a.out, services=len(svc), containers=len(p), machines=nm, pairs=len(traf),
                          occ_cpu=dem_cpu / (cap_cpu * nm), occ_mem=dem_mem / (cap_mem * nm))))


if __name__ == '__main__':
    main()
