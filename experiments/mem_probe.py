# Memory of one 60-s run of MEXA on M2 (seed 200, lost-traffic draw, six machines per sub-MIP): PSS and RSS of the master and all its descendants, sampled every
# second from /proc/<pid>/smaps_rollup. Writes $W/results/mem_M2_s200.json. usage: python mem_probe.py
import os, sys, time, subprocess, json
W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
OUT = W + "/results"
os.makedirs(OUT, exist_ok=True)
inst = W + "/data/instances/M2.json"
cmd = ["python", "run.py", "--P", "8", "--start", "greedy", "--inst", inst, "--T", "60", "--cps", "10,20,30,45,60",
       "--seed", "200", "--method", "hyb", "--opts", '{"phi":0.75}', "--tag", "mem", "--out", OUT]


def kids():
    m = {}
    for d in os.listdir("/proc"):
        if not d.isdigit(): continue
        try:
            s = open("/proc/%s/stat" % d).read()
            pp = int(s[s.rfind(")") + 2:].split()[1])
            m.setdefault(pp, []).append(int(d))
        except Exception:
            pass
    return m


def tree(root):
    m = kids(); out = [root]; i = 0
    while i < len(out):
        out += m.get(out[i], []); i += 1
    return out


def mem(pid):
    r = {"Pss": 0, "Rss": 0}
    try:
        for line in open("/proc/%d/smaps_rollup" % pid):
            k = line.split(":")[0]
            if k in r: r[k] = int(line.split()[1])
    except Exception:
        pass
    return r


p = subprocess.Popen(cmd, cwd=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
t0 = time.time(); S = []
while p.poll() is None:
    pids = tree(p.pid)
    ms = {q: mem(q) for q in pids}
    S.append(dict(t=round(time.time() - t0, 2), n=len(pids), master_pss_mb=ms[p.pid]["Pss"] / 1024,
                  total_pss_mb=sum(v["Pss"] for v in ms.values()) / 1024, total_rss_mb=sum(v["Rss"] for v in ms.values()) / 1024))
    time.sleep(1.0)
res = dict(cmd=" ".join(cmd), rc=p.returncode, samples=len(S),
           peak_total_pss_mb=max(s["total_pss_mb"] for s in S), peak_master_pss_mb=max(s["master_pss_mb"] for s in S),
           peak_total_rss_mb=max(s["total_rss_mb"] for s in S), max_procs=max(s["n"] for s in S), series=S)
json.dump(res, open(OUT + "/mem_M2_s200.json", "w"), indent=1)
print({k: v for k, v in res.items() if k != "series"})
