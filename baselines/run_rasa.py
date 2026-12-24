"""Run RASA (ICDE 2024) or the POP baseline from the patched copy of the RASA repository (rasa/README.md)
under the budget rules below, time it, and rescore with core.

usage: python run_rasa.py --alg rasa|pop --inst PATH --T 60 --seed 20 --out DIR [--threads 8] [--part_num 4]

* The method runs in one child process ($W/data/rasa_repo_patched/ours_driver.py) that holds exactly one
  Gurobi environment (repo code is serial; no process pool). Gurobi Threads = --threads (8),
  Seed = --seed, set on the default environment before the instance is read.
* The repo's own time parameter (max_time) is set to T. Budget clock ('runtime') = from the end of
  instance reading inside the child (after read_from_json_stream) to the complete placement
  (after the repo's first-fit completion), so RASA's partitioning and algorithm selection count.
  Overruns are recorded as they are (no truncation): see 'over_budget'.
* core_seconds = process CPU (all Gurobi threads) inside that window; core_seconds_proc = whole
  child process (rusage), including reading and the repo's own result check.
* The output of the child is written to <name>.log next to the result, without the lines about the Gurobi licence.
"""
import argparse, os, sys, json, time, subprocess, threading, re, resource
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core

W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
REPO = os.path.join(W, 'data', 'rasa_repo_patched')
DRIVER = os.path.join(REPO, 'ours_driver.py')
LIC_RE = re.compile(r'WLS|Licen[cs]e|registered to|Username|TokenServer|gurobi\.lic', re.I)


def cg_stat():
    try:
        d = {}
        for line in open('/sys/fs/cgroup/cpu.stat'):
            k, v = line.split()
            d[k] = int(v)
        return d
    except Exception:
        return {}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--alg', required=True, choices=['rasa', 'pop'])
    ap.add_argument('--inst', required=True)
    ap.add_argument('--T', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--part_num', type=int, default=4, help='POP partitions (repo scripts use 4)')
    ap.add_argument('--kill_after', type=float, default=None,
                    help='safety kill of a hung child, seconds (default 10*T+7200; POP on M2 needs ~15-20 min '
                         'at T=60 because model building is not time-limited); a killed run is recorded as failed')
    ap.add_argument('--tag', default='')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    I = core.load(a.inst)
    name = '%s_%s_T%d_s%d%s' % (I.name, a.alg, a.T, a.seed, ('_' + a.tag) if a.tag else '')
    final = os.path.join(a.out, name + '.json')
    if os.path.exists(final):
        print('already done, nothing was run: %s exists. To run again, delete it or choose another --out or --tag.' % final); return
    sched = os.path.join(a.out, name + '_schedule.json')
    timing = os.path.join(a.out, name + '_timing.json')
    logp = os.path.join(a.out, name + '.log')
    for p in (sched, timing):
        if os.path.exists(p):
            os.remove(p)
    env = dict(os.environ, PYTHONHASHSEED=str(a.seed), OURS_TIMING_OUT=timing)
    cmd = [sys.executable, DRIVER, a.alg, os.path.abspath(a.inst), sched, str(a.T), str(a.seed), str(a.threads)]
    if a.alg == 'pop':
        cmd.append(str(a.part_num))
    kill_after = a.kill_after if a.kill_after is not None else 10 * a.T + 7200
    load0 = os.getloadavg()
    cg0 = cg_stat()
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    killed = False
    p = subprocess.Popen(cmd, cwd=os.path.join(REPO, 'source_code'), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')

    def stop():
        nonlocal killed
        killed = True; p.kill()
    timer = threading.Timer(kill_after, stop); timer.daemon = True; timer.start()
    with open(logp, 'w', buffering=1) as fh:      # Gurobi prints licence names and numbers at start-up: these lines never reach the disk
        for line in p.stdout:
            if not LIC_RE.search(line): fh.write(line)
    rc = p.wait(); timer.cancel()
    wall_proc = time.time() - t0
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cg1 = cg_stat()
    load1 = os.getloadavg()
    meta = dict(inst=I.name, alg=a.alg, method=a.alg, seed=a.seed, T=a.T, threads=a.threads,
                part_num=(a.part_num if a.alg == 'pop' else None), gurobi_envs=1,
                returncode=rc, killed=killed, wall_proc=wall_proc,
                core_seconds_proc=(ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime),
                loadavg=load0, loadavg_start=load0, loadavg_end=load1,
                cg_throttled_usec=(cg1.get('throttled_usec', 0) - cg0.get('throttled_usec', 0)) if cg0 else None,
                cg_usage_usec=(cg1.get('usage_usec', 0) - cg0.get('usage_usec', 0)) if cg0 else None,
                maxrss_mb_child=ru1.ru_maxrss / 1024, host_time=time.strftime('%Y-%m-%d %H:%M:%S'),
                cmd=' '.join(cmd))
    log_tail = open(logp, errors='replace').read()
    if rc != 0 or not os.path.exists(sched) or not os.path.exists(timing):
        meta.update(failed=True, error_tail=log_tail[-3000:])
        with open(os.path.join(a.out, name + '_FAILED.json'), 'w') as f:
            json.dump(meta, f, indent=1, default=float)
        print('FAILED', json.dumps({k: meta[k] for k in ('inst', 'alg', 'seed', 'T', 'returncode', 'killed', 'wall_proc')}))
        print(log_tail[-2000:])
        return
    tm = json.load(open(timing))
    runtime = tm['t_solved'] - tm['t_loaded']
    m = re.findall(r'After the optimization: The gained affinity = ([0-9.]+)%', log_tail)
    repo_ratio = float(m[-1]) / 100 if m else None
    sel = re.findall(r'GCN algorithm selection: logits=.* -> (cg|mip)', log_tail)
    coo = core.schedule_to_coo(I, json.load(open(sched)))
    aff, ratio = core.affinity(I, coo)
    chk = core.check(I, coo)
    meta.update(failed=False, runtime=runtime, wall=runtime, over_budget=bool(runtime > a.T),
                t_read=tm['t_loaded'] - tm['t_start'], core_seconds=tm['cpu_solved'] - tm['cpu_loaded'],
                ratio=ratio, repo_ratio=repo_ratio, feasible=chk, gcn_selection=sel,
                pricing_nosol=log_tail.count('[ours] pricing: no feasible solution'),
                pop_nosol_parts=log_tail.count('[ours] POP part: no feasible solution'),
                repo_total_runtime=(float(re.findall(r'Total runtime: ([0-9.]+) seconds', log_tail)[-1])
                                    if re.findall(r'Total runtime: ([0-9.]+) seconds', log_tail) else None))
    np.savez_compressed(os.path.join(a.out, name + '.npz'), coo=coo)
    with open(final + '.tmp', 'w') as f:
        json.dump(meta, f, indent=1, default=float)
    os.replace(final + '.tmp', final)
    os.remove(sched)
    os.remove(timing)
    print(json.dumps({k: meta[k] for k in ('inst', 'alg', 'seed', 'T', 'ratio', 'repo_ratio', 'runtime', 'wall_proc',
                                           'core_seconds', 'over_budget')}, default=float))
    print('feasible', chk)


if __name__ == '__main__':
    main()
