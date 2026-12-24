"""Runs the experiments of the paper. runs.csv lists every run (study, command, instance, seed, budget and the score A in the paper), in the
order in which the runs of a study were started; commands.json holds the command of each method, taken from the run records.

usage: python run_study.py --list                                             studies, methods, instances and seeds
       python run_study.py --study equal --method MEXA --instance M2 --seed 300            one run
       python run_study.py --study delivery --gate                            a whole study, scheduled as in the paper
options: --method, --instance (paper or file name) and --seed take comma-separated lists.
  --T SECONDS   shorter or longer runs for a trial: scales every budget of the command; the score of the paper beside it is that of the full budget
  --P N         another number of workers or solver threads (the paper: 8, unless the command says otherwise)
                runs with --T or --P go to $W/trial_T<T>_P<N>/ instead of $W/runs/
  --cpus LIST   CPU numbers for the run, e.g. 0-7 (default: the first eight that this process may use)
  --gate        waits before each run as in the paper and picks the cores itself: three consecutive 2-s windows with CPU use of the container
                below 10 cores, throttled time below 5%, one-minute load below 130 and eight physical cores of socket 0 below 30% use across
                siblings; pins to the eight least busy cores of the last window; repeats a run up to twice if throttled time exceeds 5% of it
  --dry-run     prints the commands only

Output of a run: $W/runs/<id>/<step>/ (JSON and placement of the method) and $W/runs/<id>/record.json (commands, times from launch, result of the
independent check). Times start after the instance is loaded by this script; 'verified' is when the placement is loaded, checked and scored.
'on_time' (verified within the budget) has a meaning in the delivery study only: 55 s of search, deadline 60 s. In the other studies the search
itself takes the whole budget, so it is false as a rule.
A run with a record is done and is not repeated. Anything else in the folder of a run is removed before it starts: the published placements that
data_tools/placements_to_runs.py puts there (they are no runs) and the rest of an interrupted run."""
import argparse, csv, glob, json, os, shutil, signal, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'mexa'))
clock = time.monotonic


def cpu_list(s):
    out = []
    for p in s.split(','):
        a, _, b = p.partition('-'); out += range(int(a), int(b or a) + 1)
    return out


# ---- scheduling
def cg():
    """CPU statistics of the container (cgroup v2); zeros if there are none"""
    try: return {l.split()[0]: int(l.split()[1]) for l in open('/sys/fs/cgroup/cpu.stat')}
    except OSError: return {}
def cg_use(a, b, wall):
    d = lambda k: (b.get(k, 0) - a.get(k, 0)) / 1e6 / wall
    return dict(cores=d('usage_usec'), throttle=d('throttled_usec'))
def core_times():
    r = {}
    for l in open('/proc/stat'):
        if l.startswith('cpu') and l[3].isdigit():
            s = l.split(); v = list(map(int, s[1:9])); r[int(s[0][3:])] = (sum(v), v[3] + v[4])
    return r
def topology():
    """physical cores of socket 0 that this process may use, each with its hardware threads"""
    g = {}
    for c in sorted(os.sched_getaffinity(0)):
        p = '/sys/devices/system/cpu/cpu%d/topology/' % c
        if int(open(p + 'physical_package_id').read()) == 0: g.setdefault(int(open(p + 'core_id').read()), []).append(c)
    return [(a[0], a) for a in g.values()]
def gate(topo):
    ok = 0
    while True:
        a, z, t = core_times(), cg(), clock(); time.sleep(2.); b = core_times(); u = cg_use(z, cg(), clock() - t)
        busy = {k: 1 - (b[k][1] - a[k][1]) / max(1, b[k][0] - a[k][0]) for k in a}
        pool = sorted((sum(busy[k] for k in sib), c) for c, sib in topo)
        if len(pool) < 8: sys.exit('--gate needs eight physical cores on socket 0')
        if u['cores'] < 10 and u['throttle'] < .05 and os.getloadavg()[0] < 130 and pool[7][0] < .30:
            ok += 1
            if ok == 3: return [c for _, c in pool[:8]]
        else: ok = 0; print('waiting', {k: round(v, 2) for k, v in u.items()}, 'load %.0f' % os.getloadavg()[0], flush=True); time.sleep(10)


# ---- one run
def code_dir(variant, script):
    """mexa/ or baselines/; for a variant, a merged copy with the variant's files on top"""
    if variant == 'mexa': return os.path.join(REPO, 'mexa' if os.path.exists(os.path.join(REPO, 'mexa', script)) else 'baselines')
    d = os.path.join(W, 'build', variant)
    if not os.path.isdir(d):
        os.makedirs(d + '.tmp', exist_ok=True)
        for s in ('mexa', 'baselines', 'mexa/' + variant):
            for f in glob.glob(os.path.join(REPO, s, '*.py')): shutil.copy(f, d + '.tmp')
        os.replace(d + '.tmp', d)
    return d
def fill(argv, job, root, scale, P=None):
    name, seed = job['instance'], job['seed']; rep = job['study'] == 'replacement'; data = os.path.join(W, 'data', 'replacement' if rep else 'instances')
    if scale != 1:                          # trial runs: whole seconds (run_rasa.py takes no fractions), at least one
        num = lambda v: '%d' % max(1, round(v * scale)); T0 = float(job['budget_s'])
        argv = [num(float(x)) if k == '--T' else num(float(x.split(',')[-1])) if k == '--cps' else x.replace('_T%g_' % T0, '_T%s_' % num(T0)) for k, x in zip([''] + argv[:-1], argv)]
    if P: argv = ['%d' % P if k in ('--P', '--threads') else x.replace('_P8_', '_P%d_' % P) for k, x in zip([''] + argv[:-1], argv)]
    return [x.replace('{INST}', os.path.join(data, name + '.json')).replace('{REP}', data).replace('{NAME}', name).replace('{SEED}', seed).replace('{OUT}', root) for x in argv]
def workers(cmd):
    """number of workers or solver threads in the command of the paper"""
    return max([int(v) for _, a in cmd['steps'] for k, v in zip(a, a[1:]) if k in ('--P', '--threads')], default=1)
def invoke(argv, cwd, env, log, limit, cpus):
    with open(log, 'w') as f:
        p = subprocess.Popen([sys.executable] + argv, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=lambda: os.sched_setaffinity(0, cpus))
        try: return p.wait(timeout=limit)
        except subprocess.TimeoutExpired: return -124
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL); p.wait()
def result(d):
    f = [x for x in glob.glob(d + '/*.json') if os.path.exists(x[:-5] + '.npz') and not x.endswith('_mig.json')]
    return f[0] if len(f) == 1 else None
def run(job, cmd, top, cpus, scale, P=None):
    import core
    root = os.path.join(top, job['id']); os.makedirs(root, exist_ok=True); path = fill(['{INST}'], job, root, 1)[0]; I = core.load(path); limit = float(job['budget_s']) * scale
    env = dict(os.environ, W=W, PYTHONHASHSEED=job['seed'], CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', **{k: '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS')})
    if cmd['code'] == 'spread_cap': env['SPREAD'] = '0.02'
    for step, _ in cmd['steps']:            # a run always searches: no copy of a published placement and no rest of an interrupted run may stand in for it
        d = os.path.join(root, step)
        if os.path.isdir(d):
            if any('source' in json.load(open(f)) for f in glob.glob(d + '/*.json') if not f.endswith('_mig.json')): print('%s: the published placement copied there is replaced by this run' % job['id'], flush=True)
            shutil.rmtree(d)
    rec = dict(id=job['id'], study=job['study'], method=cmd['method'], instance=job['instance'], seed=int(job['seed']), budget=limit, cpus=cpus, steps=[]); z = cg(); t0 = clock(); best = None
    for step, argv in cmd['steps']:
        a = fill(argv, job, root, scale, P); rc = invoke(a, code_dir(cmd['code'], a[0]), env, os.path.join(root, step + '.log'), max(900, 3 * limit) + t0 - clock(), cpus)
        e = dict(step=step, argv=a, rc=rc, returned=clock() - t0); rec['steps'].append(e); d = os.path.join(root, step)
        f = result(d) if rc == 0 else None
        if f:
            x = np.load(f[:-5] + '.npz')['coo']; ok = bool(core.check(I, x)['feasible']); A = float(core.affinity(I, x)[1]); m = json.load(open(f))
            e.update(feasible=ok, A=A, verified=clock() - t0); assert abs(A - m['ratio']) < 1e-10, 'score of the method and of the check differ'
            if cmd['code'] == 'spread_cap':
                cap = np.maximum(1, np.ceil(0.02 * I.d - 1e-9)).astype(int); cell = {}
                for s, q, c in x.tolist(): cell[s, q] = cell.get((s, q), 0) + c
                e['over_cap'] = int(sum(v > cap[s] for (s, q), v in cell.items()))
            if ok: best = max(best or (0,), (A, e['verified']))
            if step == 'pack':          # the time of METIS counts against the budget of the search that starts from its placement
                m['runtime'] = m['wall']; json.dump(m, open(d + '/start.json', 'w'), indent=1); os.replace(f[:-5] + '.npz', d + '/start.npz'); os.remove(f)
        elif rc == 0 and not any('A' in q for q in rec['steps']) and not glob.glob(d + '/*.json'): e['rc'] = rc = 'no result file'
        if rc != 0: break
    dt = clock() - t0; ot = [e['A'] for e in rec['steps'] if e.get('feasible') and e['verified'] <= limit]
    rec.update(elapsed=dt, use=cg_use(z, cg(), dt), A=best[0] if best else 0., feasible=bool(best), on_time=bool(ot), A_on_time=max(ot, default=0.))
    r = os.path.join(root, 'record.json')
    with open(r + '.tmp', 'w') as f: json.dump(rec, f, indent=1)
    os.replace(r + '.tmp', r); return rec          # a run counts as done once its record is complete


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('study', 'method', 'instance', 'seed', 'cpus'): ap.add_argument('--' + k)
    ap.add_argument('--T', type=float); ap.add_argument('--P', type=int); ap.add_argument('--limit', type=int, help='stop after this many runs')
    for k in ('gate', 'list', 'dry-run'): ap.add_argument('--' + k, action='store_true')
    a = ap.parse_args(); C = json.load(open(os.path.join(HERE, 'commands.json'))); J = list(csv.DictReader(open(os.path.join(HERE, 'runs.csv'), newline='')))
    pick = lambda v, *xs: v is None or any(x in xs for x in v.split(','))
    if a.method and a.method in {c['method'] for c in C.values()}: J = [j for j in J if C[j['command']]['method'] == a.method]      # names may contain commas
    elif a.method: J = [j for j in J if pick(a.method, C[j['command']]['method'], j['command'].split('/')[1])]
    J = [j for j in J if pick(a.study, j['study']) and pick(a.instance, j['instance'], j['paper_instance']) and pick(a.seed, j['seed'])]
    if a.limit: J = J[:a.limit]
    if not J: sys.exit('no run matches; see --list')
    if a.list:
        g = {}
        for j in J: g.setdefault((j['study'], j['command'].split('/')[1], C[j['command']]['method'], j['budget_s']), {}).setdefault(j['paper_instance'], []).append(int(j['seed']))
        for (s, c, m, b), v in g.items(): print('%-14s %-34s %-32s %5s s  ' % (s, c, m, b) + ('; '.join('%s %d-%d' % (i, min(q), max(q)) for i, q in v.items()) if len(v) < 13 else '%d instances' % len(v)))
        sys.exit()
    if a.dry_run: W = os.environ.get('W', '$W')
    else:
        W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
        if not os.path.isabs(W): sys.exit('W must be an absolute path, not ' + W)
    if a.gate and (a.P or 0) > 8: sys.exit('--gate pins to eight cores; use --cpus for more')
    topo = topology() if a.gate else None; own = cpu_list(a.cpus) if a.cpus else [] if a.dry_run else sorted(os.sched_getaffinity(0))[:max(8, a.P or 0)]; warned = set()
    trial = 'trial' + ('_T%g' % a.T if a.T else '') + ('_P%d' % a.P if a.P else '') if a.T or a.P else 'runs'
    for j in J:
        c = C[j['command']]; scale = a.T / float(j['budget_s']) if a.T else 1; top = os.path.join(W, trial); root = os.path.join(top, j['id'])
        if a.dry_run:
            print('# ' + j['id'], *('\ncd %s && python %s' % (code_dir(c['code'], s[1][0]) if c['code'] == 'mexa' else os.path.join(W, 'build', c['code']), ' '.join("'%s'" % x if '{' in x or ' ' in x or x == '' else x for x in fill(s[1], j, root, scale, a.P))) for s in c['steps'])); continue
        if os.path.exists(os.path.join(root, 'record.json')):
            print('%-32s %-26s already done, A %.6f; to repeat it, delete %s' % (j['id'], c['method'], json.load(open(os.path.join(root, 'record.json')))['A'], root), flush=True); continue
        need = a.P or workers(c)
        if not a.gate and len(own) < need and need not in warned:
            warned.add(need); print('WARNING: %d workers on %d CPU%s (%s). The score will be below that of the paper; give it %d free cores, or use --P %d.' % (need, len(own), 's' * (len(own) > 1), ','.join(map(str, own)), need, len(own)), flush=True)
        for k in range(3):
            r = run(j, c, top, gate(topo) if a.gate else own, scale, a.P)
            if not a.gate or r['use']['throttle'] <= .05 or k == 2: break
            shutil.rmtree(root)
        print('%-32s %-26s A %.6f%s  paper %s%s  %.1f s%s' % (j['id'], c['method'], r['A'], '' if r['feasible'] else ' (no feasible placement)', '%.6f' % float(j['A']) if j['A'] else j['feasible'], ' (%s s on %d core%s)' % (j['budget_s'], workers(c), 's' * (workers(c) > 1)) if trial != 'runs' else '', r['elapsed'], '' if all(e['rc'] == 0 for e in r['steps']) else '  STEP FAILED, see the logs'), flush=True)
