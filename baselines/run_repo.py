"""Run a published baseline from the RASA repo copy (ApplSci19, K8s+), time it, rescore with core.

usage: python run_repo.py --alg applsci19|k8splus --inst PATH --out DIR [--seed 0]
Also: python run_repo.py --rescore_repo_outputs --out DIR   (rescore files shipped in repo/output)
"""
import argparse, os, sys, json, time, subprocess, random, re
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core

W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
REPO = next(p for p in (os.path.join(W, 'data', 'rasa_repo'),) if os.path.isdir(p))
CTRL = {'applsci19': ('baselines/ApplSci19', 'ApplSci19_workflow_controller.py'),
        'k8splus': ('baselines/K8s_plus', 'K8s_plus_workflow_controller.py')}


def run_alg(alg, inst, out, seed):
    os.makedirs(out, exist_ok=True)
    I = core.load(inst)
    name = '%s_%s_s%d' % (I.name, alg, seed)
    if os.path.exists(os.path.join(out, name + '.json')):
        print('already done, nothing was run: %s exists. To run again, delete it or choose another --out.' % os.path.join(out, name + '.json')); return
    d, f = CTRL[alg]
    sched = os.path.join(out, name + '_schedule.json')
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    code = ('import random, numpy, sys, runpy; random.seed(%d); numpy.random.seed(%d); '
            'sys.argv=[%r, %r, %r, "1"]; runpy.run_path(%r, run_name="__main__")'
            % (seed, seed, f, os.path.abspath(inst), sched, f))
    t0 = time.time()
    p = subprocess.run([sys.executable, '-c', code], cwd=os.path.join(REPO, d), env=env,
                       capture_output=True, text=True)
    wall = time.time() - t0
    with open(os.path.join(out, name + '.log'), 'w') as fh:
        fh.write(p.stdout[-20000:] + '\n--- stderr ---\n' + p.stderr[-20000:])
    if p.returncode != 0:
        print('FAILED', p.stderr[-2000:]); return
    m = re.findall(r'After the optimization: The gained affinity = ([0-9.]+)%', p.stdout)
    repo_ratio = float(m[-1]) / 100 if m else None
    coo = core.schedule_to_coo(I, json.load(open(sched)))
    aff, ratio = core.affinity(I, coo)
    chk = core.check(I, coo)
    meta = dict(inst=I.name, alg=alg, seed=seed, runtime=wall, ratio=ratio, repo_ratio=repo_ratio,
                feasible=chk, loadavg=os.getloadavg())
    np.savez_compressed(os.path.join(out, name + '.npz'), coo=coo)
    json.dump(meta, open(os.path.join(out, name + '.json'), 'w'), indent=1)
    os.remove(sched)
    print(json.dumps(meta))


def rescore_repo(out):
    os.makedirs(out, exist_ok=True)
    insts = {k: core.load(os.path.join(REPO, 'dataset', k + '.json')) for k in ['M1', 'M2', 'M3', 'M4']}
    res = []
    for fn in sorted(os.listdir(os.path.join(REPO, 'output'))):
        sch = json.load(open(os.path.join(REPO, 'output', fn)))
        conts = set(c for v in sch.values() for c in v)
        for k, I in insts.items():
            names = set(c for l in I.cont_names for c in l)
            if conts == names and set(sch.keys()) <= set(I.ips):
                coo = core.schedule_to_coo(I, sch)
                aff, ratio = core.affinity(I, coo)
                chk = core.check(I, coo)
                res.append(dict(file=fn, inst=k, ratio=ratio, feasible=chk['feasible'], min_free=chk['min_free']))
                np.savez_compressed(os.path.join(out, 'repoout_%s_%s.npz' % (k, fn.replace('.json', ''))), coo=coo)
        if not any(r['file'] == fn for r in res):
            res.append(dict(file=fn, inst=None))
    json.dump(res, open(os.path.join(out, 'repo_outputs_rescored.json'), 'w'), indent=1)
    for r in res:
        print(r)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--alg'); ap.add_argument('--inst'); ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rescore_repo_outputs', action='store_true')
    a = ap.parse_args()
    if a.rescore_repo_outputs:
        rescore_repo(a.out)
    else:
        run_alg(a.alg, a.inst, a.out, a.seed)
