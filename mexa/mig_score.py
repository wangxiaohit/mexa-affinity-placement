"""Post-processor of the incremental re-placement experiment: score one result (run.py or run_rasa.py output) on its
perturbed instance against x0 and write <result>_mig.json next to it.

Fields: run.py's (inst, method, T, P, seed, ratio, feasible, wall, cg_throttled_usec) + moved, moved_frac, mu,
perturb, base_seed, base_inst, label (repair | inc_mu<mu> | scratch | rasa), A_cur_orig (A of the current placement
on the unperturbed instance), src. The placement is re-read from the result's .npz and rescored with core.
A RASA run that failed (only <name>_FAILED.json exists) gives failed=True.
usage: python mig_score.py RESULT.json [RESULT.json ...]
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
import mig_common as MC


def label_of(meta):
    m = meta.get('method')
    if m == 'miginc':
        return 'inc_mu%g' % float(meta['opts']['mu'])
    if m == 'miglns':
        return 'lns%d_mu%g' % (int(meta['k']), float(meta['opts']['mu']))
    if m == 'hyb':
        return 'scratch'
    if m in ('rasa', 'pop'):
        return m
    if m == 'repair':
        return 'repair'
    return str(m)


def score(res_json):
    out = res_json[:-5] + '_mig.json'
    if not os.path.exists(res_json):
        fj = res_json[:-5] + '_FAILED.json'
        if not os.path.exists(fj):
            raise FileNotFoundError(res_json)
        meta = json.load(open(fj))
        base, pert, bs = MC.parse_name(meta['inst'])
        rec = dict(inst=meta['inst'], method=meta.get('method'), label=label_of(meta), T=meta.get('T'),
                   P=meta.get('threads'), seed=meta.get('seed'), ratio=None, feasible=None, wall=None,
                   cg_throttled_usec=meta.get('cg_throttled_usec'), moved=None, moved_frac=None, mu=None,
                   perturb=pert, base_seed=bs, base_inst=base, failed=True, src=fj)
    else:
        meta = json.load(open(res_json))
        name = meta['inst']
        base, pert, bs = MC.parse_name(name)
        I = core.load(MC.paths(name)['json'])
        x0 = MC.load_x0(name)
        coo = np.load(res_json[:-5] + '.npz')['coo']
        aff, ratio = core.affinity(I, coo)
        chk = core.check(I, coo)
        mv = MC.moved(coo, x0)
        mmeta = json.load(open(MC.paths(name)['meta']))
        opts = meta.get('opts') or {}
        rec = dict(inst=name, method=meta.get('method'), label=label_of(meta), T=meta.get('T'),
                   P=meta.get('P', meta.get('threads')), seed=meta.get('seed'), ratio=ratio, feasible=chk,
                   wall=meta.get('wall'), cg_throttled_usec=meta.get('cg_throttled_usec'), moved=mv,
                   moved_frac=mv / float(I.d.sum()), mu=opts.get('mu'), perturb=pert, base_seed=bs, base_inst=base,
                   failed=False, A_cur_orig=mmeta['A_cur_orig'], N=int(I.d.sum()), src=res_json)
        if meta.get('method') in ('miginc', 'miglns'):
            mg = (meta.get('extra') or {}).get('mig') or {}
            rec.update(pen=mg.get('pen'), cbar=mg.get('cbar'), F_exact=mg.get('F_exact'),
                       track_err_rel=mg.get('track_err_rel'), start_moved=mg.get('start_moved'))
        if meta.get('method') in ('rasa', 'pop'):
            rec.update(over_budget=meta.get('over_budget'), wall_proc=meta.get('wall_proc'))
    with open(out + '.tmp', 'w') as f:
        json.dump(rec, f, indent=1, default=float)
    os.replace(out + '.tmp', out)
    print(json.dumps({k: rec[k] for k in ('inst', 'label', 'seed', 'ratio', 'moved', 'moved_frac', 'wall')},
                     default=float), 'feasible', (rec['feasible'] or {}).get('feasible'))
    return rec


if __name__ == '__main__':
    for p in sys.argv[1:]:
        score(p)
