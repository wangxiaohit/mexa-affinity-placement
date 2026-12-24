"""run.py wrapper for re-placement with Phase 1 only (miginc, not in the paper) and LNS (miglns): registers mig_inc as run.py method 'miginc' (sys.modules['m_miginc']), runs
run.main with the given arguments unchanged, then writes <result>_mig.json with mig_score.
usage: python mig_run.py <run.py arguments> --method miginc --opts '{"x0": ".../<name>_x0.npz", "mu": 1}' ...
"""
import os, sys, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mig_inc
sys.modules['m_miginc'] = mig_inc
import mig_lns
sys.modules['m_miglns'] = mig_lns
import run
import mig_score


def result_path(argv):
    """Same file name as run.main builds."""
    ap = argparse.ArgumentParser()
    for k in ('--inst', '--method', '--start', '--tag', '--out'):
        ap.add_argument(k, default='')
    ap.add_argument('--T', type=float)
    ap.add_argument('--P', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    a, _ = ap.parse_known_args(argv)
    start = a.start or 'greedy'
    method = a.method or 'lns'
    name = '%s_%s_%s_T%d_P%d_s%d%s' % (os.path.basename(a.inst).replace('.json', ''), method, start.split(':')[0],
                                        a.T, a.P, a.seed, ('_' + a.tag) if a.tag else '')
    return os.path.join(a.out, name + '.json')


if __name__ == '__main__':
    argv = sys.argv[1:]
    run.main(argv)
    mig_score.score(result_path(argv))
