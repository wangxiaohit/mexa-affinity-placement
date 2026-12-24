"""Child-process entry for the end-to-end comparison (used for BOTH the original and
our pipeline). Identical to ours_driver.py (rasa branch) except that it adds logging only:
it wraps the repo's names `algorithm_selection_and_apply` (in the controller) and `get_method` (in
algorithm_selection) to print the partition (sha1 of cut_sets) and, per sub-problem that reaches the GCN,
a sha1 of its input edges and the selected label. The repo is taken from the cwd (REPO/source_code), as set
by run_rasa.py.

usage: python rasa_check_driver.py rasa INPUT.json SCHEDULE_OUT.json T SEED THREADS
"""
import os, sys, random, hashlib, json
import numpy as np

REPO = os.path.dirname(os.path.abspath(os.getcwd()))
sys.path.insert(0, REPO)

alg, inp, outp, T, seed, threads = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
assert alg == 'rasa'
random.seed(seed)
np.random.seed(seed)

import gurobipy as gp
gp.setParam("Threads", threads)
gp.setParam("Seed", seed)

import source_code.OurSol_workflow_controller as ctl
import source_code.algorithm_selection.algorithm_selection as asel
print('[check] repo', REPO, 'numpy', np.__version__, 'python', sys.version.split()[0], flush=True)

_orig_apply = ctl.algorithm_selection_and_apply
_orig_get_method = asel.get_method


def apply_logged(p, u_r, q, d, d_r, s_type, cut_sets, max_cut_num, *a, **k):
    cs = np.asarray(cut_sets, dtype=np.int64)
    print('[check] partition max_cut_num=%d cut_sets_sha1=%s' % (max_cut_num, hashlib.sha1(cs.tobytes()).hexdigest()),
          flush=True)
    return _orig_apply(p, u_r, q, d, d_r, s_type, cut_sets, max_cut_num, *a, **k)


def get_method_logged(cut_p, d_r, d):
    lab = _orig_get_method(cut_p, d_r, d)
    h = hashlib.sha1(json.dumps([[int(a), int(b), float(v)] for (a, b), v in cut_p.items()]).encode()).hexdigest()
    print('[check] select n_edges=%d edges_sha1=%s -> %s' % (len(cut_p), h, lab), flush=True)
    return lab


ctl.algorithm_selection_and_apply = apply_logged
asel.get_method = get_method_logged
ctl.OurSol_workflow_controller(inp, outp, max_time=T, method_in=None, print_flag="1")
