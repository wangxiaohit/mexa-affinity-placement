"""Step 1: dump the exact GCN-selection inputs RASA builds for every sub-problem.

Replays the repo controller up to the selection step (seed random/numpy like ours_driver.py, read the
instance with the repo reader, run the repo data splitting, build each sub-problem with
get_new_service_mat_by_cut) and writes, per sub-problem, the arguments the repo passes to
get_method(cut_p, d_r, d) (cut_p in insertion order; global d_r and d, exactly as the repo passes them).
No Gurobi model is created.

usage: python rasa_check_dump.py REPO INSTANCE.json SEED OUT.json
"""
import sys, os, json, random, hashlib
import numpy as np

repo, inst, seed, outp = sys.argv[1], os.path.abspath(sys.argv[2]), int(sys.argv[3]), os.path.abspath(sys.argv[4])
sys.path.insert(0, repo)
os.chdir(os.path.join(repo, 'source_code'))
random.seed(seed)
np.random.seed(seed)

from source_code.utility.preprocess_data import read_from_json_stream
from source_code.data_splitting.data_splitting import data_splitting_workflow
from source_code.utility.creates_and_combines import get_new_service_mat_by_cut

with open(inst, 'r', encoding='utf-8') as fp:
    js = json.load(fp)
(x_old, p, d, d_r, s_type, s_full, u_r_type, u_r_full, q, s_i2n, s_n2i, service_node_level_list, m_i2ip,
 mt_i2mi, mi2mt, mt2nl, anti_affinity_list, global_traffic, s2c, c_i2n) = read_from_json_stream(js)

cut_sets, max_cut_num = data_splitting_workflow(p, len(d), d, service_node_level_list)
ff_filter = 0.02  # repo default of algorithm_selection_and_apply
cuts = []
for cut_id in range(max_cut_num - 1):
    cut_p, cut_d, cut_d_r, cut_s_type, cut_nl, cut_anti, c2o, o2c = get_new_service_mat_by_cut(
        cut_sets, cut_id, p, d, d_r, s_type, service_node_level_list, anti_affinity_list)
    edges = [[int(k[0]), int(k[1]), float(v)] for k, v in cut_p.items()]
    cuts.append(dict(cut_id=cut_id, n_services=int(len(cut_d)), n_edges=len(edges),
                     aff_share=float(sum(cut_p.values()) / sum(p.values())) if p else 0.0,
                     passes_ff=bool(sum(cut_p.values()) >= ff_filter * global_traffic),
                     edges=edges))
cs = np.asarray(cut_sets, dtype=np.int64)
out = dict(instance=os.path.basename(inst), seed=seed, n_services=int(len(d)), max_cut_num=int(max_cut_num),
           cut_sets_sha1=hashlib.sha1(cs.tobytes()).hexdigest(),
           d_r=np.asarray(d_r, dtype=float).tolist(), d=[int(x) for x in d], cuts=cuts)
with open(outp, 'w') as f:
    json.dump(out, f)
print('dumped', outp, 'max_cut_num', max_cut_num, 'cuts', len(cuts), 'pass_ff', sum(c['passes_ff'] for c in cuts),
      'cut_sets_sha1', out['cut_sets_sha1'])
