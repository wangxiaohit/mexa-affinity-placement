"""Step 2: score every dumped sub-problem with one GCN implementation.

  orig: the unmodified repository (in an environment with PyTorch and DGL). Logits are computed with the repo's own
        GCNClassifier / generate_graph / dgl.add_self_loop exactly as in classifier.get_method, and the label
        is also taken from an unmodified call of the repo's get_method itself.
  ours: our NumPy version (classifier.get_method of the patched copy). Logits are read from the
        line it prints, label from its return value.

usage: python rasa_check_score.py orig|ours REPO OUT.json DUMP.json [DUMP.json ...]
"""
import sys, os, json, io, re, contextlib
import numpy as np

mode, repo, outp, dumps = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3]), sys.argv[4:]
dumps = [os.path.abspath(x) for x in dumps]
sys.path.insert(0, repo)
os.chdir(os.path.join(repo, 'source_code'))  # the repo's get_method loads the model relative to this cwd
from source_code.algorithm_selection.gcn.classifier import get_method

if mode == 'orig':
    import torch, dgl
    from source_code.algorithm_selection.gcn.model import GCNClassifier
    from source_code.algorithm_selection.gcn.graph_process import generate_graph
    model = GCNClassifier(3, 256, 2)
    model.load_state_dict(torch.load('algorithm_selection/gcn/trained_model'))
    model.eval()

    def score(cut_p, d_r, d):
        edge_key_list = list(cut_p.keys())
        feature = [np.append(d_r[i], d[i]).tolist() for i in range(len(d))]
        g = dgl.add_self_loop(generate_graph(edge_key_list, feature, cut_p))
        with torch.no_grad():
            logits = model(g)
        lab_here = int(torch.max(torch.softmax(logits, 1), 1)[1].view(-1).numpy().tolist()[0])
        lab = get_method(cut_p, d_r, d)  # unmodified repo function
        assert lab == ('cg' if lab_here == 1 else 'mip')
        return logits.numpy()[0].astype(float).tolist(), lab
    versions = dict(torch=torch.__version__, dgl=dgl.__version__)
else:
    RE = re.compile(r'logits=\[\[([^\]]*)\]\] -> (cg|mip)')

    def score(cut_p, d_r, d):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lab = get_method(cut_p, d_r, d)
        m = RE.search(buf.getvalue())
        assert m and m.group(2) == lab
        return [float(x) for x in m.group(1).split(',')], lab
    versions = {}
versions.update(numpy=np.__version__, python=sys.version.split()[0])

res = []
for dp in dumps:
    D = json.load(open(dp))
    d_r = np.array(D['d_r'], dtype=float)
    d = np.array(D['d'], dtype=int)
    for c in D['cuts']:
        r = dict(instance=D['instance'], seed=D['seed'], cut_id=c['cut_id'], n_services=c['n_services'],
                 n_edges=c['n_edges'], passes_ff=c['passes_ff'])
        if c['n_edges'] == 0:
            r.update(logits=None, label=None, note='no edges (repo would fail in generate_graph; FF-filtered)')
        else:
            cut_p = {(e[0], e[1]): e[2] for e in c['edges']}
            r['logits'], r['label'] = score(cut_p, d_r, d)
        res.append(r)
json.dump(dict(mode=mode, versions=versions, results=res), open(outp, 'w'))
print(mode, versions, 'scored', sum(r['label'] is not None for r in res), 'of', len(res))
