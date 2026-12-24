"""Table of the end-to-end runs (orig vs ours) from run_rasa.py outputs + logs.

usage: python rasa_check_e2e_summ.py E2E_DIR   (expects E2E_DIR/orig and E2E_DIR/ours)
"""
import sys, os, json, re, glob

E = sys.argv[1]
print('| instance | rep | path | ratio (core.py) | repo ratio | feasible | runtime s (budget clock) | over budget | '
      'partition sha1 | GCN selections | per-sub-problem gained/total affinity % | pricing no-sol |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for f in sorted(glob.glob(os.path.join(E, '*', '*_rasa_T60_s20_r*.json'))):
    if f.endswith('_FAILED.json'):
        continue
    path = os.path.basename(os.path.dirname(f))
    m = json.load(open(f))
    log = open(f[:-5] + '.log', errors='replace').read()
    part = re.findall(r'\[check\] partition max_cut_num=(\d+) cut_sets_sha1=(\w+)', log)
    sel = re.findall(r'\[check\] select n_edges=(\d+) edges_sha1=(\w+) -> (cg|mip)', log)
    sub = re.findall(r'gained affinity: ([0-9.]+)% / ([0-9.]+)%', log)
    rep = re.search(r'_(r\d+)\.json$', f).group(1)
    print('| %s | %s | %s | %.5f | %.5f | %s | %.1f | %s | %s | %s | %s | %d |' % (
        m['inst'], rep, path, m['ratio'], m['repo_ratio'], m['feasible']['feasible'], m['runtime'], m['over_budget'],
        (part[0][1][:10] + ' (%s cuts)' % part[0][0]) if part else '-',
        ' '.join('%s[%s]' % (s[2], s[1][:6]) for s in sel), ' '.join('%s/%s' % s for s in sub),
        log.count('[ours] pricing: no feasible solution')))
for f in sorted(glob.glob(os.path.join(E, '*', '*_FAILED.json'))):
    m = json.load(open(f))
    print('FAILED', f, m.get('returncode'), m.get('error_tail', '')[-800:])
