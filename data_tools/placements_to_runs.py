"""Puts the 60 placements of the main runs of MEXA (placements/, seeds 300-304) where experiments/run_study.py would have written them, so that the
re-placement instances (mig_start.py, mig_drain.py), the router scores and the target statistics can be made without running the searches.
Each copy has a JSON file that names its source and no record.json. run_study.py does not take a copy for a run: it removes it and searches.
Runs that you have made yourself are left alone; copies that are missing are put back. usage: python placements_to_runs.py"""
import csv, json, os, shutil, sys
W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'placements'); n = 0
for r in csv.DictReader(open(P + '/scores.csv', newline='')):
    i, s = r['instance'], r['seed']; d = '%s/runs/V_%s_traffic_%s' % (W, i, s); f = '%s/solve/%s_hyb_greedy_T60_P8_s%s' % (d, i, s)
    if os.path.exists(d + '/record.json') or os.path.exists(f + '.json'): continue
    os.makedirs(d + '/solve', exist_ok=True); shutil.copyfile(P + '/' + r['file'], f + '.npz')
    json.dump(dict(inst=i, seed=int(s), ratio=float(r['A']), source='placements/' + r['file']), open(f + '.json', 'w')); n += 1
print(n, 'placements copied to', W + '/runs')
