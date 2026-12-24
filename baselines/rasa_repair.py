"""RASA + repair on A21-1 to A21-3 and A22-1 to A22-3: RASA's saved 60-s placements of seeds 300-304, completed by the ejection repair of MEXA's greedy
start (greedy.repair, seed = run seed). A repair that does not finish within 200,000 steps starts again from RASA's
placement with 2,000,000. Reads the RASA placements that experiments/run_study.py --study equal --method RASA writes to $W/runs;
writes $W/results/rasa_repair/<inst>_rasa_repair_s<seed>.json. usage: python rasa_repair.py
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core
from greedy import repair

W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
R = W + "/results"
os.makedirs(R + "/rasa_repair", exist_ok=True)
paths = {"F21_%d" % k: W + "/data/instances/F21_%d.json" % k for k in (1, 2, 3)}
paths.update({"H22_%d" % k: W + "/data/instances/H22_%d.json" % k for k in (1, 2, 3)})
for inst, p in paths.items():
    I = core.load(p)
    for s in range(300, 305):
        f = "%s/runs/eq_%s_rasa_%d/solve/%s_rasa_T60_s%d.npz" % (W, inst, s, inst, s)
        jf = "%s/rasa_repair/%s_rasa_repair_s%d.json" % (R, inst, s)
        out = dict(inst=inst, seed=s)
        if os.path.exists(jf) and "--redo" not in sys.argv:
            continue
        if not os.path.exists(f):
            out.update(missing=True)
            json.dump(out, open(jf, "w"))
            print(inst, s, "missing", flush=True)
            continue
        coo = np.load(f)["coo"]
        st = core.State(I, coo)
        placed = np.zeros(I.S, dtype=np.int64)
        for a, m, c in coo:
            placed[int(a)] += int(c)
        pend = [a for a in range(I.S) for _ in range(int(I.d[a] - placed[a]))]
        raw = core.affinity(I, coo)[1]
        # same bound as the MEXA greedy (max_iter 200000); if it does not finish, record that and retry with 10x
        t0 = time.time(); fails = []
        for mi in (200000, 2000000):
            st = core.State(I, coo)
            try:
                repair(I, st, list(pend), s, max_iter=mi)
                break
            except RuntimeError:
                fails.append(dict(max_iter=mi, sec=time.time() - t0))
        else:
            out.update(missing=False, raw_ratio=raw, unplaced=len(pend), unplaced_frac=len(pend) / float(I.d.sum()),
                       repair_failed=fails, ratio=0.0, feasible=dict(feasible=False))
            json.dump(out, open(jf, "w"), default=float)
            print(inst, s, "repair did not finish", fails, flush=True)
            continue
        out["repair_max_iter"] = mi; out["repair_fail_first"] = fails
        tr = time.time() - t0
        c2 = st.coo()
        chk = core.check(I, c2)
        r2 = core.affinity(I, c2)[1]
        out.update(missing=False, raw_ratio=raw, unplaced=len(pend), unplaced_frac=len(pend) / float(I.d.sum()),
                   repair_sec=tr, ratio=r2, feasible=chk)
        json.dump(out, open(jf, "w"), default=float)
        print(inst, s, "raw %.4f unplaced %d -> repaired %.4f feasible %s (%.1fs)" % (raw, len(pend), r2, chk["feasible"], tr), flush=True)
