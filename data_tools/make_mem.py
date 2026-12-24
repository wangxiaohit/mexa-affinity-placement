"""Relaxed memory: scale every machine TotalMem so that memory
occupancy becomes the target (CPU unchanged). usage: python make_mem.py --src X.json --out Y.json --target 0.41"""
import argparse, json, hashlib
from make_occ import occ
ap = argparse.ArgumentParser(); ap.add_argument("--src"); ap.add_argument("--out"); ap.add_argument("--target", type=float, default=0.41)
a = ap.parse_args(); js = json.load(open(a.src)); c0, m0 = occ(js); f = m0 / a.target
for m in js["MachineList"]: m["TotalMem"] = float(m["TotalMem"]) * f
json.dump(js, open(a.out, "w")); print(a.out, "factor %.4f" % f, [round(x, 4) for x in occ(js)], hashlib.sha256(open(a.out, "rb").read()).hexdigest())
