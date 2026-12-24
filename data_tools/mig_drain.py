"""Drain of the re-placement study: a share of the machines leaves the cluster and nothing replaces it; its containers go to the retained machines.
The drained machines are drawn with numpy default_rng([base seed, 2]); everything else follows mig_make.py.
usage: python mig_drain.py BASE SHARE   (after mig_start.py; the paper uses BASE M2, F21_1, H22_1 and SHARE 0.02)"""
import os, sys, json, time
import numpy as np
W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
import core, mig_common as MC

def occ(d, req, cap): return (d[:, None] * req).sum(0) / cap.sum(0)

def make(base, seed, share):
    src, resp = MC.BASES[base]; name = MC.inst_name(base, "P3", seed); P = MC.paths(name)
    js = json.load(open(src)); I = core.load(src)
    assert all(s["CompatibleMachines"] == "*" for s in js["ServiceList"])
    cur = np.load(resp % seed + ".npz")["coo"]; assert core.check(I, cur)["feasible"]
    r_cur = core.affinity(I, cur)[1]
    nd = max(1, int(round(share * I.M)))
    drained = sorted(int(m) for m in np.random.default_rng([seed, 2]).choice(I.M, size=nd, replace=False)); ds = set(drained)
    keep = [m for m in range(I.M) if m not in ds]; nidx = {m: i for i, m in enumerate(keep)}
    x0 = np.array([(s, nidx[m], c) for s, m, c in cur if int(m) in nidx], dtype=np.int64)
    x0 = x0[np.lexsort((x0[:, 1], x0[:, 0]))]
    ml = [dict(MachineIP=js["MachineList"][m]["MachineIP"], TotalCPU=js["MachineList"][m]["TotalCPU"],
               TotalMem=js["MachineList"][m]["TotalMem"], InitialDeployingContainers=[]) for m in keep]
    nxt = [0] * I.S
    for s, m, c in x0.tolist():
        ml[m]["InitialDeployingContainers"].extend(js["ServiceList"][s]["ContainerList"][nxt[s]:nxt[s] + c]); nxt[s] += c
    os.makedirs(MC.DATA, exist_ok=True)
    with open(P["json"] + ".tmp", "w") as f: json.dump(dict(ServiceList=js["ServiceList"], MachineList=ml, TrafficList=js["TrafficList"]), f)
    os.replace(P["json"] + ".tmp", P["json"]); np.savez_compressed(P["x0"], coo=x0)
    I2 = core.load(P["json"]); assert I2.S == I.S and I2.M == I.M - nd and np.array_equal(I2.x0, x0)
    st = dict(base=base, pert="P3", seed=seed, name=name, share=share, S=I.S, M_old=I.M, M_new=I2.M, N_old=int(I.d.sum()), N_new=int(I2.d.sum()),
              A_cur_orig=r_cur, occ_before=occ(I.d, I.req, I.cap).tolist(), occ_after=occ(I2.d, I2.req, I2.cap).tolist(), machines_drained=nd,
              drained=drained, unplaced=len(MC.unplaced_list(I2, x0)), A_x0_partial=core.affinity(I2, x0)[1], cbar=MC.cbar(I2), total_traffic=I2.total)
    try:
        rep, dt, ej = MC.do_repair(I2, x0, seed); chk = core.check(I2, rep); rr = core.affinity(I2, rep)[1]
        st.update(repair_ok=True, repair_time=dt, repair_moved=ej, repair_A=rr, repair_feasible=chk["feasible"], repair_check=chk)
        np.savez_compressed(P["rep"], coo=rep)
        json.dump(dict(runtime=0.0, repair_runtime=dt, method="repair", inst=name, ratio=rr, moved=ej), open(P["repj"], "w"), indent=1)
    except Exception as e: st.update(repair_ok=False, repair_error=repr(e)[:300])
    json.dump(st, open(P["meta"], "w"), indent=1, default=float); return st

b, sh = sys.argv[1], float(sys.argv[2])
for s in range(300, 305):
    t = time.time(); st = make(b, s, sh)
    print("%s share %.1f%% drained %d displaced %d (%.2f%%) CPU %.4f->%.4f mem %.4f->%.4f | repair ok=%s feasible=%s ejected=%s A %.4f -> %s in %s s | %.0fs %s" % (
        st["name"], 100 * sh, st["machines_drained"], st["unplaced"], 100 * st["unplaced"] / st["N_new"], st["occ_before"][0], st["occ_after"][0],
        st["occ_before"][1], st["occ_after"][1], st["repair_ok"], st.get("repair_feasible"), st.get("repair_moved"), st["A_cur_orig"],
        "%.4f" % st["repair_A"] if st["repair_ok"] else "-", "%.2f" % st["repair_time"] if st["repair_ok"] else "-", time.time() - t, st.get("repair_error", "")), flush=True)
