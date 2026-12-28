"""Recomputes the result tables of the paper and the supplement from the per-run scores in scores/ and compares each row with the
printed tables in paper_tables.txt. Needs Python 3 and SciPy. Exit code 0: all rows agree. usage: python check_tables.py"""
from pathlib import Path
from statistics import mean, stdev
from math import ceil, floor, sqrt
import csv, re, sys
from scipy import stats
T = Path(__file__).resolve().parent; D = T / "scores"
def read(n):
    with (D / n).open(encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))

# ---- statistics
def paired(x, y):
    """lead of the means in %, half-width of its 95% interval from the paired runs, p of the paired t-test"""
    n = len(x); g = mean(x) / mean(y); d = [a - b for a, b in zip(x, y)]
    return 100 * (g - 1), 100 * stats.t.ppf(.975, n - 1) * stdev([a - g * b for a, b in zip(x, y)]) / sqrt(n) / mean(y), 2 * stats.t.sf(abs(mean(d)) * sqrt(n) / stdev(d), n - 1)
def welch(x, y):
    """the same for unpaired runs: delta-method interval and Welch's t-test"""
    X, Y = mean(x), mean(y); g = X / Y; u, w = stdev(x) ** 2 / len(x), g * g * stdev(y) ** 2 / len(y)
    df = (u + w) ** 2 / (u * u / (len(x) - 1) + w * w / (len(y) - 1)); return 100 * (g - 1), 100 * stats.t.ppf(.975, df) * sqrt(u + w) / Y, stats.ttest_ind(x, y, equal_var=False).pvalue
def points(x, y):
    """paired difference in points of A, half-width, p"""
    d = [100 * (a - b) for a, b in zip(x, y)]; n = len(d); s = stdev(d) / sqrt(n); return mean(d), stats.t.ppf(.975, n - 1) * s, 2 * stats.t.sf(abs(mean(d)) / s, n - 1)
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); a = [0] * len(ps); m = 0
    for k, i in enumerate(o): m = max(m, min(1, (len(ps) - k) * ps[i])); a[i] = m
    return a

# ---- comparison with the printed tables; signs, thin spaces and math delimiters are ignored
def norm(s):
    s = s.replace("$-$", "-").replace("\\pm", "±").replace("\\dagger", "†").replace("\\le", "≤").replace("\\phantom{M2}", "").replace("\\phantom{M4}", "").replace("\\phantom{M1}", "").replace("\\phantom{M3}", "")
    return re.sub(r"\\,|\\to|[${}^\s]", lambda m: ">" if m[0] == "\\to" else "", s)
SRC = {}; NUM = {}
for part in re.split(r"^== ", (T / "paper_tables.txt").read_text(encoding="utf-8"), flags=re.M)[1:]:
    head, body = part.split("\n", 1); kind, key = re.match(r"(Text|Table S?\d+) \((.*)\)", head).groups(); SRC.setdefault(key, []).append(norm(body)); NUM.setdefault(key, kind)
bad = []; count = {}
def need(table, row):
    count[table] = count.get(table, 0) + 1
    if not any(norm(row) in t for t in SRC[table]): bad.append((NUM[table], table, row))
z = lambda x, k=4: ("%.*f" % (k, x)).lstrip("0") if x < 1 else "%.*f" % (k, x)
def s(x, k=1):
    a = "%+.*f" % (k, x); return a[1:] if float(a) == 0 else a
def neg(x, k=1):
    a = "%.*f" % (k, x); return a
def p3(p): return "<.001" if p < .001 else z(p, 3)

MAIN = read("main-runs.csv"); BASE = read("baseline-runs.csv"); OTH = read("other-runs.csv")
ALL = list(dict.fromkeys(r["instance"] for r in MAIN)); RICH = ALL[:6]
def M(i, m, c="A_final"): return [float(r[c]) for r in MAIN if r["instance"] == i and r["method"] == m]
def B(i, m, seeds=None): return [float(r["A"]) for r in BASE if r["instance"] == i and r["method"] == m and r["A"] and (seeds is None or int(r["seed"]) in seeds)]
def O(st, i, m, T=None, seeds=None): return [float(r["A"]) for r in OTH if r["study"] == st and r["instance"] == i and r["method"] == m and r["A"] and (T is None or int(float(r["budget_s"])) == T) and (seeds is None or int(r["seed"]) in seeds)]
PAIR = ("METIS+LNS", "LNS")

def equal():
    other = [m for m in dict.fromkeys(r["method"] for r in BASE)]; W = {}
    tab = {m: {i: M(i, m) for i in ALL} for m in ("MEXA",) + PAIR}; tab.update({m: {i: B(i, m) for i in ALL} for m in other})
    st = {(r["instance"], r["method"]): r["feasible"] for r in BASE}; best = {i: max(tab, key=lambda m: mean(tab[m][i]) if tab[m][i] else -1) for i in ALL}
    for m in tab:
        c = []
        for i in ALL:
            v = tab[m][i]
            c.append("err." if not v else "inf." if max(v) == 0 else "\\textbf{%s}" % z(mean(v)) if best[i] == m else z(mean(v)))
        need("equal", "&" + "&".join(c) + "\\\\")
    strong = {i: max((m for m in tab if m != "MEXA"), key=lambda m: mean(tab[m][i]) if tab[m][i] else -1) for i in ALL}; assert set(strong.values()) == set(PAIR)
    l = {i: paired(tab["MEXA"][i], tab[strong[i]][i]) for i in ALL}; dg = lambda i: "†" if strong[i] == "LNS" else ""
    # p: Holm over the twelve instances within the comparison with METIS+LNS and within that with LNS
    ho = {m: dict(zip(ALL, holm([paired(tab["MEXA"][i], tab[m][i])[2] for i in ALL]))) for m in PAIR}
    need("equal", "lead, \\% &" + "&".join(s(l[i][0]) + dg(i) for i in ALL) + "\\\\")
    need("equal", "$p$ &" + "&".join(p3(ho[strong[i]][i]) + dg(i) for i in ALL) + "\\\\")
    for i in ALL: need("equal", "[%.1f, " % (l[i][0] - l[i][1]))
    print("Table equal: lowest run of MEXA against the highest run of any other method")
    for i in ALL:
        hi = {m: max(v[i]) for m, v in tab.items() if m != "MEXA" and v[i]}; k = max(hi, key=hi.get); print("  %-9s %.4f %.4f %-10s %s" % (i, min(tab["MEXA"][i]), hi[k], k, "above" if min(tab["MEXA"][i]) > hi[k] else "-"))
        if i in RICH: assert min(tab["MEXA"][i]) > hi[k]
    pub = ["RASA", "Ma et al.", "Lv et al.", "POP", "Hu et al.", "K8s+"]; sm = min((100 * (mean(tab["MEXA"][i]) / mean(tab[m][i]) - 1), i, m) for i in ALL for m in pub if tab[m][i] and mean(tab[m][i]) > 0); print("  smallest lead over a published method: %.2f%% on %s over %s" % sm)
    for i in RICH: print("  %-9s leads: RASA %s, Ma et al. %.1f%%, traffic lost %.1f%% less than METIS+LNS" % (i, "%.1f%%" % (100 * (mean(tab["MEXA"][i]) / mean(tab["RASA"][i]) - 1)) if mean(tab["RASA"][i]) else "inf.", 100 * (mean(tab["MEXA"][i]) / mean(tab["Ma et al."][i]) - 1), 100 * (mean(tab["MEXA"][i]) - mean(tab["METIS+LNS"][i])) / (1 - mean(tab["METIS+LNS"][i]))))

def vdetail():
    q = {m: [points(M(i, "MEXA"), M(i, m)) for i in ALL] for m in ("MEXA, lost-traffic draw", "LNS")}; h = {m: holm([a[2] for a in v]) for m, v in q.items()}
    pp = lambda p: "<.001" if p < .001 else z(p, 3)
    for k, i in enumerate(ALL):
        c = []
        for m in q: d, w, p = q[m][k]; c += ["%+.2f\\,[%.2f,%.2f]" % (d, d - w, d + w), pp(p), pp(h[m][k])]
        need("vdetail", "&".join([i] + c + ["%.1f" % mean(M(i, m, "checked_s")) for m in ("MEXA", "MEXA, lost-traffic draw", "METIS+LNS", "LNS")]) + "\\\\")

ROUTE = read("routing.csv")
def R(i, m, c): return [float(r[c] or r["local_first"]) for r in ROUTE if r["instance"] == i and r["method"] == m]
def routing():
    res = {}
    for c in ("local_first", "local_first_reversed", "round_robin"):
        q = []
        for i in ALL: o = max(PAIR, key=lambda m: mean(R(i, m, c))); q.append((i, o, mean(R(i, "MEXA", c)), mean(R(i, o, c)), *paired(R(i, "MEXA", c), R(i, o, c))))
        for a, h in zip(q, holm([a[6] for a in q])): res[c, a[0]] = a + (h,)
    for i in ALL:
        a, b, r = (res[c, i] for c in ("local_first", "local_first_reversed", "round_robin")); dg = lambda x: "†" if x[1] == "LNS" else ""; mm = i[0] == "M"
        row = lambda x: "%s & %s%s & %s [%.1f, %.1f] & %s" % (z(x[2]), z(x[3]), dg(x), "%+.1f" % x[4], x[4] - x[5], x[4] + x[5], p3(x[7]))
        need("routing", "%s & %s & %s & %s%s\\\\" % (i + (" (1)" if mm else ""), row(a), z(r[2]), z(r[3]), dg(r)))
        if mm:
            need("routing", "(2) & %s" % row(b))
    # the same leads and the greedy start in the main table
    lf = lambda c, i: "%+.1f%s" % (res[c, i][4], "†" if res[c, i][1] == "LNS" else "")
    need("equal", "local first (1) &" + "&".join(lf("local_first", i) for i in ALL) + "\\\\")
    need("equal", "\\phantom{local first} (2) &" + "&".join(lf("local_first_reversed", i) if i[0] == "M" else "" for i in ALL) + "\\\\")
    need("equal", "greedy start &" + "&".join(z(mean(M(i, "MEXA", "A_start"))) for i in ALL) + "\\\\")
    assert all((max(res[c, i][7] for c in ("local_first",) + (("local_first_reversed",) if i[0] == "M" else ())) < .05) == (i in RICH) for i in ALL)
    three = ("MEXA",) + PAIR
    for i in RICH:
        for c in ("local_first",) + (("local_first_reversed",) if i[0] == "M" else ()):
            hi = max((max(R(i, m, c)), m) for m in dict.fromkeys(r["method"] for r in ROUTE if r["instance"] == i) if m != "MEXA"); lo = min(R(i, "MEXA", c)); assert lo > hi[0]; print("Routing %s %s: lowest run of MEXA %.4f, highest of any other method %.4f (%s)" % (c, i, lo, *hi))
    assert max(float(r["round_robin"]) for r in ROUTE if r["instance"] in RICH) < .07
    k = [mean(R(i, m, "round_robin")) for i in ALL[6:] for m in three]; print("Round robin on the other six, means of the three searches: %.3f to %.3f" % (min(k), max(k)))

def temporal():
    E = read("earlier-window.csv"); g = lambda i, m, c: [float(r[c]) for r in E if r["instance"] == i and r["method"] == m]; a, b = "A_solved_window", "A_earlier_window"
    for i in RICH[2:]:
        c = ["$%.1f\\to%.1f$" % tuple(100 * (mean(g(i, "MEXA", k)) / mean(g(i, m, k)) - 1) for k in (a, b)) for m in PAIR + ("Ma et al.",)]
        need("temporal", "& %s & %s & %s\\\\" % (z(mean(g(i, "MEXA", a))), z(mean(g(i, "MEXA", b))), " & ".join(c)))
        need("robust", rob(i, g(i, "MEXA", b), {m: g(i, m, b) for m in PAIR}, paired)); assert min(g(i, "MEXA", b)) > max(max(g(i, m, b)) for m in {r["method"] for r in E} - {"MEXA"})

def rob(i, m, o, test, k=None):
    k = k or max(o, key=lambda t: mean(o[t])); l = test(m, o[k]); return "%s & %s & %s%s & %s±%.1f" % (i, z(mean(m), 3), z(mean(o[k]), 3), "†" if k == "LNS" else "", s(l[0]), l[1])
DEL = read("delivery-runs.csv")
def dv(i, m, c): return [float(r[c]) for r in DEL if r["instance"] == i and r["method"] == m]
def robust():
    N = lambda row: need("robust", row)
    for i in ("M2", "M4", "A21-full", "A21-1", "A22-1", "A22-L"):
        N(rob(i, O("budgets", i, "MEXA", 600), {m: O("budgets", i, m, 600) for m in PAIR}, welch))
        ms = [m for m in PAIR if dv(i, m, "A_final")]; N(rob(i, dv(i, "MEXA", "A_by_60s"), {m: dv(i, m, "A_by_60s") for m in ms}, paired))
    for i in ("M2", "M4"):
        N(rob(i, O("budgets", i, "MEXA", 20), {"RASA": O("budgets", i, "RASA", 600)}, welch)); N(rob(i, O("workers", i, "MEXA, P=1"), {"METIS+LNS": M(i, "METIS+LNS")}, welch))
        others = {m: B(i, m) for m in dict.fromkeys(r["method"] for r in BASE) if B(i, m)}; x = mean(O("budgets", i, "MEXA", 20)); assert x > max(mean(v) for v in others.values()) and x > max(mean(M(i, m)) for m in PAIR) and x > max(mean(O("budgets", i, m, 600)) for m in ("LNS", "METIS", "RASA", "Ma et al."))
    for i in ("M2", "M4", "A21-1"): N(rob(i, O("spread cap", i, "MEXA"), {m: O("spread cap", i, m) for m in PAIR}, welch))
    for i in ("Y21a", "Y21b", "Y22a", "Y22b"): N(rob(i, O("held-out", i, "MEXA"), {m: O("held-out", i, m) for m in PAIR}, paired))
    print("Latest MEXA delivery: %.2f s" % max(max(dv(i, "MEXA", "checked_s")) for i in ("M2", "M4", "A21-full", "A21-1", "A22-1", "A22-L")))

def delivery():
    for i in dict.fromkeys(r["instance"] for r in DEL):
        for m in dict.fromkeys(r["method"] for r in DEL if r["instance"] == i):
            c = lambda k: dv(i, m, k); need("delivery", "%s & %s & %d/5 & %s & %s & %.2f & %.2f & %.2f & %.2f & %.1f\\\\" % (i if m == "MEXA" else "", m.replace("Ma et al.", "Ma"), sum(c("on_time")), z(mean(c("A_by_60s"))), z(mean(c("A_final"))), mean(c("first_validated_s")), mean(c("return_s")), mean(c("checked_s")), max(c("checked_s")), mean(c("cpu_s"))))

pm = lambda x, k=3, e=4, lz=True: ("%.*f" % (k, mean(x)) if lz else z(mean(x), k)) + "±" + z(stdev(x), e)
def supplement():
    for i in ("Y21a", "Y21b", "Y22a", "Y22b"):
        q = {m: O("held-out", i, m) for m in ("MEXA",) + PAIR + ("Ma et al.",)}; b = max(q, key=lambda m: mean(q[m]))
        need("resample", "&" + "&".join(("\\textbf{%s}" if m == b else "%s") % z(mean(x)) + "±" + z(stdev(x)) for m, x in q.items()) + "\\\\")
    for t, m, T in (("MEXA, $t_{\\max}=20$~s", "MEXA", 20), ("MEXA, $t_{\\max}=600$~s", "MEXA", 600), ("LNS, $t_{\\max}=600$~s", "LNS", 600), ("RASA, $t_{\\max}=600$~s", "RASA", 600), ("METIS, $t_{\\max}=600$~s", "METIS", 600), ("Ma et al., $t_{\\max}=600$~s", "Ma et al.", 600)):
        need("anytime", t + "&" + "&".join(pm(O("budgets", i, m, T)) for i in ("M2", "M4")) + "\\\\")
    l = [welch(O("budgets", i, "MEXA", 20), O("budgets", i, "RASA", 600)) for i in ("M2", "M4")]; need("anytime", "&" + "&".join("%+.1f [%.1f, %.1f]" % (a, a - b, a + b) for a, b, _ in l) + "\\\\")
    need("anytime", "give %.3f and %.3f on M2 and M4 for 10~s, %.3f and %.3f for 30~s, %.3f and %.3f for 120~s, and %.3f and %.3f for 300~s" % tuple(mean(O("budgets", i, "MEXA", T)) for T in (10, 30, 120, 300) for i in ("M2", "M4")))
    for i in ("A21-full", "A21-1", "A22-1", "A22-L"):
        x = O("budgets", i, "MEXA", 600); q = [O("budgets", i, m, 600) for m in PAIR + ("Ma et al.",)]; k = 2 if i[:3] == "A22" else 1
        need("ali600", "&".join([i, z(mean(x), 3)] + [z(mean(y), 3) if y else "--" for y in q]) + "\\\\")
        need("ali600", "& & " + "&".join("%+.*f [%.*f, %.*f]" % (d, a, d, a - b, d, a + b) for d, (a, b, _) in ((k if n < 2 else 1, welch(x, y)) for n, y in enumerate(q) if y)))
    for i in ("M2", "M4", "A21-1"):
        x = O("spread cap", i, "MEXA"); need("cap", i + "&" + pm(x) + "".join("&%s & %+.1f±%.1f" % (pm(y), *welch(x, y)[:2]) for y in (O("spread cap", i, "LNS"), O("spread cap", i, "METIS+LNS"))) + "\\\\")
    for k in (2, 3, 4, 6): need("lnssize", "& %d &" % k + "&".join(pm(M(i, "LNS") if k == 2 else O("subset size", i, "LNS, |B|=%d" % k)) for i in ("M2", "A21-1", "A22-1")) + "\\\\")
    for k in (1, 2, 4, 8):
        c = []
        for i in ("M2", "M4"): x = M(i, "MEXA") if k == 8 else O("workers", i, "MEXA, P=%d" % k); c.append(pm(x) + "&" + ("--" if k == 8 else "%+.1f±%.1f" % welch(M(i, "MEXA"), x)[:2]))
        need("cores", "%d & %s &" % (k, c[0])); need("cores", "& %s &" % c[1])
    for i in ALL:
        a = M(i, "MEXA", "A_phase1"); g = [[100 * v for v in M(i, "MEXA", c)] for c in ("gain_sub_mips", "gain_exchanges", "gain_bundles")]; t = [sum(q) for q in zip(*g)]
        need("p2", "%s & %.3f±%s & %.2f±%.2f & %s\\\\" % (i, mean(a), z(stdev(a), 3), mean(t), stdev(t), " & ".join("%.2f" % mean(q) for q in g)))
    occ()

def occ():
    UN = read("rasa-unplaced.csv")
    HU = {(r["instance"], r["method"]): r for r in OTH if r["study"] == "occupancy" and r["method"] in ("Hu et al.", "K8s+")}
    for b, o in (("A21-1", "0.80/0.74"), ("A21-1", "0.90/0.83"), ("A21-1", "0.97/0.41"), ("A21-1", ""), ("A22-1", "0.80/0.74"), ("A22-1", "0.90/0.83"), ("A22-1", "0.97/0.41"), ("A22-1", ""), ("A21-full", "0.97/0.41"), ("A21-full", "")):
        v = lambda m: O("occupancy", b + " " + o, m) if o else M(b, m) if m in ("MEXA",) + PAIR else B(b, m, range(300, 305)); x = v("MEXA"); ms = PAIR + ("classic LS", "METIS", "Ma et al.")
        need("occmain", "%s & %s & " % (o or "0.97/0.90", z(mean(x), 3)) + "&".join(z(mean(v(m)), 3) for m in ms) + "&" + "&".join("%+.1f" % (100 * (mean(x) / mean(v(m)) - 1)) for m in PAIR + ("Ma et al.",)) + "\\\\")
        if not o: continue
        k = max(ms, key=lambda m: mean(v(m))); a, w, p = welch(x, v(k)); r = v("RASA"); h, q = HU[b + " " + o, "Hu et al."], HU[b + " " + o, "K8s+"]; ok = sum(y > 0 for y in r)
        need("occ", "%s & %.3f & " % (o, mean(x)) + "&".join("%.3f" % mean(v(m)) for m in ms) + "& %d/%d & %s" % (ok, len(r), "%.3f" % mean(r) if ok else "0"))
        un = [float(q["unplaced_share"]) * 100 for q in UN if q["instance"] == b + " " + o]; ra = [float(q["raw_A"]) for q in UN if q["instance"] == b + " " + o]; lo, hi = min(un), max(un)
        assert len(un) == len(r) and all((y > 0) == (q["feasible"] == "yes") for y, q in zip(r, (q for q in UN if q["instance"] == b + " " + o)))
        sh = "0" if hi == 0 else "0--%.2f\\%%" % hi if lo == 0 else "%.1f--%.1f\\%%" % (lo, hi)
        need("occ", "%d/%d & %s%s & %s &" % (ok, len(r), "%.3f" % mean(r) if ok else "0", " (%.3f)" % mean(ra) if ok < len(r) else "", sh))
        need("occ", "%s & %.3f & %s & %+.2f [%.2f, %.2f] &" % ("err." if h["feasible"] == "error" else "%.3f" % float(h["A"]), float(q["A"]), k, a, a - w, a + w) + (" $<$0.001" if p < .001 else " %.*f" % (3 if p < .1 else 2, p)) + "\\\\")

def ablation():
    for t, m in (("uniform", "uniform"), ("any target", "any target"), ("no annealing", "no annealing"), ("lost traffic", None), ("Phase~1 only", "Phase 1 only"), ("Phase~2 only", "Phase 2 only"), ("bundles only", "bundles only")):
        c = [welch(M(i, "MEXA"), O("variants", i, "MEXA, " + m) if m else M(i, "MEXA, lost-traffic draw"))[:2] for i in ("M2", "M4", "A21-1", "A22-1", "A22-2", "A22-3")]
        need("ablation", t + "&" + "&".join(s(a) + "±%.1f" % b for a, b in c) + "\\\\")

def gap():
    for r, n, k in zip(read("gurobi-bounds.csv"), ("10 & 300", "10 & 280", "10 & 277", "20 & 608", "20 & 598", "20 & 580"), range(6)):
        b, a, x, y = float(r["bound"]), float(r["A"]), mean(O("small instances", r["instance"], "MEXA", 60)), mean(O("small instances", r["instance"], "MEXA", 10)); opt = r["optimal"] == "yes"
        need("gap", "%s & %s%.4f & %.4f & %s & %.4f & %.2f\\\\" % (n, "" if opt else "≤", b, a, "%.1f" % float(r["time_s"]) if opt else "1200", x, 100 * (1 - x / b)))
        print("Small instance %s: 60 s %.2f%% below Gurobi; 10 s %.4f, %.2f%% below the optimum or bound, %.2f%% below Gurobi" % (r["instance"], 100 * (1 - x / a), y, 100 * (1 - y / b), 100 * (1 - y / a)))

def replacement():
    X = read("replacement-moves.csv"); A = ("repair only", "both phases", "Phase 2 only", "LNS", "from scratch"); ob = {}; CI = {}
    for i in ("M2", "A21-1", "A22-1"):
        for ch in ("scale-out", "drain"):
            q = {a: sorted((r for r in X if r["instance"] == i and r["change"] == ch and r["search"] == a), key=lambda r: int(r["base_seed"])) for a in A}; c = []
            for a in A:
                assert [int(r["base_seed"]) for r in q[a]] == list(range(300, 305)); n = [int(r["population_after"]) for r in q[a]]
                for k in ("fixed", "matched"): assert all(abs(100 * int(r["moves_" + k]) / N - float(r[k + "_percent"])) < 1e-9 for r, N in zip(q[a], n))
                ob[a] = [100 * float(r["A"]) - float(r["fixed_percent"]) for r in q[a]]; mv = mean(float(r["matched_percent" if a == "from scratch" else "fixed_percent"]) for r in q[a])
                c += [z(mean(float(r["A"]) for r in q[a])), "0" if mv == 0 else "%.1f" % mv if a == "from scratch" else "%.2f" % mv]
            d = [mean(ob["Phase 2 only"]) - mean(ob[a]) for a in ("both phases", "LNS")]; need("mig", i + "&" + "&".join(c) + "& %+.2f & %+.2f\\\\" % tuple(d))
            for a in ("both phases", "LNS"): m, w, _ = points([v / 100 for v in ob["Phase 2 only"]], [v / 100 for v in ob[a]]); CI[a, ch] = "[%s, %s]" % (s(m - w, 2).lstrip("+"), s(m + w, 2).lstrip("+"))
            print("Re-placement %s %s: Phase 2 only minus both phases, minus LNS, 95%% intervals in points:" % (i, ch), *("[%.2f, %.2f]" % (m - w, m + w) for m, w, _ in (points([v / 100 for v in ob["Phase 2 only"]], [v / 100 for v in ob[a]]) for a in ("both phases", "LNS"))))
            for k, sd in enumerate(range(300, 305)):
                c = ["%d & %s" % (sd, z(M(i, "MEXA")[k]))]
                for a in A[:4]: g = float(q[a][k]["fixed_percent"]); c += [z(float(q[a][k]["A"])), "0" if g == 0 else z(g, 2)]
                e = q["from scratch"][k]; need("migseed", "&".join(c + [z(float(e["A"])), "%.1f" % float(e["matched_percent"]), "%.1f" % float(e["fixed_percent"])]) + "\\\\")
        need("migci", i + "&" + "&".join(CI[a, ch] for a in ("both phases", "LNS") for ch in ("scale-out", "drain")) + "\\\\")
    W = read("replacement-weights.csv"); IC = [(i, ch) for i in ("M2", "A22-1") for ch in ("scale-out", "drain")]; MU = ("0.25", "1", "4"); change = {}
    for a in ("Phase 2 only", "both phases"):
        sh = {}; body = "\\multicolumn{7}{@{}l}{%s}\\\\" % a.replace("Phase 2", "Phase~2")
        for i, ch in IC:
            for mu in MU:
                e = [[r for r in W if (r["instance"], r["change"], r["search"], r["mu"], r["base_seed"]) == (i, ch, a, mu, str(b))] for b in (300, 301, 302)]; assert [len(v) for v in e] == [11 if (i, ch) == ("A22-1", "scale-out") else 1, 1, 1]
                sh[i, ch, mu] = tuple(mean(mean(float(r[k]) for r in v) for v in e) for k in ("A", "fixed_percent"))
            assert sh[i, ch, "0.25"][1] > sh[i, ch, "1"][1] > sh[i, ch, "4"][1]
            body += "%s, %s & " % (i, ch) + " & ".join("%s & %s" % (z(sh[i, ch, mu][0]), z(sh[i, ch, mu][1], 2)) for mu in MU) + "\\\\"
        need("mu", body); d = [100 * (sh[k + (mu,)][0] / sh[k + ("1",)][0] - 1) for k in IC for mu in ("0.25", "4")]; change[a] = "by $%.2f$\\%% to $%+.2f$\\%% with %s" % (min(d), max(d), "Phase~2 alone" if a == "Phase 2 only" else a)
        e = [r for r in W if (r["instance"], r["change"], r["search"], r["mu"], r["base_seed"]) == ("A22-1", "scale-out", a, "1", "300")]; v = [float(r["A"]) for r in e]; m = mean(float(r["fixed_percent"]) for r in e); q = next(r for r in X if (r["instance"], r["change"], r["search"], r["base_seed"]) == ("A22-1", "scale-out", a, "300"))
        t = "$A$ ranges from %.4f to %.4f with mean %.4f, " % (min(v), max(v), mean(v))
        if a == "both phases": need("repeats", "With both phases, " + t + "against %.4f in the table, and the share moved averages %.2f\\%%, against %.2f\\%% there" % (float(q["A"]), m, float(q["fixed_percent"])))
        else: need("repeats", t + "and the share moved at fixed IDs averages %.2f\\%%. Table~\\ref{tab:migseed} gives the same two values" % m); assert "%.4f %.2f" % (mean(v), m) == "%.4f %.2f" % (float(q["A"]), float(q["fixed_percent"]))
    need("mu", " and ".join(change.values()))
    t = lambda I, ch: [float(r["repair_s"]) for r in read("replacement-repair.csv") if r["instance"] in I and r["change"] == ch]; u, v, w = t(("M2", "A21-1", "A22-1"), "scale-out"), t(("M2", "A22-1"), "drain"), t(("A21-1",), "drain"); assert (len(u), len(v), len(w)) == (15, 10, 5)
    need("repair time", "at most %.1f~s after a scale-out. After a drain, it takes %d~s to %d~s on M2 and A22-1 and %d~s to %d~s on A21-1" % (ceil(10 * max(u)) / 10, floor(min(v)), ceil(max(v)), floor(min(w)), ceil(max(w))))

def phase1():
    P = read("phase1-runs.csv"); g = lambda st, i, a, c: [float(r[c]) for r in P if (r["study"], r["instance"], r["arm"]) == (st, i, a)]
    for i in ("M2", "M4", "A21-1", "A22-1"):
        for a, n in (("lost-traffic draw", "lost traffic"), ("MEXA", "traffic (MEXA)")): need("probes", "& %s &" % n + "&".join([z(mean(g("edge draw", i, a, c))) for c in ("A_start", "A_phase1", "A_final")] + ["%.1f" % (mean(g("edge draw", i, a, "attempts_per_s")) / 1e3), "%.2f" % (100 * mean(g("edge draw", i, a, "pair_share")))]) + "\\\\")
    J = ("M2", "M4", "A21-1"); q = lambda c: [points(g("redrawn sets", i, "MEXA", c), g("redrawn sets", i, "fixed partition", c)) for i in J]
    for n, c in (("after Phase 1", "A_phase1"), ("final", "A_final")): need("parallel", n + "&" + "&".join("%+.2f\\,[%.2f,%.2f]" % (d, d - w, d + w) for d, w, _ in q(c)) + "\\\\")
    for n, c, k, u in (("rate", "attempts_per_s", 1, 1e3), ("merge", "merge_s", 3, 1), ("receive tail", "receive_tail_s", 3, 1)): need("parallel", n + "&" + "&".join("/".join("%.*f" % (k, mean(g("redrawn sets", i, a, c)) / u) for a in ("MEXA", "fixed partition")) for i in J) + "\\\\")
    I = ("M2", "M4", "A21-full", "A22-L"); C = ("independent searches", "synchronised searches", "service ownership"); x = lambda i, a, c: g("parallel controls", i, a, c)
    f = {a: [points(x(i, "MEXA", "A_final"), x(i, a, "A_final")) for i in I] for a in C}; h = {a: holm([p for _, _, p in f[a]]) for a in C}
    for k, i in enumerate(I):
        need("parctl", i + "&" + "&".join("%+.2f±%.2f%s" % (*f[a][k][:2], "*" if h[a][k] < .05 else "") for a in C) + "\\\\")
        for a in C:
            d, w, _ = points(x(i, "MEXA", "A_phase1"), x(i, a, "A_phase1")); r = [mean(x(i, b, "attempts_per_s")) / 1e3 for b in ("MEXA", a)]; p = [100 * mean(x(i, b, "pair_share")) for b in ("MEXA", a)]
            need("parctl2", "& %s & %.4f±%s & %+.2f±%.2f & %.1f/%.1f & %.0f/%.0f\\\\" % (i, mean(x(i, a, "A_final")), z(stdev(x(i, a, "A_final"))), d, w, *r, *p))

def sensitivity():
    S = read("sensitivity-runs.csv"); g = lambda p, v, i, sd=None: [float(r["A"]) for r in S if (r["parameter"], r["value"], r["instance"]) == (p, v, i) and (sd is None or int(r["seed"]) in sd)]; t = range(200, 203)
    need("sens", "reference & & &" + "&".join("%.3f" % mean(g("reference", "", i, t)) for i in ("M2", "M4", "A22-1")) + "\\\\")
    for p, v, n in (("lambda", "0.5", "0.5"), ("lambda", "0.9", "0.9"), ("chi_0", "0.3", "0.3"), ("chi_0", "0.9", "0.9"), ("phi", "1e-2", "10^{-2}"), ("phi", "1e-4", "10^{-4}"), ("rho_s", "0.5", "0.5~s"), ("rho_s", "2", "2~s")):
        need("sens", "& %s &" % n + "&".join("%+.2f" % (100 * (mean(g(p, v, i)) / mean(g("reference", "", i, t)) - 1)) for i in ("M2", "M4", "A22-1")) + "\\\\")
    need("sens", "& random &" + "&".join("%+.2f" % (100 * (mean(g("partner host", "random", i)) / mean(g("partner host", "largest gap", i)) - 1)) for i in ("M2", "M4", "A21-1")) + "\\\\")

def targets():
    X = {(r["instance"], r["rule"], r["placement"]): float(r["percent_that_can_gain"]) for r in read("targets.csv")}
    for i in ("M2", "M4", "A21-1"): need("targets", i + "&" + "&".join("%.1f" % X[i, r, p] for r in ("uniform", "random partner host", "largest gap") for p in ("start", "final")) + "\\\\")

def rasa_repair():
    X = read("rasa-repair.csv"); A21 = ALL[2:6]; A22 = ALL[8:11]; g = lambda I, c, ok=None: [float(r[c]) for r in X if r["instance"] in I and r[c] and (ok is None or r["repaired"] == ok)]; t = "RASA + repair"
    k = lambda v, d=3: tuple("%.*f" % (d, x) for x in (min(v), max(v))); means = lambda I: [mean(g((i,), "A", "yes")) for i in I]
    need(t, "its raw affinity ratio is %s to %s on Alibaba 2021, %s to %s on A22-1 to A22-3 and %s to %s on A22-L" % (*k(g(A21, "raw_A")), *k(g(A22, "raw_A")), *k(g(("A22-L",), "raw_A"))))
    need(t, "(%s\\% to %s\\%)".replace("%s", "{}").replace("\\%", "\\%").format(*k([100 * v for v in g(ALL, "unplaced_share")], 1)))
    need(t, "The repair adds %s~s to %s~s to RASA's run on A21-1 to A21-3, %s~s to %s~s on A21-full and, with both attempts, %s~s to %s~s on A22-1 to A22-3" % (*k(g(A21[1:], "repair_s"), 0), *k(g(A21[:1], "repair_s"), 0), *k(g(A22, "repair_s"), 0)))
    need(t, "All %d completed repairs are feasible" % len(g(ALL, "A", "yes")))
    need(t, "%s to %s on Alibaba 2021 and %s to %s on A22-1 to A22-3 (%s to %s and %s to %s in single runs). The means of MEXA are %s to %s and %s to %s" % (*k(means(A21)), *k(means(A22)), *k(g(A21, "A", "yes")), *k(g(A22, "A", "yes")), *k([mean(M(i, "MEXA")) for i in A21]), *k([mean(M(i, "MEXA")) for i in A22])))
    need(t, "after %s~s to %s~s with both attempts" % k(g(("A22-L",), "repair_s"), 0)); assert not g(("A22-L",), "A", "yes") and all(r["attempts"] == "2" for r in X if r["instance"] in A22 + ["A22-L"])

def longer():
    with (D / "long-runs.csv").open(newline="") as fh: X = list(csv.DictReader(fh))
    assert len(X) == 40
    for i in ("M2", "M4"):
        x, y = ([float(r["affinity"]) for r in X if (r["instance"], r["method"]) == (i, m)] for m in ("MEXA", "METIS+LNS")); assert len(x) == len(y) == 10 and min(x) > max(y) and sorted(y) == sorted(O("budgets", i, "METIS+LNS", 600)) and set(M(i, "MEXA")) <= set(x)
        print("60 s against 600 s, %s: %.4f %.4f, lead %.2f%%; lowest %.4f, highest %.4f" % (i, mean(x), mean(y), 100 * (mean(x) / mean(y) - 1), min(x), max(y)))

if __name__ == "__main__":
    for g in (equal, vdetail, routing, temporal, robust, delivery, supplement, ablation, gap, replacement, phase1, sensitivity, targets, rasa_repair, longer): g()
    print("Rows compared:", ", ".join("%s (%s) %d" % (NUM[k], k, n) for k, n in count.items())); left = set(SRC) - set(count); assert not left, left
    sys.stdout.reconfigure(errors="replace")
    for b in bad: print("DIFFERS", *b)
    print("all rows agree" if not bad else "%d rows differ" % len(bad)); sys.exit(bool(bad))
