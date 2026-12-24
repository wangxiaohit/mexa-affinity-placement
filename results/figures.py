"""Draws the two score figures of the paper from the CSV files in scores/: Fig. 2 (long.pdf, 60 s against 600 s) and Fig. S1
(fig_anytime.pdf, quality over the budget). Needs numpy and matplotlib. usage: python figures.py [OUT_DIR]"""
from pathlib import Path
import csv, sys
from statistics import mean
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = Path(__file__).resolve().parent / "scores"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "."); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":8,
    "mathtext.fontset":"dejavusans","text.color":"#182c3f","axes.linewidth":0.55})
blue, teal, ochre, ink, line = "#155992","#007463","#a54b1b","#162a3d","#b6c3ce"


def long_runs():
    with (D/"long-runs.csv").open() as f:
        data=list(csv.DictReader(f))
    assert len(data)==40
    # drawn at the printed size (one column), so the font sizes below are those on the page
    fig,axes=plt.subplots(1,2,figsize=(3.5,.8))
    groups=[("MEXA",60,blue,"o"),("METIS+LNS",600,ochre,"s")]
    for col,(ax,case) in enumerate(zip(axes,("M2","M4"))):
        ax.set_xlim(.7242,.7618)
        ax.set_ylim(-.6,1.6)
        ax.set_xticks([.73,.74,.75,.76])
        ax.set_xticklabels([".73",".74",".75",".76"])
        ax.tick_params(length=0,pad=2,labelsize=7,colors=ink)
        ax.set_yticks([])
        ax.set_axisbelow(True)
        ax.grid(axis="x",lw=.4,color=line)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_title(case,fontsize=7.5,fontweight="bold",loc="left",color=ink,pad=2)
        ax.text(1.03,1.03,"mean",ha="left",va="bottom",fontsize=7,transform=ax.transAxes)
        for j,(method,budget,color,marker) in enumerate(groups):
            row=[r for r in data if r["instance"]==case and r["method"]==method]
            assert len({r["seed"] for r in row})==len(row)==10
            assert all(int(r["budget_s"])==budget for r in row)
            values=sorted(float(r["affinity"]) for r in row)
            mu=mean(values)
            y=1-j
            if col==0:
                ax.text(-.05,y,f"{method}, {budget} s",transform=ax.get_yaxis_transform(),ha="right",va="center",fontsize=7)
            ax.text(1.03,y,f"{mu:.4f}".lstrip("0"),transform=ax.get_yaxis_transform(),ha="left",va="center",fontsize=7)
            ax.plot([values[0],values[-1]],[y,y],color=color,lw=.75,zorder=1)
            ax.plot([mu,mu],[y-.48,y+.48],lw=1.1,color=ink,zorder=2)
            # Pack coincident marks vertically without changing their scores.
            placed=[]
            for x in values:
                for dy in [0,.15,-.15,.3,-.3,.45,-.45]:
                    if not any(abs(x-a)<.0013 and abs(dy-b)<.149 for a,b in placed):
                        break
                else:
                    raise ValueError((case,method,x))
                placed.append((x,dy))
            ax.scatter(values,[y+b for a,b in placed],s=7 if j==1 else 8,
                       marker=marker,color=color,edgecolor="white",linewidth=.3,zorder=3)
    fig.subplots_adjust(left=.275,right=.908,bottom=.22,top=.81,wspace=.46)
    fig.savefig(OUT/"long.pdf",metadata={"CreationDate":None})
    plt.close(fig)


def budget():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42,
                         "axes.edgecolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444", "text.color": "#191919", "axes.labelcolor": "#191919"})
    BLUE, ORANGE, AQUA, PURPLE, GRID = "#257de0", "#f47230", "#00a583", "#7a4fc9", "#e6e6e6"
    curves = list(csv.DictReader(open(D / "incumbent-curves.csv"))); P = list(csv.DictReader(open(D / "budget-figure.csv")))
    def pts(inst, method, T):
        """mean time and mean, lowest and highest A of the runs of a method with budget T"""
        q = [r for r in P if (r["instance"], r["method"], int(r["budget_s"])) == (inst, method, T)]; a = [float(r["A"]) for r in q]
        return np.mean([float(r["wall_s"]) for r in q]), np.mean(a), min(a), max(a)

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.3), sharex=True)
    for ax, inst in zip(axes, ("M2", "M4")):
        t = np.geomspace(5, 61, 200); Y = []
        for s in range(300, 305):
            tr = np.array([(float(r["time_s"]), float(r["A"])) for r in curves if r["instance"] == inst and int(r["seed"]) == s]); Y.append([tr[tr[:, 0] <= x, 1].max() if (tr[:, 0] <= x).any() else np.nan for x in t])
        Y = np.array(Y); ok = ~np.isnan(Y).any(axis=0); m, lo, hi = Y.mean(axis=0), Y.min(axis=0), Y.max(axis=0)
        print(inst, "incumbent at 10/20/30 s", [round(float(Y[:, np.searchsorted(t, x)].mean()), 4) for x in (10, 20, 30)], "first", round(float(t[ok][0]), 1))
        ax.fill_between(t[ok], lo[ok], hi[ok], color=BLUE, alpha=0.15, lw=0); ax.plot(t[ok], m[ok], color=BLUE, lw=1.4, solid_capstyle="round", zorder=3)
        Ts = [10, 20, 30, 60, 120, 300, 600]; q = [pts(inst, "MEXA", T) for T in Ts]; print(inst, "MEXA", [(T, round(float(z[1]), 4)) for T, z in zip(Ts, q)])
        mu, mn, mx = (np.array([z[k] for z in q]) for k in (1, 2, 3))
        ax.errorbar(Ts, mu, yerr=[mu - mn, mx - mu], fmt="o", ms=4.2, mfc=BLUE, mec="white", mew=0.7, ecolor=BLUE, elinewidth=0.8, zorder=8)
        for c, mk, sz, meth in ((PURPLE, "^", 4.6, "METIS+LNS"), (AQUA, "s", 3.8, "LNS"), (ORANGE, "D", 4.0, "RASA")):
            v = [pts(inst, meth, T) for T in (60, 600)]
            for w, a, b, d in v: ax.errorbar([w], [a], yerr=[[a - b], [d - a]], fmt=mk, ms=sz, mfc=c, mec="white", mew=0.7, ecolor=c, elinewidth=0.8, zorder=6)
            print(inst, meth, [tuple(round(float(z), 4) for z in q) for q in v])
            ax.plot([v[0][0], v[1][0]], [v[0][1], v[1][1]], color=c, lw=0.7, ls=(0, (1.5, 1.5)), zorder=2)
        ax.set_xscale("log"); ax.set_xlim(3.5, 900); ax.set_ylim(0.53, 0.79)
        ax.set_xticks([5, 10, 20, 30, 60, 120, 300, 600]); ax.set_xticklabels(["5", "10", "20", "30", "60", "120", "300", "600"]); ax.minorticks_off()
        ax.set_yticks([0.55, 0.60, 0.65, 0.70, 0.75]); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_ylabel("affinity ratio $A$"); ax.text(0.02, 0.9, inst, transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold")
    axes[1].set_xlabel("wall-clock seconds (log scale)")
    h = [Line2D([], [], color=BLUE, lw=1.4, label="MEXA, incumbent (60 s)"), Line2D([], [], color=BLUE, marker="o", ls="", ms=4.2, mec="white", label=r"MEXA, budget $t_{\mathrm{max}}$")] + \
        [Line2D([], [], color=c, marker=k, ls=(0, (1.5, 1.5)), lw=0.7, ms=4.2, mec="white", label=n + ", 60 s and 600 s") for c, k, n in ((PURPLE, "^", "METIS+LNS"), (AQUA, "s", "LNS"), (ORANGE, "D", "RASA"))]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=7, handlelength=1.8, columnspacing=0.8, handletextpad=0.5, borderaxespad=0.1)
    fig.tight_layout(rect=(0, 0, 1, 0.87), h_pad=0.5)
    fig.savefig(OUT/"fig_anytime.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    long_runs()
    budget()
