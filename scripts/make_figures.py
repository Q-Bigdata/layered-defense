"""Synthetic benchmark figures 1 and 2 (PDF and PNG)."""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
FIG = os.path.join(ROOT, "figures")
RAW = os.path.join(ROOT, "results", "raw")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.dpi": 400, "pdf.fonttype": 42, "lines.linewidth": 1.4, "mathtext.fontset": "dejavuserif",
})
OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#999999"]


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)


def load(exp):
    p = os.path.join(RAW, f"{exp}.jsonl")
    with open(p, encoding="utf-8") as source:
        return [json.loads(line) for line in source]


# ---------------------------------------------------------------------------
def fig1():
    # Methods:
    # 1. Build a 4-target, 3-technology zero-sum instance (family U generator, seed 7, budget share 0.3).
    # 2. Compute each target's cost-to-threshold step function C_t from its Pareto frontier of portfolios.
    # 3. Sum them into G and mark the smallest cap theta* whose G fits the budget (Theorem 2(b)).
    import layered as L
    from layered.td import StepFunction
    inst = L.make("U", 4, 3, 7, 0.30, zero_sum=True)
    M = L.build_menus(inst)
    S = StepFunction(inst, M)
    lo, hi = np.log(S.F.a.min()) - 0.15, np.log(S.F.a.max()) + 0.15
    grid = np.linspace(lo, hi, 2000)
    th = np.exp(grid)
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for t in range(inst.n):
        blk = slice(S.F.start[t], S.F.start[t + 1])
        a, c = S.F.a[blk], S.F.cost[blk] * inst.cost_unit
        Ct = np.array([c[np.searchsorted(a, x, side="right") - 1] if x >= a[0] else np.nan for x in th])
        ax.step(grid, Ct, where="post", color=OKABE[t + 1], lw=1.0, label=f"$C_{t + 1}(\\theta)$")
    G = np.array([S.G_ext(x) * inst.cost_unit if x >= S.theta0 else np.nan for x in th])
    ax.step(grid, G, where="post", color="black", lw=1.8, label="$G(\\theta)$")
    ax.axhline(inst.B * inst.cost_unit, color="#6B6B6B", ls="--", lw=1.0)
    ax.text(hi, inst.B * inst.cost_unit, "budget $B$", ha="right", va="bottom", fontsize=8, color="#6B6B6B")
    z = L.td_zero_sum(inst, M)["theta"]
    ax.axvline(np.log(z), color=OKABE[0], lw=1.0)
    ax.text(np.log(z) + 0.02, ax.get_ylim()[1] * 0.92, "$\\theta^*$", color=OKABE[0], fontsize=9)
    ax.set_xlabel("cap on the attacker's utility, $\\ln\\theta$")
    ax.set_ylabel("budget needed (cost units)")
    ax.legend(loc="upper right", ncol=1, handlelength=1.6)
    save(fig, "fig1_threshold")


def fig2():
    # Methods:
    # 1. Panel a: wall-clock time of TD (menu listing included) for every E1T instance (families U and H,
    #    m in {4,6,8}, n from 100 to 3,200, five seeds, two budget shares), against K on log-log axes.
    # 2. The dashed line has slope 1 (time proportional to K), anchored at the median of the largest instances.
    # 3. Panel b: Dolan-More performance profile on the matched MILP block (E1M): share of instances that a
    #    formulation solves within a factor tau of the fastest formulation; unsolved instances never count.
    T = [r for r in load("E1T") if r.get("status") == "optimal"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axs[0]
    mk = {4: "o", 6: "s", 8: "^"}
    for fam, col in (("U", OKABE[0]), ("H", OKABE[1])):
        for m in (4, 6, 8):
            sel = [r for r in T if r["family"] == fam and r["m"] == m]
            ax.scatter([r["K"] for r in sel], [r["time"] for r in sel], s=7, marker=mk[m], color=col,
                       alpha=0.55, lw=0, label=f"{fam}, $m={m}$")
    K = np.array([r["K"] for r in T]); tt = np.array([r["time"] for r in T])
    top = K >= np.quantile(K, 0.9)
    k0, t0 = np.median(K[top]), np.median(tt[top])
    xs = np.array([K.min(), K.max()])
    ax.plot(xs, t0 * xs / k0, ls="--", color="#6B6B6B", lw=1.0)
    ax.text(xs[0] * 1.5, t0 * xs[0] / k0 * 14, "slope 1", color="#6B6B6B", fontsize=8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("portfolios $K$"); ax.set_ylabel("TD time (s)")
    ax.set_title("a  Threshold decomposition", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7, ncol=2, handletextpad=0.2, columnspacing=0.6, markerscale=1.6)
    ax = axs[1]
    prof = json.load(open(os.path.join(ROOT, "results", "tables", "profile.json")))
    taus = np.logspace(0, 4, 400)
    styles = {"LL": (OKABE[0], "-"), "LL-D2": (OKABE[2], "--"), "PROD": (OKABE[1], "-."), "CONF": (OKABE[3], ":")}
    for m, v in prof.items():
        r = np.array([x if x is not None else np.inf for x in v])
        ax.plot(taus, [(r <= t).mean() for t in taus], color=styles[m][0], ls=styles[m][1], label=m, lw=1.6)
    ax.set_xscale("log"); ax.set_ylim(0, 1.02)
    ax.set_xlabel("time ratio to the fastest formulation, $\\tau$")
    ax.set_ylabel("share of instances solved")
    ax.set_title(f"b  MILP formulations ({len(next(iter(prof.values())))} instances)", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig2_computation")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", nargs="*", metavar="FIGURE")
    args = parser.parse_args()
    figures = {"fig1": fig1, "fig2": fig2}
    for name in args.figure or figures:
        if name not in figures:
            parser.error(f"unknown figure: {name} (choose fig1 or fig2)")
        figures[name]()
        print("ok", name)
