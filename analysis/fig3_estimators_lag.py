"""Figure 3 under the fire-temperature convention lag (copy of fig3_estimators.py, which stays the cur
version): reads the lag outputs of 36_estimators_lag.py. Output fig3_estimators_lag.

Figure 3 - Hazard estimators and the century tail.
a  out-of-sample skill on 2016-2022 of models fitted to 2001-2015 (plug-in mode): AUC and Brier skill score of
   annual fire and other-disturbance events, for the parametric hazard model of the CDR article (cox_paper), its
   temperature extension (cox_m1), its history extension (cox_hist), gradient-boosted trees with the parametric
   covariates (xgb_same) and with disturbance history (xgb_rich)
b  change of CoaR95 of uniform afforestation relative to cox_paper with the LANDFIRE floor, with (filled) and
   without (open) the floor, +-2 bootstrap SE
c  observed / predicted fire loss by quintile of the predicted cell rate, test years (1 = calibrated)
Inputs: out/05_xgb_benchmark_lag.txt, out/05c_cox_history_lag.txt
Output: paper/figures_draft/fig3_estimators_lag.{pdf,png}
"""
import os
import re
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
plt = S.plt

MODELS = [("cox_paper", "Parametric (CDR article)"), ("cox_m1", "+ temperature"), ("cox_hist", "+ history"),
          ("xgb_same", "Trees, same covariates"), ("xgb_rich", "Trees + history")]
STY = {m: dict(color=S.CAT[c], marker=mk) for m, c, mk in
       (("cox_paper", 0, "o"), ("cox_m1", 5, "s"), ("cox_hist", 2, "^"), ("xgb_same", 1, "D"), ("xgb_rich", 3, "v"))}


def parse():
    t5 = open(os.path.join(S.OUT, "05_xgb_benchmark_lag.txt"), encoding="utf-8").read()
    t5c = open(os.path.join(S.OUT, "05c_cox_history_lag.txt"), encoding="utf-8").read()
    skill = {}
    for mech in ("fire", "other"):
        blk = t5.split(f"\n{mech}: test event")[1].split("calibration")[0]
        for m in re.finditer(r"\n\s+(\w+)\s+plug-in\s+([0-9.]+)\s+([+\-0-9.]+)", blk):
            skill[(m.group(1), mech)] = (float(m.group(2)), float(m.group(3)))
        blk = t5c.split(f"\n{mech}, out of sample")[1].split("calibration")[0]
        m = re.search(r"\n\s+plug-in\s+([0-9.]+)\s+([+\-0-9.]+)", blk)
        skill[("cox_hist", mech)] = (float(m.group(1)), float(m.group(2)))
    cal = {}
    blk = t5.split("\nfire: test event")[1].split("\nother: test event")[0]
    for m in re.finditer(r"\n\s+(cox_paper|cox_m1|xgb_same|xgb_rich)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+"
                         r"([0-9.]+)\s+lowest", blk):
        cal[m.group(1)] = [float(m.group(k)) for k in range(2, 7)]
    m = re.search(r"fire, out of sample.*?Q1\.\.Q5, 1 = calibrated\): ([0-9. ]+)", t5c, re.S)
    cal["cox_hist"] = [float(x) for x in m.group(1).split()[:5]]
    coar = {}
    for txt in (t5, t5c):
        for m in re.finditer(r"\n\s+(\w+)\s+(?:replay|plug-in)\s+(True|False)\s+[0-9.]+\s+[0-9.]+\s+([0-9.]+)\s+"
                             r"[0-9.]+\s+([+\-0-9.]+)% \(([0-9.]+)\)", txt):
            if "replay" in m.group(0):
                coar[(m.group(1), m.group(2) == "True")] = (float(m.group(4)), float(m.group(5)), float(m.group(3)))
    return skill, cal, coar


def panel_a(fig, sub, skill):
    gs = sub.subgridspec(1, 2, wspace=0.12)
    axes = []
    n = len(MODELS)
    for j, (metric, lim, ticks) in enumerate((("AUC", (0.70, 0.93), [0.7, 0.8, 0.9]),
                                              ("Brier skill score", (-0.15, 0.55), [0, 0.25, 0.5]))):
        ax = fig.add_subplot(gs[j])
        for i, (m, _) in enumerate(MODELS):
            y = n - 1 - i
            ax.axhline(y, color=S.GRID, lw=0.4, zorder=0)
            for mech, fill in (("fire", True), ("other", False)):
                v = skill[(m, mech)][j]
                st = STY[m]
                ax.plot([v], [y], ls="none", marker=st["marker"], ms=3.4, color=st["color"],
                        mfc=st["color"] if fill else "white", mec=st["color"], mew=0.8, zorder=3)
                if mech == "fire" and m in ("cox_paper", "cox_hist", "xgb_rich"):
                    ax.annotate(f"{v:.3f}" if j == 0 else f"{v:.2f}", (v, y), xytext=(0, 3), textcoords="offset points",
                                ha="center", va="bottom", fontsize=5.2, color=S.INK2)
        if j == 1:
            ax.axvline(0, color=S.INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_ylim(-0.6, n - 0.35)
        ax.set_yticks(range(n))
        ax.set_yticklabels([lab for _, lab in MODELS][::-1] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(metric)
        axes.append(ax)
    axes[0].plot([], [], ls="none", marker="o", ms=3.4, color=S.INK2, label="Fire")
    axes[0].plot([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=S.INK2, mew=0.8, label="Other disturbance")
    axes[0].legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=5.6, handletextpad=0.2,
                   columnspacing=0.8, borderaxespad=0.1)
    return axes


def panel_b(ax, coar):
    n = len(MODELS)
    for i, (m, _) in enumerate(MODELS):
        y = n - 1 - i
        ax.axhline(y, color=S.GRID, lw=0.4, zorder=0)
        st = STY[m]
        for floor in (True, False):
            v, se, q = coar[(m, floor)]
            ax.errorbar([v], [y], xerr=[[2 * se], [2 * se]], fmt=st["marker"], ms=3.4, color=st["color"],
                        mfc=st["color"] if floor else "white", mec=st["color"], mew=0.8, elinewidth=0.8, capsize=1.4,
                        zorder=3)
            ax.annotate(S.pct(v, 1) if v else "0", (v, y), xytext=(0, 3.2), textcoords="offset points", ha="center",
                        va="bottom", fontsize=5.2, color=S.INK2, zorder=4,
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
    ax.axvline(0, color=S.INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.set_ylim(-0.6, n - 0.35)
    ax.set_yticks(range(n))
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-36, 9)
    ax.set_xticks([-30, -20, -10, 0])
    ax.set_xticklabels([S.pct(t) if t else "0" for t in (-30, -20, -10, 0)])
    ax.set_xlabel("Change of CoaR$_{0.95}$ (%)")
    ax.plot([], [], ls="none", marker="o", ms=3.4, color=S.INK2, label="With fire floor")
    ax.plot([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=S.INK2, mew=0.8, label="Without floor")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=5.6, handletextpad=0.2,
              columnspacing=0.8, borderaxespad=0.1)


def panel_c(ax, cal):
    x = np.arange(1, 6)
    ax.axhline(1, color=S.INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
    for k, (m, lab) in enumerate(MODELS):
        st = STY[m]
        v = np.maximum(np.array(cal[m]), 0.005)                # xgb_rich Q1 0.00 shown at the axis floor
        ax.plot(x, v, color=st["color"], marker=st["marker"], ms=3.0, lw=0.9, ls=S.DASH[k], mec="white", mew=0.3,
                label=lab, zorder=3, clip_on=False)
    ax.set_yscale("log")
    ax.set_ylim(0.005, 300)                                    # room above 10 for the legend
    ax.set_yticks([0.01, 0.1, 1, 10])
    ax.set_yticklabels(["0.01", "0.1", "1", "10"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"Q{i}" for i in x])
    ax.set_xlim(0.7, 5.3)
    ax.set_xlabel("Quintile of predicted fire rate")
    ax.set_ylabel("Observed / predicted fire loss")
    ax.legend(loc="upper right", fontsize=5.2, handlelength=1.9, handletextpad=0.4, labelspacing=0.25,
              borderaxespad=0.1)


def main():
    skill, cal, coar = parse()
    print("skill", skill)
    print("cal", cal)
    print("coar", coar)
    fig = plt.figure(figsize=(S.W2, 60 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=(1.55, 0.72, 0.95), wspace=0.18, left=0.159, right=0.991, top=0.88,
                          bottom=0.17)
    axa = panel_a(fig, gs[0], skill)
    S.label(axa[0], "a", x=-0.95, y=1.08)
    ax = fig.add_subplot(gs[1])
    panel_b(ax, coar)
    S.label(ax, "b", x=-0.08, y=1.08)
    sub = gs[2].subgridspec(1, 1)
    ax = fig.add_subplot(sub[0])
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.07, pos.y0, pos.width - 0.07, pos.height + 0.06])
    panel_c(ax, cal)
    S.label(ax, "c", x=-0.3, y=1.0)
    S.save(fig, "fig3_estimators_lag")


if __name__ == "__main__":
    main()
