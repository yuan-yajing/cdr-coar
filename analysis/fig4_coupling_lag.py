"""Figure 4 under the fire-temperature convention lag (copy of fig4_coupling.py, which stays the cur version):
the observed-sensitivity curves from 03_coupled_simulator_obsA_lag.txt and the convexity tests from
07b_convexity_lag.txt (33_lag_chain.py); the process and kappa curves of 03 do not use the convention.
Output fig4_coupling_lag.

Figure 4 - Feedback of reversals onto warming.
a  relative change of CoaR95 of uniform afforestation on the pilot cells against kappa x S (comonotone fleet), for
   the process-model and the observed fire sensitivity (04d, per K global) and ECS 2, 3, 4 K (03, 04e obsA)
b  relative change of E[L], CoaR95 and CoES95 against kappa (S = 100 GtCO2) for the comonotone, climate-matched and
   mean-field fleets (03)
c  largest difference between the Picard iterate and the self-consistent mean-field warming path against the
   iteration, from a zero start and (kappa 300) a high start (03)
d  coupled CoES minus its chord along segments from the central portfolio of the illustrative programme to single-
   technology portfolios with equal expected delivery (kappa 0 and 30), and the homogeneity ratio
   CoES(s u0) / (s CoES_ex(u0)) against s (kappa 1 and 30), inset (07b)
Inputs: out/03_coupled_simulator.txt, out/03_coupled_simulator_obsA.txt, out/07b_convexity.txt
Output: paper/figures_draft/fig4_coupling.{pdf,png}
"""
import os
import re
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
plt = S.plt

ROW = re.compile(r"\n(\S+(?: \S+)*?)\s{2,}([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\S+)\s+\|\s+([+\-0-9.]+)\s+([+\-0-9.]+)\s+"
                 r"([+\-0-9.]+)\s+([+\-0-9.]+)\s+([+\-0-9.]+)")


def rows(name):
    t = open(os.path.join(S.OUT, name), encoding="utf-8").read()
    out = {}
    for m in ROW.finditer(t):
        out[m.group(1).strip()] = dict(dT=float(m.group(2)), EL=float(m.group(6)), CoaR=float(m.group(7)),
                                       CoES=float(m.group(8)))
    pic = []
    for m in re.finditer(r"\n\s+(\d+)\s+(high\d|\d)\s+([0-9.e+\-]+)\s+([0-9.e+\-]+)\s+[+\-0-9.]+", t):
        pic.append((int(m.group(1)), m.group(2), float(m.group(4))))
    return out, pic


def panel_a(ax, r3, rA):
    ax.axvspan(50, 500, color="#eeeeee", lw=0, zorder=0)
    ax.text(160, 45, "physical\ncoupling,\n$\\kappa$ = 1", ha="center", va="top", fontsize=5.4, color=S.INK2)
    ax.axhline(5, color=S.GREYS[2], lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(62, 5.4, "+5%", ha="left", va="bottom", fontsize=5.4, color=S.INK2)
    proc = sorted([(k * 100, r3[f"como k{k}"]["CoaR"]) for k in (1, 10, 30, 100, 300)] + [(500, r3["como S500"]["CoaR"])])
    x, y = np.array(proc).T
    ax.plot(x, y, color=S.CAT[0], marker="o", ms=3.0, lw=1.0, ls=S.DASH[0], label="Process, ECS 3 K", zorder=4)
    for ecs, k, mk in ((2, 1, "v"), (4, 2, "^")):
        xs = [100, 500]
        ys = [r3[f"como ECS{ecs} S100"]["CoaR"], r3[f"como ECS{ecs} S500"]["CoaR"]]
        ax.plot(xs, ys, color=S.CAT[0], marker=mk, ms=3.2, lw=0.7, ls=S.DASH[2], mfc="white", mew=0.8,
                label=f"Process, ECS {ecs} K", zorder=4)
    ax.plot([100, 500], [rA["como S100"]["CoaR"], rA["como S500"]["CoaR"]], color=S.CAT[1], marker="s", ms=3.0,
            lw=1.0, ls=S.DASH[1], label="Observed, ECS 3 K", zorder=4)
    ax.plot([100, 500], [rA["como ECS4 S100"]["CoaR"], rA["como ECS4 S500"]["CoaR"]], color=S.CAT[1], marker="^",
            ms=3.2, lw=0.7, ls=S.DASH[2], mfc="white", mew=0.8, label="Observed, ECS 4 K", zorder=4)
    for xx, yy in proc:
        if xx in (100, 1e4):
            off, ha, va = ((4, -2), "left", "top") if xx == 100 else ((-4, 3), "right", "bottom")
            ax.annotate(S.pct(yy, 2 if yy < 1 else 1), (xx, yy), xytext=off, textcoords="offset points",
                        ha=ha, va=va, fontsize=5.2, color=S.INK2, path_effects=S.halo(1.2))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(50, 5e4)
    ax.set_ylim(0.01, 60)
    ax.set_xticks([1e2, 1e3, 1e4])
    ax.set_xticklabels(["100", "1,000", "10,000"])
    ax.set_yticks([0.01, 0.1, 1, 10])
    ax.set_yticklabels(["0.01", "0.1", "1", "10"])
    ax.set_xlabel("Coupling $\\kappa$ × fleet $S$ (GtCO$_2$)")
    ax.set_ylabel("Change of CoaR$_{0.95}$ (%)")
    ax.legend(loc="lower right", fontsize=5.2, handlelength=2.2, labelspacing=0.25, borderaxespad=0.1)


def panel_b(fig, sub, r3):
    gs = sub.subgridspec(1, 3, wspace=0.12)
    kap = np.array([1, 10, 30, 100, 300])
    fleets = [("como", "Comonotone"), ("cmf", "Climate-matched"), ("mf", "Mean field")]
    axes = []
    for j, (meas, lab) in enumerate((("EL", "E[$L$]"), ("CoaR", "CoaR$_{0.95}$"), ("CoES", "CoES$_{0.95}$"))):
        ax = fig.add_subplot(gs[j])
        for k, (fl, fname) in enumerate(fleets):
            st = S.style_series(k)
            ax.plot(kap, [r3[f"{fl} k{kk}"][meas] for kk in kap], color=st["color"], ls=st["linestyle"],
                    marker=st["marker"], ms=2.6, lw=0.9, mec="white", mew=0.3, label=fname)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.03, 60)
        ax.set_xlim(0.7, 450)
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["1", "10", "100"])
        ax.set_yticks([0.1, 1, 10])
        ax.set_yticklabels(["0.1", "1", "10"] if j == 0 else [])
        ax.text(0.04, 0.97, lab, transform=ax.transAxes, ha="left", va="top", fontsize=6)
        if j == 0:
            ax.set_ylabel("Change at $S$ = 100 GtCO$_2$ (%)")
        if j == 1:
            ax.set_xlabel("Coupling strength $\\kappa$")
        axes.append(ax)
    for j, meas in ((1, "CoaR"), (2, "CoES")):
        v = " / ".join(S.pct(r3[f"{fl} k100"][meas], 1) for fl, _ in fleets)
        axes[j].text(0.97, 0.04, "$\\kappa$ = 100:\n" + v, transform=axes[j].transAxes, ha="right", va="bottom",
                     fontsize=5.0, color=S.INK2)
    axes[0].legend(loc="lower right", fontsize=5.0, handlelength=2.0, labelspacing=0.2, borderaxespad=0.05)
    return axes


def panel_c(ax, pic):
    by = {}
    for kap, it, v in pic:
        hi = it.startswith("high")
        j = int(it[4:]) if hi else int(it)
        by.setdefault((kap, hi), []).append((j, v))
    for k, kap in enumerate((1, 10, 30, 100, 300)):
        st = S.style_series(k)
        pts = [(j, v) for j, v in sorted(by[(kap, False)]) if v > 0]
        j, v = np.array(pts).T
        ax.plot(j, v, color=st["color"], ls=st["linestyle"], marker=st["marker"], ms=2.6, lw=0.9, mec="white",
                mew=0.3, label=f"$\\kappa$ = {kap}")
    j, v = np.array(sorted(by[(300, True)])).T
    ax.plot(j, v, color=S.CAT[4], ls="none", marker="o", ms=4.2, mfc="none", mew=0.7, label="$\\kappa$ = 300, high start")
    ax.set_yscale("log")
    ax.set_ylim(1e-8, 1e3)                                 # headroom above the curves for the legend
    ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
    ax.set_yticklabels(["10$^{-8}$", "10$^{-6}$", "10$^{-4}$", "10$^{-2}$", "1"])
    ax.set_xlim(0.6, 6.4)
    ax.set_xticks(range(1, 7))
    ax.set_xlabel("Picard iteration")
    ax.set_ylabel("Largest warming difference (K)")
    ax.legend(loc="upper center", ncol=3, fontsize=5.2, handlelength=1.8, columnspacing=1.0, labelspacing=0.25,
              borderaxespad=0.1)


def convexity():
    t = open(os.path.join(S.OUT, "07b_convexity_lag.txt"), encoding="utf-8").read()
    seg = {}
    for m in re.finditer(r"\n\s+(forest|soil|offshore)\s+kappa\s+(\d+)\s+((?:[+\-][0-9.]+\s+){9})", t):
        seg[(m.group(1), int(m.group(2)))] = np.array([float(x) for x in m.group(3).split()])
    hom = {}
    for m in re.finditer(r"\n\s+kappa\s+(\d+)\s+nan\s+((?:[0-9.]+\s+){8})", t):
        hom[int(m.group(1))] = np.array([float(x) for x in m.group(2).split()])
    return seg, hom


def panel_d(fig, ax):
    seg, hom = convexity()
    th = np.linspace(0, 1, 9)
    ax.axhline(0, color=S.INK2, lw=0.5, zorder=1)
    for tech in ("forest", "soil", "offshore"):
        st = S.TECH[tech]
        for kap, ls, fill in ((0, ":", False), (30, "-", True)):
            ax.plot(th, seg[(tech, kap)], color=st["color"], ls=ls, marker=st["marker"], ms=2.6, lw=0.9,
                    mfc=st["color"] if fill else "white", mec=st["color"], mew=0.6, zorder=3)
    for tech in ("forest", "soil", "offshore"):
        st = S.TECH[tech]
        ax.plot([], [], color=st["color"], marker=st["marker"], ms=2.6, lw=0.9, label=f"To {st['label'].lower()}")
    ax.plot([], [], color=S.INK2, ls=":", lw=0.9, label="$\\kappa$ = 0")
    ax.plot([], [], color=S.INK2, ls="-", lw=0.9, label="$\\kappa$ = 30")
    ax.set_xlim(0, 1)
    ax.set_ylim(-31, 3)
    ax.set_yticks([-20, -10, 0])
    ax.set_xlabel("Position on segment, $\\theta$")
    ax.set_ylabel("CoES minus chord (pte)")
    ax.legend(loc="lower left", fontsize=5.2, handlelength=2.0, labelspacing=0.25, borderaxespad=0.1, ncol=2,
              columnspacing=0.8)
    ins = fig.add_axes([0, 0, 1, 1])                      # placed next to d in main()
    s = np.linspace(0.25, 2.0, 8)
    for k, (kap, col, mk) in enumerate(((1, S.CAT[0], "o"), (30, S.CAT[1], "s"))):
        ins.plot(s, hom[kap], color=col, marker=mk, ms=2.2, lw=0.8, label=f"$\\kappa$ = {kap}")
        ins.annotate(f"{hom[kap][3]:.3f}", (1.0, hom[kap][3]), xytext=(-4, 2), textcoords="offset points", ha="right",
                     va="bottom", fontsize=5.2, color=S.INK2)
    ins.axhline(1, color=S.INK2, lw=0.4, ls=(0, (3, 2)))
    ins.set_xlim(0, 2.1)
    ins.set_ylim(0.98, 1.25)
    ins.set_xticks([0, 1, 2])
    ins.set_yticks([1.0, 1.1, 1.2])
    ins.set_xlabel("Scale $s$")
    ins.set_ylabel("CoES($s$u$_0$) / ($s$ CoES$_{\\mathrm{ex}}$(u$_0$))")
    ins.legend(loc="upper left", fontsize=5.2, handlelength=1.8, labelspacing=0.25, borderaxespad=0.1)
    return ins


def main():
    r3, pic = rows("03_coupled_simulator.txt")
    rA, _ = rows("03_coupled_simulator_obsA_lag.txt")
    fig = plt.figure(figsize=(S.W2, 112 * S.MM))
    gs = fig.add_gridspec(2, 2, width_ratios=(1, 1.25), height_ratios=(1, 1), wspace=0.28, hspace=0.42,
                          left=0.07, right=0.99, top=0.97, bottom=0.08)
    ax = fig.add_subplot(gs[0, 0])
    panel_a(ax, r3, rA)
    S.label(ax, "a", x=-0.2)
    axb = panel_b(fig, gs[0, 1], r3)
    S.label(axb[0], "b", x=-0.62)
    ax = fig.add_subplot(gs[1, 0])
    panel_c(ax, pic)
    S.label(ax, "c", x=-0.2)
    sub = gs[1, 1].subgridspec(1, 2, width_ratios=(1.75, 1), wspace=0.42)
    ax = fig.add_subplot(sub[0])
    ins = panel_d(fig, ax)
    ins.set_position(fig.add_subplot(sub[1]).get_position())
    fig.axes[-1].remove()
    S.label(ax, "d", x=-0.2)
    S.save(fig, "fig4_coupling_lag")


if __name__ == "__main__":
    main()
