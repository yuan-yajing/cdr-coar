"""Figure 5 under the fire-temperature convention lag (copy of fig5_portfolio.py, which stays the cur version):
07_portfolio{,_evidence}_lag.txt and 11_portfolio_warming_evidence_lag.txt (33_lag_chain.py). The maps (e, f) use
the f = 0.5 portfolio of 07, identical under both conventions (u_f0.5 equal in the two npz files, checked
2026-12-14). Output fig5_portfolio_lag.

Figure 5 - Least-cost portfolios under a CoES budget.
a  cost of the least-cost portfolio (relative to the cheapest portfolio that meets the delivery constraint) against
   its CoES95 budget along the frontier f = 1 ... 0.05, evidence-based (S2, G2) and illustrative (S1, G1) inputs
b  share of the expected delivered cooling by technology along the frontier, evidence-based inputs
c  Euler buffer rates (pte of CoES per pte contracted) at the central budget (f = 0.5): mean over the deployed units
   (weighted by contracted cooling) and the 10th-90th percentiles over the deployed afforestation cells; flat rate
d  cost change of the least-cost portfolio at the central and the tight budget under each temperature response
   relative to the process response, and the regret of the portfolio designed for the process response (excess
   CoES over its budget, shortfall of expected delivery), evidence-based inputs (11 under 13)
e  share of each cell's afforestation capacity deployed at the central budget (evidence-based inputs)
f  marginal buffer rate of afforestation in each cell at the central budget
Maps: shaded-colour style of fig_coar_map.py (colour x hillshade, cream land without pilot cells, blue ocean).
Inputs: out/07_portfolio{,_evidence}.txt, out/11_portfolio_warming_evidence.txt, out/fig_cache/portfolio_cells.npz
(tools_fig_cache.py)
Output: paper/figures_draft/fig5_portfolio.{pdf,png}
"""
import os
import re
import sys
import numpy as np
from matplotlib.colors import Normalize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
import fig_coar_map as MP
plt = S.plt
TECHS = ("forest", "soil", "offshore", "onshore")


def frontier(name):
    t = open(os.path.join(S.OUT, name), encoding="utf-8").read()
    fr = []
    for m in re.finditer(r"\n\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+\|\s+"
                         r"([0-9.]+)%\s+([0-9.]+)%\s+([0-9.]+)%\s+([0-9.]+)%\s+\|", t):
        fr.append(dict(f=float(m.group(1)), C=float(m.group(2)), cost=float(m.group(3)),
                       mix=[float(m.group(k)) for k in range(7, 11)]))
    eu = {}
    for m in re.finditer(r"\n\s+(forest|soil|offshore|onshore)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+"
                         r"([0-9.]+)%\s+([0-9.]+)%", t):
        eu[m.group(1)] = dict(mean=float(m.group(3)), p10=float(m.group(4)), p90=float(m.group(5)),
                              coes=float(m.group(6)), contr=float(m.group(7)))
    flat = float(re.search(r"flat rate CoES / sum u b = ([0-9.]+)", t).group(1))
    return fr, eu, flat


def responses():
    t = open(os.path.join(S.OUT, "11_portfolio_warming_evidence_lag.txt"), encoding="utf-8").read()
    blocks = t.split("\n2 Least-cost portfolio at CoES <= ")[1:]
    cost = []
    for b in blocks:
        d = {}
        for m in re.finditer(r"\n\s+([a-z\-]+(?: \(article\))?(?:, ceiling [AB])?)\s+([0-9]+)\s+([+\-0-9.]+)%", b):
            d[m.group(1)] = float(m.group(3))
        cost.append(d)
    reg = {}
    b3 = t.split("\n3 Regret")[1]
    for m in re.finditer(r"\n\s+([a-z\-]+(?: \(article\))?(?:, ceiling [AB])?)\s+([0-9.]+)\s+([+\-0-9.]+)%\s+([0-9.]+)\s+"
                         r"([+\-0-9.]+)%", b3):
        reg[m.group(1)] = (float(m.group(3)), float(m.group(5)))
    return cost, reg


def panel_a(ax, fe, fi):
    for fr, lab, col, mk, ls in ((fe, "Evidence-based inputs", S.CAT[0], "o", S.DASH[0]),
                                 (fi, "Illustrative inputs", S.GREYS[1], "s", S.DASH[1])):
        c0 = fr[0]["cost"]
        x = [r["C"] for r in fr]
        y = [100 * (r["cost"] / c0 - 1) for r in fr]
        ax.plot(x, y, color=col, marker=mk, ms=3.0, lw=1.0, ls=ls, label=lab, mec="white", mew=0.3, zorder=3)
        k = [r["f"] for r in fr].index(0.5)
        ax.plot([x[k]], [y[k]], ls="none", marker=mk, ms=5.0, mfc="none", mec=col, mew=0.8, zorder=4)
        if col == S.CAT[0]:                                    # evidence: label in the free space, leader line
            ax.annotate(f"{S.pct(y[k])}%", (x[k], y[k]), xytext=(330, -30), textcoords="data", ha="left",
                        va="center", fontsize=5.6, color=S.INK2,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=S.INK2, shrinkA=0.5, shrinkB=3))
        else:
            ax.annotate(f"{S.pct(y[k])}%", (x[k], y[k]), xytext=(5, 2), textcoords="offset points", ha="left",
                        va="bottom", fontsize=5.6, color=S.INK2, path_effects=S.halo(1.2))
    ax.set_xlabel("CoES$_{0.95}$ budget (pte)")
    ax.set_ylabel("Cost above cheapest portfolio (%)")
    ax.set_xlim(0, 560)
    ax.set_ylim(-45, 450)
    ax.set_yticks([0, 100, 200, 300, 400])
    ax.text(0.98, 0.62, "large symbol: central\nbudget, $f$ = 0.5", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=5.4, color=S.INK2)
    ax.legend(loc="upper right", fontsize=5.6, handlelength=2.4, labelspacing=0.3, borderaxespad=0.1)


def panel_b(ax, fe):
    fr = sorted(fe, key=lambda r: r["C"])
    x = np.arange(len(fr))
    bottom = np.zeros(len(fr))
    for i, t in enumerate(TECHS):
        v = np.array([r["mix"][i] for r in fr])
        st = S.TECH[t]
        ax.bar(x, v, 0.7, bottom=bottom, color=st["color"], edgecolor="white", lw=0.6, label=st["label"],
               hatch=["", "", "////", "...."][i], zorder=3)    # onshore dotted: same grey as forest
        k = [r["f"] for r in fr].index(0.5)
        if v[k] >= 8:
            # dark ink throughout (white on the green would be 2.8:1); white box on the textured segments
            ax.text(x[k], bottom[k] + v[k] / 2, f"{v[k]:.0f}", ha="center", va="center", fontsize=5.4, color=S.INK,
                    zorder=5, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9)
                    if i in (1, 2, 3) else None)
        bottom += v
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['C']:.0f}" for r in fr])
    ax.set_xlabel("CoES$_{0.95}$ budget (pte)")
    ax.set_ylabel("Share of delivered cooling (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.55, len(fr) - 0.45)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.14, 1.0), ncol=2, fontsize=5.4, handlelength=1.2,
              columnspacing=0.8, labelspacing=0.25, borderaxespad=0.1)


def panel_c(ax, ee, flat_e, ei, flat_i):
    n = len(TECHS)
    for i, t in enumerate(TECHS):
        y = n - 1 - i
        st = S.TECH[t]
        ax.axhline(y, color=S.GRID, lw=0.4, zorder=0)
        for eu, dy, fill in ((ee, 0.13, True), (ei, -0.13, False)):
            e = eu[t]
            if t == "forest":
                ax.plot([e["p10"], e["p90"]], [y + dy] * 2, color=st["color"], lw=1.4, alpha=0.55 if fill else 0.35,
                        solid_capstyle="butt", zorder=2)
            ax.plot([e["mean"]], [y + dy], ls="none", marker=st["marker"], ms=3.6, color=st["color"],
                    mfc=st["color"] if fill else "white", mec=st["color"], mew=0.8, zorder=3)
        v = ee[t]["mean"]
        ax.annotate(f"{v:.2f}" if v >= 0.01 else f"{v:.4f}", (v, y + 0.13), xytext=(0, 2.6),
                    textcoords="offset points", ha="center", va="bottom", fontsize=5.2, color=S.INK2)
    for fl, ls in ((flat_e, (0, (3, 2))), (flat_i, (0, (1, 1.5)))):
        ax.axvline(fl, color=S.INK2, lw=0.6, ls=ls, zorder=1)
    ax.text(flat_e + 0.01, n - 0.45, f"flat {flat_e:.2f}", ha="left", va="bottom", fontsize=5.2, color=S.INK2)
    ax.text(flat_i - 0.01, n - 0.45, f"{flat_i:.2f}", ha="right", va="bottom", fontsize=5.2, color=S.INK2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([S.TECH[t]["label"] for t in TECHS][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.55, n - 0.1)
    ax.set_xlim(-0.02, 1.0)
    ax.set_xlabel("Euler buffer rate (pte per pte)")
    ax.plot([], [], ls="none", marker="o", ms=3.4, color=S.INK2, label="Evidence-based")
    ax.plot([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=S.INK2, mew=0.8, label="Illustrative")
    ax.legend(loc="lower right", fontsize=5.4, handletextpad=0.2, labelspacing=0.25, borderaxespad=0.1)


RESP = [("space-for-time", "Space-for-time"), ("detrended, ceiling A", "Detrended, A"),
        ("interannual, ceiling A", "Interannual, A"), ("trend-implied, ceiling A", "Trend-implied, A"),
        ("interannual, ceiling B", "Interannual, B")]


def panel_d(fig, sub, cost, reg):
    gs = sub.subgridspec(1, 2, wspace=0.1)
    n = len(RESP)
    axes = []
    series = [[(cost[0], "Central budget", "o", True), (cost[1], "Tight budget", "o", False)],
              [({k: v[0] for k, v in reg.items()}, "CoES over budget", "^", True),
               ({k: v[1] for k, v in reg.items()}, "Delivery vs target", "v", False)]]
    for j in range(2):
        ax = fig.add_subplot(gs[j])
        ax.axvline(0, color=S.INK2, lw=0.5, zorder=1)
        for i, (key, lab) in enumerate(RESP):
            y = n - 1 - i
            ax.axhline(y, color=S.GRID, lw=0.4, zorder=0)
            for k, (d, slab, mk, fill) in enumerate(series[j]):
                col = S.CAT[1] if j == 0 else S.CAT[5]
                v = d[key]
                dy = 0.14 if k == 0 else -0.14
                ax.plot([v], [y + dy], ls="none", marker=mk, ms=3.6, color=col, mfc=col if fill else "white",
                        mec=col, mew=0.8, zorder=3)
                ax.annotate(S.pct(v, 1), (v, y + dy), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                            ha="left" if v >= 0 else "right", va="center", fontsize=5.0, color=S.INK2)
        for d, slab, mk, fill in series[j]:
            col = S.CAT[1] if j == 0 else S.CAT[5]
            ax.plot([], [], ls="none", marker=mk, ms=3.4, color=col, mfc=col if fill else "white", mec=col,
                    mew=0.8, label=slab)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks(range(n))
        ax.set_yticklabels([lab for _, lab in RESP][::-1] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(-17, 45) if j == 0 else ax.set_xlim(-37, 31)     # lag: cost up to +34.0, regret -23.7 to +21.1
        ax.set_xticks([-10, 0, 10, 20, 30, 40] if j == 0 else [-30, -20, -10, 0, 10, 20])
        ax.set_xticklabels([f"{t:g}".replace("-", "−") for t in ax.get_xticks()])
        ax.set_xlabel("Cost change (%)" if j == 0 else "Regret of process design (%)")
        ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, fontsize=5.2, handletextpad=0.2,
                  labelspacing=0.2, borderaxespad=0.1)
        axes.append(ax)
    return axes


def maps(fig, rects, cache):
    lat, lon = MP.cells()
    M = len(lat)
    u, rate = cache["u"][:M], cache["rate"][:M]
    out = []
    for k, (rect, v, cmap, norm, lab, ticks) in enumerate((
            (rects[0], u, S.GREEN, Normalize(0, 0.33), "Afforestation deployed\n(share of cell capacity)",
             [0, 0.1, 0.2, 0.3]),
            (rects[1], rate, S.PURPLE, Normalize(0.15, 1.0), "Marginal buffer rate of\nafforestation (pte per pte)",
             [0.2, 0.4, 0.6, 0.8, 1.0]))):
        ax = MP.map_axes(fig, rect)
        MP.draw(ax, lat, lon, v, cmap, norm)
        MP.coordinates(ax, left=(k == 0), bottom=True)
        if k == 0:
            MP.scale_bar(ax)
        MP.names(ax, states=True, ocean=(k == 0))
        MP.colorbar(fig, ax, cmap, norm, lab, ticks=ticks, fmt=lambda t: f"{t:g}", dy=0.05, h=0.011)
        out.append(ax)
    return out


def main():
    fe, ee, flat_e = frontier("07_portfolio_evidence_lag.txt")
    fi, ei, flat_i = frontier("07_portfolio_lag.txt")
    cost, reg = responses()
    cache = np.load(os.path.join(S.CACHE, "portfolio_cells.npz"))
    print("frontier e", [(r["f"], r["C"], r["cost"]) for r in fe])
    print("euler e", ee, flat_e)
    print("cost", cost)
    print("regret", reg)
    fig = plt.figure(figsize=(S.W2, 168 * S.MM))
    top = fig.add_gridspec(1, 3, width_ratios=(1, 1, 1.12), wspace=0.5, left=0.065, right=0.99, top=0.95,
                           bottom=0.705)
    ax = fig.add_subplot(top[0])
    panel_a(ax, fe, fi)
    S.label(ax, "a", x=-0.3, y=1.02)
    ax = fig.add_subplot(top[1])
    panel_b(ax, fe)
    S.label(ax, "b", x=-0.28, y=1.02)
    ax = fig.add_subplot(top[2])
    panel_c(ax, ee, flat_e, ei, flat_i)
    S.label(ax, "c", x=-0.58, y=1.02)
    bot = fig.add_gridspec(1, 1, left=0.14, right=0.5, top=0.53, bottom=0.085)
    axd = panel_d(fig, bot[0], cost, reg)
    S.label(axd[0], "d", x=-0.72, y=1.09)
    axm = maps(fig, [[0.545, 0.13, 0.215, 0.47], [0.775, 0.13, 0.215, 0.47]], cache)
    S.label(axm[0], "e", x=-0.2, y=1.0)
    S.label(axm[1], "f", x=-0.06, y=1.0)
    S.save(fig, "fig5_portfolio_lag", raster=True)


if __name__ == "__main__":
    main()
