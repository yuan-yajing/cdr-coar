"""Figure 1 - Cooling at risk and carbon at risk on the same contracts.
a  share of the contracted cooling lost by a complete reversal in year t (store complete at the start, afforestation
   with the mid-year stock 1 - exp(-(t + 0.5)/28) of the pilot), the mass loss of a forward contract and the share
   of the final credits cancelled by a registry that credits afforestation as it grows; horizon 100 yr
b  CaR95 of the forest model of Lee et al. reproduced (lines), as published (markers), and CoaR95 on the same
   paths (dashed), California, Mato Grosso, Papua, horizons 10-200 yr
c  CoaR95 / CaR95 by store type and horizon, forward contract (filled) and registry accounting (open)
Inputs: out/01_lee_benchmark.npz (psi and the Lee rows), out/02_store_types.npy
Output: paper/figures_draft/fig1_units.{pdf,png}
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
plt = S.plt

LEE_REPORTED = {"California": {30: 47.5, 100: 64.9, 200: 73.1}, "Mato Grosso": {30: 36.1, 100: 50.6, 200: 58.7},
                "Papua": {30: 2.3, 100: 4.9, 200: 7.4}}
REG_COL = {"California": S.CAT[1], "Mato Grosso": S.CAT[2], "Papua": S.CAT[0]}
HOR_STYLE = {30: dict(marker="o", color=S.GREYS[2], ms=3.4), 100: dict(marker="s", color=S.GREYS[0], ms=3.2),
             200: dict(marker="^", color=S.GREYS[1], ms=3.6)}


def panel_a(ax, psi):
    T = 100
    s = np.arange(1, T + 1)
    w = psi[T - s + 1] - psi[T - s]
    A = 1 - np.exp(-(np.arange(T) + 0.5) / 28.0)                  # stock of year s at mid-year (pilot convention)
    tau = np.arange(0, T + 1)
    intact = np.array([w[s > t].sum() / w.sum() for t in tau])
    aff = np.array([(A * w)[s > t].sum() / (A * w).sum() for t in tau])
    reg = np.r_[A, A[-1]][tau] / A[-1]
    ax.plot(tau, 100 * np.ones_like(tau, float), color=S.GREYS[2], lw=1.0, ls=S.DASH[2], label="Mass, forward contract")
    ax.plot(tau, 100 * reg, color=S.CAT[1], lw=1.0, ls=S.DASH[3], label="Mass, registry (afforestation)")
    ax.plot(tau, 100 * aff, color=S.CAT[2], lw=1.1, ls=S.DASH[1], label="Cooling, afforestation")
    ax.plot(tau, 100 * intact, color=S.CAT[0], lw=1.1, ls=S.DASH[0], label="Cooling, complete at start")
    lab = [(intact, S.CAT[0], (10, 50, 90), {10: (5, 2, "left", "bottom"), 50: (4, 2, "left", "bottom"),
                                              90: (-3, -2, "right", "top")}),
           (aff, S.CAT[2], (10, 50), {10: (4, -3, "left", "top"), 50: (4, 2, "left", "bottom")}),
           (reg, S.CAT[1], (10, 50), {10: (4, -1, "left", "top"), 50: (-4, 1, "right", "bottom")})]
    for y, col, ts, off in lab:
        for t in ts:
            ax.plot([t], [100 * y[t]], marker="o", ms=2.6, color=col, mec="white", mew=0.4, zorder=5)
            dx, dy, ha, va = off[t]
            ax.annotate(f"{100 * y[t]:.0f}", (t, 100 * y[t]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                        va=va, fontsize=5.6, color=S.INK2, path_effects=S.halo(1.4), zorder=6)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 108)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Year of complete reversal")
    ax.set_ylabel("Share of contract lost (%)")
    ax.legend(loc="lower left", fontsize=5.6, handlelength=2.6, borderaxespad=0.2, labelspacing=0.35,
              bbox_to_anchor=(0.0, 0.0))


def panel_b(ax, z):
    H = [10, 30, 50, 100, 150, 200]
    for reg in ("California", "Mato Grosso", "Papua"):
        r = z[reg.replace(" ", "_")]                                # rows: T, Em, CaR, CVaRm, Ec, CoaR, CoES
        col = REG_COL[reg]
        ax.plot(r[:, 0], 100 * r[:, 2], color=col, lw=1.1, ls="-", zorder=3)
        ax.plot(r[:, 0], 100 * r[:, 5], color=col, lw=1.1, ls=S.DASH[1], zorder=3)
        ks = sorted(LEE_REPORTED[reg])
        ax.plot(ks, [LEE_REPORTED[reg][k] for k in ks], ls="none", marker="o", ms=3.4, mfc="white", mec=col,
                mew=0.8, zorder=4)
        k = 1 if reg == "Papua" else 4                              # Papua at 30 yr, clear of the legend
        ax.text(r[k, 0] + (12 if reg == "Papua" else 0), 100 * r[k, 2] + 2.5, reg, color=S.INK2, fontsize=5.6,
                va="bottom", ha="center", path_effects=S.halo(1.4))
    ax.plot([], [], color=S.INK2, lw=1.1, ls="-", label="CaR$_{0.95}$, reproduced")
    ax.plot([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=S.INK2, mew=0.8, label="CaR$_{0.95}$, Lee et al.")
    ax.plot([], [], color=S.INK2, lw=1.1, ls=S.DASH[1], label="CoaR$_{0.95}$, same paths")
    ax.set_xlim(0, 200)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_ylim(0, 80)
    ax.set_xlabel("Horizon (years)")
    ax.set_ylabel("Loss at the 95% level (% of contract)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), fontsize=5.6, handlelength=2.6, labelspacing=0.35,
              borderaxespad=0.2)
    # value labels: California at 100 yr (CaR and CoaR)
    rc = z["California"][3]
    for v, dy in ((rc[2], 3), (rc[5], -3)):
        ax.annotate(f"{100 * v:.1f}", (100, 100 * v), xytext=(0, dy), textcoords="offset points", ha="center",
                    va="bottom" if dy > 0 else "top", fontsize=5.6, color=S.INK2, path_effects=S.halo(1.4))


ROWS = [("intact forest, California", "Intact forest, California"),
        ("intact forest, Mato Grosso", "Intact forest, Mato Grosso"),
        ("intact forest, Papua", "Intact forest, Papua"),
        ("afforestation (Lee), California", "Afforestation, California"),
        ("afforestation (Lee), Mato Grosso", "Afforestation, Mato Grosso"),
        ("afforestation (pilot), forward", "Afforestation, pilot cells"),
        ("soil carbon, drought", "Soil carbon, drought"),
        ("soil carbon, drought + reversal 1%", "Soil, + practice exit 1% yr$^{-1}$"),
        ("soil carbon, drought + reversal 2%", "Soil, + practice exit 2% yr$^{-1}$"),
        ("geological, offshore", "Geological, offshore"),
        ("geological, onshore", "Geological, onshore")]


def panel_c(ax, recs):
    by = {(r["store"], r["T"]): r for r in recs}
    n = len(ROWS)
    for i, (key, name) in enumerate(ROWS):
        y = n - 1 - i
        ax.axhline(y, color=S.GRID, lw=0.4, zorder=0)
        for T, st in HOR_STYLE.items():
            r = by.get((key, T))
            if r is None:
                continue
            ax.plot([r["CoaR"] / r["CaR"]], [y], ls="none", mec="white", mew=0.3, zorder=4, **st)
    rr = by[("afforestation (pilot), registry", 100)]
    yp = n - 1 - [k for k, _ in ROWS].index("afforestation (pilot), forward")
    xr = rr["CoaR"] / rr["CaR"]
    ax.plot([xr], [yp], ls="none", marker="s", ms=3.2, mfc="white", mec=S.GREYS[0], mew=0.8, zorder=4)
    ax.annotate(f"registry {xr:.2f}", (xr, yp), xytext=(0, 3.5), textcoords="offset points", ha="center",
                va="bottom", fontsize=5.6, color=S.INK2)
    xf = by[("afforestation (pilot), forward", 100)]
    ax.annotate(f"{xf['CoaR'] / xf['CaR']:.2f}", (xf["CoaR"] / xf["CaR"], yp), xytext=(0, 3.5),
                textcoords="offset points", ha="center", va="bottom", fontsize=5.6, color=S.INK2)
    ax.axvline(1.0, color=S.INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([nm for _, nm in ROWS][::-1], fontsize=5.8)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0.45, 1.25)
    ax.set_xticks([0.5, 0.75, 1.0, 1.25])
    ax.set_xticklabels(["0.5", "0.75", "1", "1.25"])
    ax.set_xlabel("CoaR$_{0.95}$ / CaR$_{0.95}$")
    for T, st in HOR_STYLE.items():
        ax.plot([], [], ls="none", label=f"{T} yr", **st)
    ax.plot([], [], ls="none", marker="s", ms=3.2, mfc="white", mec=S.GREYS[0], mew=0.8, label="Registry, 100 yr")
    lg = ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=5.6, ncol=1, handletextpad=0.3,
                   labelspacing=0.3, borderaxespad=0.2, frameon=True, facecolor="white", edgecolor="none",
                   framealpha=1.0)
    lg.set_zorder(6)


def main():
    z = np.load(os.path.join(S.OUT, "01_lee_benchmark.npz"))
    recs = list(np.load(os.path.join(S.OUT, "02_store_types.npy"), allow_pickle=True))
    fig = plt.figure(figsize=(S.W2, 64 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1.05, 1.0), wspace=0.62, left=0.06, right=0.988, top=0.95,
                          bottom=0.15)
    ax = fig.add_subplot(gs[0])
    panel_a(ax, z["psi"])
    S.label(ax, "a", x=-0.27)
    ax = fig.add_subplot(gs[1])
    panel_b(ax, z)
    S.label(ax, "b", x=-0.25)
    ax = fig.add_subplot(gs[2])
    panel_c(ax, recs)
    S.label(ax, "c", x=-0.83)
    S.save(fig, "fig1_units")


if __name__ == "__main__":
    main()
