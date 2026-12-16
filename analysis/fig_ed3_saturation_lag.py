"""Extended Data Figure 3 under the fire-temperature convention lag (copy of fig_ed3_saturation.py, which stays the
cur version). Multipliers from out/09_warming_hazard_lag.npz (equal to 30b's mult|pilot|lag_*), ceiling shares
from out/10_saturating_lag.txt; the LANDFIRE rates and r0 do not depend on the convention (10_landfire_rates_lag
equals 10_landfire_rates, checked 2026-12-14). Panel b's axis is raised to 300 because the lag unbounded
multiplier of the 2080s is about 100-180. Output fig_ed3_saturation_lag.

Extended Data Figure 3 - Fuel ceilings of the fire hazard (10).
a  present-day stand-replacing fire rate of the pilot cells (r0: hazard model of the CDR article with the LANDFIRE
   replacement floor) against the LANDFIRE all-fire rate (ceiling A); line of equality
b  multiplier of the fire hazard against warming for the interannual response: unbounded, and logistic with
   ceilings A and B; median and 10th-90th percentiles over the cells
c  share of the cells at their ceiling in the 2080s (rate >= 0.9 x ceiling) for each response and ceiling
d  headroom of ceiling A over r0 per cell (map)
e  multiplier of the fire hazard in the 2080s under the interannual response with ceiling A (map)
Functions sat() and analog_ceiling() are those of 10_saturating.py (copied, so the figure needs no engine).
Inputs: out/10_landfire_rates_lag.npz, out/09_warming_hazard_lag.npz, out/m1_cells.csv, out/10_saturating_lag.txt,
MSD-data/analysis/out/wu/cox_hazard.npz
Output: paper/figures_draft/fig_ed3_saturation_lag.{pdf,png}
"""
import os
import re
import sys
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
import fig_coar_map as MP
plt = S.plt
RESP = ("interannual", "detrended", "trend-implied")


def analog_ceiling(tclim, rall, dT):
    warm = rall[tclim >= np.quantile(tclim, 0.95)]
    out = np.empty_like(rall)
    for i, t in enumerate(tclim + dT):
        k = np.abs(tclim - t) < 0.5
        out[i] = np.median(rall[k]) if k.sum() >= 10 else np.median(warm)
    return np.maximum(out, rall)


def sat(r0, b, dT, cap):
    c = np.maximum(cap, r0)
    return c / (1 + (c / r0 - 1) * np.exp(-b * dT))


def inputs():
    z = np.load(os.path.join(S.OUT, "10_landfire_rates_lag.npz"))
    rall = z["allfire"]
    r0 = np.load(os.path.join(MP.AN, "analysis", "out", "wu", "cox_hazard.npz"))["Cox_floor_fire"]
    tclim = pd.read_csv(os.path.join(S.OUT, "m1_cells.csv")).sort_values("cell").tclim.values
    t = open(os.path.join(S.OUT, "10_saturating_lag.txt"), encoding="utf-8").read()
    m = re.search(r"warming \(fire season, pilot\): 2030s ([0-9.]+) K, 2080s ([0-9.]+) K", t)
    dT = {"near": float(m.group(1)), "far": float(m.group(2))}
    z9 = np.load(os.path.join(S.OUT, "09_warming_hazard_lag.npz"))
    mult = {k: z9[f"mult_{k}"] for k in RESP}
    return r0, rall, tclim, dT, mult, t


def panel_a(ax, r0, rall):
    ax.loglog(100 * rall, 100 * r0, ls="none", marker="o", ms=1.6, color=S.CAT[0], alpha=0.45, mew=0, zorder=3)
    lim = (0.05, 30)
    ax.plot(lim, lim, color=S.INK2, lw=0.6, ls=(0, (3, 2)), zorder=2)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xticks([0.1, 1, 10])
    ax.set_xticklabels(["0.1", "1", "10"])
    ax.set_yticks([0.1, 1, 10])
    ax.set_yticklabels(["0.1", "1", "10"])
    ax.set_xlabel("Ceiling A, all-fire rate (% yr$^{-1}$)")
    ax.set_ylabel("Present rate $r_0$ (% yr$^{-1}$)")
    share = np.mean(r0 >= rall)
    ax.text(0.04, 0.96, f"{100 * share:.0f}% of cells\nabove ceiling A", transform=ax.transAxes, ha="left", va="top",
            fontsize=5.4, color=S.INK2)
    ax.text(12, 16, "equality", rotation=45, ha="center", va="bottom", fontsize=5.2, color=S.INK2,
            rotation_mode="anchor")
    ax.set_aspect("equal")


def panel_b(ax, r0, rall, tclim, dT, mult):
    b = np.log(np.maximum(mult["interannual"][1], 1e-9)) / dT["far"]
    grid = np.unique(np.r_[np.linspace(0, 3.5, 15), dT["far"]])
    kf = int(np.argmin(np.abs(grid - dT["far"])))
    capA = rall
    cur = {"Unbounded": [], "Ceiling A": [], "Ceiling B": []}
    for d in grid:
        capB = analog_ceiling(tclim, rall, d)
        cur["Unbounded"].append(np.exp(b * d))
        cur["Ceiling A"].append(sat(r0, b, d, capA) / r0)
        cur["Ceiling B"].append(sat(r0, b, d, capB) / r0)
    sty = {"Unbounded": (S.INK2, S.DASH[2]), "Ceiling A": (S.CAT[0], S.DASH[0]), "Ceiling B": (S.CAT[1], S.DASH[1])}
    for k, v in cur.items():
        v = np.array(v)
        med, lo, hi = np.median(v, 1), np.quantile(v, 0.1, 1), np.quantile(v, 0.9, 1)
        col, ls = sty[k]
        ax.fill_between(grid, lo, hi, color=col, alpha=0.15, lw=0, zorder=2)
        ax.plot(grid, med, color=col, ls=ls, lw=1.1, label=k, zorder=3)
        ax.plot([dT["far"]], [med[kf]], marker="o", ms=2.4, color=col, zorder=4)
        ax.annotate(f"{med[kf]:.1f}", (dT["far"], med[kf]), xytext=(-4, 2), textcoords="offset points",
                    ha="right", va="bottom", fontsize=5.2, color=S.INK2, path_effects=S.halo(1.2), zorder=5)
    ax.axvline(dT["far"], color=S.GREYS[2], lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    ax.text(dT["far"] - 0.05, 270, "2080s", ha="right", va="top", fontsize=5.2, color=S.INK2)
    ax.set_yscale("log")
    ax.set_ylim(0.9, 300)
    ax.set_yticks([1, 3, 10, 30, 100, 300])
    ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
    ax.set_xlim(0, 4.1)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("Warming of the pilot cells (K)")
    ax.set_ylabel("Fire hazard multiplier")
    ax.legend(loc="upper left", fontsize=5.4, handlelength=2.2, labelspacing=0.25, borderaxespad=0.1)


def panel_c(ax, txt):
    vals = {}
    for m in re.finditer(r"\n\s+([a-z\-]+), ceiling ([AB])\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+[0-9.]+\s+([0-9]+)%", txt):
        vals[(m.group(1), m.group(2))] = float(m.group(3))
    x = np.arange(len(RESP))
    w = 0.34
    for k, (cap, col, hatch) in enumerate((("A", S.CAT[0], ""), ("B", S.CAT[1], "////"))):
        v = [vals[(r, cap)] for r in RESP]
        ax.bar(x + (k - 0.5) * (w + 0.04), v, w, color=col, hatch=hatch, edgecolor="white", lw=0,
               label=f"Ceiling {cap}", zorder=3)
        for xx, vv in zip(x + (k - 0.5) * (w + 0.04), v):
            ax.text(xx, vv + 2, f"{vv:.0f}", ha="center", va="bottom", fontsize=5.4, color=S.INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(["Interannual", "Detrended", "Trend-implied"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Cells at the ceiling, 2080s (%)")
    ax.legend(loc="upper left", fontsize=5.4, handlelength=1.4, labelspacing=0.25, borderaxespad=0.1)
    return vals


def maps(fig, rects, r0, rall, dT, mult):
    lat, lon = MP.cells()
    b = np.log(np.maximum(mult["interannual"][1], 1e-9)) / dT["far"]
    mfA = sat(r0, b, dT["far"], rall) / r0
    head = np.maximum(rall, r0) / r0
    out = []
    for k, (rect, v, cmap, norm, lab, ticks) in enumerate((
            (rects[0], head, S.RED, LogNorm(1, 100), "Headroom of ceiling A\n(ceiling / present rate)",
             [1, 3, 10, 30, 100]),
            (rects[1], mfA, S.PURPLE, LogNorm(1, 20), "Fire hazard multiplier, 2080s\n(interannual, ceiling A)",
             [1, 2, 5, 10, 20]))):
        ax = MP.map_axes(fig, rect)
        MP.draw(ax, lat, lon, v, cmap, norm)
        MP.coordinates(ax, left=(k == 0), bottom=True)
        if k == 0:
            MP.scale_bar(ax)
        MP.names(ax, states=True, ocean=(k == 0))
        MP.colorbar(fig, ax, cmap, norm, lab, ticks=ticks, fmt=lambda t: f"{t:g}", dy=0.05, h=0.013,
                    extend="max")
        out.append(ax)
    print(f"headroom median {np.median(head):.1f}, multiplier 2080s ceiling A median {np.median(mfA):.2f} "
          f"(10-90% {np.quantile(mfA, .1):.2f}-{np.quantile(mfA, .9):.2f})")
    return out


def main():
    r0, rall, tclim, dT, mult, txt = inputs()
    fig = plt.figure(figsize=(S.W2, 112 * S.MM))
    gs = fig.add_gridspec(2, 2, width_ratios=(1, 1.15), height_ratios=(1, 0.8), wspace=0.42, hspace=0.45,
                          left=0.07, right=0.56, top=0.96, bottom=0.08)
    ax = fig.add_subplot(gs[0, 0])
    panel_a(ax, r0, rall)
    S.label(ax, "a", x=-0.38, y=1.0)
    ax = fig.add_subplot(gs[0, 1])
    panel_b(ax, r0, rall, tclim, dT, mult)
    S.label(ax, "b", x=-0.3, y=1.0)
    ax = fig.add_subplot(gs[1, :])
    vals = panel_c(ax, txt)
    S.label(ax, "c", x=-0.12, y=1.0)
    axm = maps(fig, [[0.6, 0.15, 0.19, 0.82], [0.8, 0.15, 0.19, 0.82]], r0, rall, dT, mult)
    S.label(axm[0], "d", x=-0.2, y=1.0)
    S.label(axm[1], "e", x=-0.06, y=1.0)
    print("at cap:", vals)
    S.save(fig, "fig_ed3_saturation_lag", raster=True)


if __name__ == "__main__":
    main()
