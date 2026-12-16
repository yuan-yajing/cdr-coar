"""Extended Data Figure 4 - Evidence for the soil-carbon and geological inputs (12).
a  cumulative leakage at 100 and 1,000 years (median and upper 5%) of the Storage Security Calculator as ported here
   against Table 1 of Alcalde et al. (2018), well-regulated offshore and onshore and poorly regulated onshore
b  probability that a soil-carbon practice is still kept against time for the settings S1-S4 (12: annual exit
   hazard h0 during a contract of tc years, then h1; S4 with a shared lognormal multiplier, sigma 0.5), with the
   persistence of cover crops in the Census of Agriculture (operations with cover crops in 2012 that report them in
   2017 and 2022, ERS EIB-293)
c  exceedance probability of the cooling loss of stand-alone soil carbon on the pilot cells over 100 years (S1, S2)
   and of onshore geological storage (poorly and well regulated), % of the contracted cooling; markers at CoaR95
Inputs: out/12_soil_geo.txt, out/fig_cache/portfolio_cells.npz (tools_fig_cache.py)
Output: paper/figures_draft/fig_ed4_soilgeo.{pdf,png}
"""
import os
import re
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
plt = S.plt

SOIL = {"S1": dict(h0=0.01, h1=0.01, tc=0, sig=0.0), "S2": dict(h0=0.01, h1=0.12, tc=20, sig=0.0),
        "S3": dict(h0=0.12, h1=0.12, tc=0, sig=0.0), "S4": dict(h0=0.01, h1=0.12, tc=20, sig=0.5)}
CENSUS = [(5, 48.0), (10, 27.0)]
SCEN = [("offshore WR", "Offshore, well regulated", "o", S.CAT[0]),
        ("onshore WR", "Onshore, well regulated", "s", S.CAT[2]),
        ("onshore PR", "Onshore, poorly regulated", "^", S.CAT[1])]


def alcalde():
    t = open(os.path.join(S.OUT, "12_soil_geo.txt"), encoding="utf-8").read()
    out = {}
    for m in re.finditer(r"\n\s+(offshore WR|onshore WR|onshore PR)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+"
                         r"([0-9.]+)", t):
        out[(m.group(1), int(m.group(2)))] = tuple(float(m.group(k)) for k in (3, 4, 5, 6))
    return out


def survival(h0, h1, tc, sig, T=100, n=20000):
    """Share of practices kept after t years (07/12 semantics: discrete annual exit hazard)."""
    h = np.where(np.arange(T) < tc, h0, h1)
    if sig == 0:
        return np.r_[1.0, np.cumprod(1 - h)]
    m = np.exp(sig * np.random.default_rng(12).standard_normal(n) - sig * sig / 2)
    s = np.cumprod(1 - np.minimum(h[None, :] * m[:, None], 0.999), axis=1).mean(0)
    return np.r_[1.0, s]


def panel_a(ax, d):
    lim = (0.02, 40)
    ax.plot(lim, lim, color=S.INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for key, lab, mk, col in SCEN:
        for yr, fill in ((100, True), (1000, False)):
            p50, a50, p95, a95 = d[(key, yr)]
            ax.plot([a50, a95], [p50, p95], ls="none", marker=mk, ms=3.6, color=col, mfc=col if fill else "white",
                    mec=col, mew=0.8, zorder=3)
            ax.plot([a50, a95], [p50, p95], color=col, lw=0.5, alpha=0.6, zorder=2)
    for key, lab, mk, col in SCEN:
        ax.plot([], [], ls="none", marker=mk, ms=3.6, color=col, label=lab)
    ax.plot([], [], ls="none", marker="o", ms=3.6, color=S.INK2, label="100 years")
    ax.plot([], [], ls="none", marker="o", ms=3.6, mfc="white", mec=S.INK2, mew=0.8, label="1,000 years")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ticks = [0.1, 1, 10]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0.1", "1", "10"])
    ax.set_yticks(ticks)
    ax.set_yticklabels(["0.1", "1", "10"])
    ax.set_xlabel("Alcalde et al., Table 1 (% of injected)")
    ax.set_ylabel("This port (% of injected)")
    ax.text(0.97, 0.04, "median and upper 5%\nof each scenario, joined", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=5.2, color=S.INK2)
    ax.legend(loc="upper left", fontsize=5.2, handletextpad=0.2, labelspacing=0.25, borderaxespad=0.1)
    ax.set_aspect("equal")


def panel_b(ax):
    t = np.arange(101)
    for k, (nm, p) in enumerate(SOIL.items()):
        st = S.style_series(k)
        lab = {"S1": "S1, 1% yr$^{-1}$", "S2": "S2, 1% for 20 yr, then 12%", "S3": "S3, 12% yr$^{-1}$",
               "S4": "S4, as S2, shared multiplier"}[nm]
        ax.plot(t, 100 * survival(**p), color=st["color"], ls=st["linestyle"], lw=1.1, label=lab, zorder=3)
    ax.plot([c[0] for c in CENSUS], [c[1] for c in CENSUS], ls="none", marker="D", ms=3.4, color=S.INK, zorder=4,
            label="Census, cover crops (2012 cohort)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 103)
    ax.set_xlabel("Years since the practice started")
    ax.set_ylabel("Practice still kept (%)")
    ax.legend(loc="upper right", fontsize=5.2, handlelength=2.2, labelspacing=0.25, borderaxespad=0.1)


def panel_c(ax, z):
    # direct labels with CoaR95: the markers sit too close on the 95% line for numbers beside them, and the curves
    # leave no room for a legend box
    cases = [("soil_S1", S.CAT[3], S.DASH[0]), ("soil_S2", S.CAT[3], S.DASH[1]), ("onshore_PR", S.CAT[1], S.DASH[0]),
             ("onshore_WR", S.CAT[2], S.DASH[1])]
    q = {}
    for key, col, ls in cases:
        x = np.sort(100 * z[key])
        p = 1 - np.arange(1, len(x) + 1) / len(x)
        q[key] = np.quantile(100 * z[key], 0.95)
        ax.step(x, np.maximum(p, 1e-4), where="post", color=col, ls=ls, lw=1.0, zorder=3)
        ax.plot([q[key]], [0.05], marker="o", ms=3.0, color=col, zorder=4)
    kw = dict(fontsize=5.2, color=S.INK2, va="center", linespacing=1.15, path_effects=S.halo(1.2), zorder=5)
    ax.text(0.13, 0.78, f"Onshore, well\nregulated ({q['onshore_WR']:.1f}%)", ha="left", **kw)
    ax.text(5.0, 0.3, f"Onshore, poorly\nregulated ({q['onshore_PR']:.0f}%)", ha="right", **kw)
    ax.text(27, 0.9, f"Soil carbon\nS1 ({q['soil_S1']:.0f}%), solid\nS2 ({q['soil_S2']:.0f}%), dashed", ha="right",
            **kw)
    ax.axhline(0.05, color=S.GREYS[2], lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 100)
    ax.set_xticks([0.01, 0.1, 1, 10, 100])
    ax.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Cooling loss over 100 years (% of contract)")
    ax.set_ylabel("Probability of a larger loss")
    ax.text(0.012, 0.075, "95% level;\ndots: CoaR$_{0.95}$", ha="left", va="bottom", fontsize=5.2, color=S.INK2,
            linespacing=1.15)


def main():
    d = alcalde()
    z = np.load(os.path.join(S.CACHE, "portfolio_cells.npz"))
    fig = plt.figure(figsize=(S.W2, 62 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1.1, 1.1), wspace=0.42, left=0.083, right=0.99, top=0.95,
                          bottom=0.17)
    ax = fig.add_subplot(gs[0])
    panel_a(ax, d)
    S.label(ax, "a", x=-0.36)
    ax = fig.add_subplot(gs[1])
    panel_b(ax)
    S.label(ax, "b", x=-0.22)
    ax = fig.add_subplot(gs[2])
    panel_c(ax, z)
    S.label(ax, "c", x=-0.22)
    for nm, p in SOIL.items():
        s = survival(**p)
        print(f"{nm}: kept at 5/10/100 yr {100 * s[5]:.1f} / {100 * s[10]:.1f} / {100 * s[100]:.1f}%, "
              f"mean years kept {s[1:].sum():.1f}")
    S.save(fig, "fig_ed4_soilgeo")


if __name__ == "__main__":
    main()
