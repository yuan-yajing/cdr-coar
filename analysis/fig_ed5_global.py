"""Extended Data Fig. 5 (new figure, new script) - the global picture behind the regional analysis.

a  Present-day rate of stand-replacing natural disturbance of forest, per 0.5 degree (GFC v1.10 loss attributed
   to wildfire and other natural disturbance by the Sims et al. drivers, 2001-2022, as a share of the canopy per
   year), with the pilot region outlined.
b  CoaR_0.95 of a century afforestation contract held as a portfolio spread over the cells of a region, in per
   cent of the contracted cooling (20_global_coar.py).
c  The cooling discount: the expected lost share of contracted cooling over the expected lost share of
   contracted stock, cell by cell. Proposition 1 bounds it at one; the article measures 0.52-0.76 on the
   simulated forests of Lee et al., and this panel is the same ratio computed globally from observed rates.
d  The discount against the reversal probability, by biome, with the article's regional values marked, which
   shows that the discount is set by WHEN reversals occur and not by how likely they are.

Inputs: out/20_global_coar.npz (run 20_global_coar.py first), out/02_store_types.npz (the article's stores).
Output: paper/figures_draft/fig_ed5_global.pdf and .png (600 dpi: the figure contains maps).
Run: python -E -P fig_ed5_global.py        (cartopy, pyogrio, rasterio are in the user site)
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:                       # -P drops the script directory; the style modules live next to it
    sys.path.insert(0, HERE)
import fig_coar_style as S                     # noqa: E402
import fig_coar_map_global as MG               # noqa: E402
PILOT_LL = (-124.9, -116.4, 32.4, 49.1)        # the frame of the regional maps (fig_coar_map.EXT_LL)
BIOME_NAME = {1: "Tropical moist broadleaf", 2: "Tropical dry broadleaf", 3: "Tropical conifer",
              4: "Temperate broadleaf", 5: "Temperate conifer", 6: "Boreal forest / taiga",
              7: "Tropical grassland", 8: "Temperate grassland", 9: "Flooded grassland",
              10: "Montane grassland", 11: "Tundra", 12: "Mediterranean", 13: "Desert", 14: "Mangrove"}
SHOW = (6, 12, 5, 11, 4, 1)                    # biomes drawn in panel d, most at risk first


def data():
    z = np.load(os.path.join(S.OUT, "20_global_coar.npz"))
    d = {k: z[k] for k in z.files}
    for k in ("r0", "el_cool", "el_mass", "coar_div", "coar1", "coes1", "mult_far", "biome"):
        d[k] = np.where(d["forest"], d[k], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        d["disc"] = d["el_cool"] / d["el_mass"]
    d["disc"] = np.where(d["el_mass"] > 1e-4, d["disc"], np.nan)      # undefined where nothing is ever lost
    return d


def panel_map(fig, rect, d, field, cmap, norm, text, ticks, fmt, letter, lx, left=True, boxed=False):
    ax = MG.map_axes(fig, rect)
    MG.draw(ax, d["lat"], d["lon"], d[field], cmap, norm)
    MG.coordinates(ax, left=left, bottom=True)
    if boxed:
        MG.box(ax, PILOT_LL, color=S.CAT[1], lw=0.8, label="Pilot")
    MG.colorbar(fig, ax, cmap, norm, text, ticks=ticks, fmt=fmt, dy=0.035, h=0.013,
                extend="both" if field == "r0" else "neither")
    S.label(ax, letter, x=lx, y=1.0)
    return ax


def panel_d(ax, d):
    """The cooling discount against the reversal probability, by biome; the article's stores marked."""
    ok = np.isfinite(d["disc"]) & np.isfinite(d["el_mass"])
    for n, b in enumerate(SHOW):
        k = ok & (d["biome"] == b)
        if k.sum() < 20:
            continue
        x, y = d["el_mass"][k], d["disc"][k]
        o = np.argsort(x)
        x, y = x[o], y[o]
        q = np.linspace(0, len(x), min(13, max(4, len(x) // 40)) + 1).astype(int)
        xm = np.array([x[a:b2].mean() for a, b2 in zip(q[:-1], q[1:]) if b2 > a])
        ym = np.array([np.median(y[a:b2]) for a, b2 in zip(q[:-1], q[1:]) if b2 > a])
        ax.plot(100 * xm, ym, color=S.CAT[n % len(S.CAT)], ls=S.DASH[n % len(S.DASH)], lw=0.9,
                marker=S.MARK[n % len(S.MARK)], ms=2.2, mew=0, label=BIOME_NAME.get(b, str(b)))
    # the article's pilot portfolio under the process response (10_saturating.txt: E[mass] 57.8 %, discount 0.593)
    ax.plot([57.8], [0.593], marker="*", ms=6.0, color=S.INK, mew=0, zorder=6)
    ax.annotate("Pilot of this article\n(process response)", (57.8, 0.593), textcoords="offset points",
                xytext=(-7, -2), ha="right", va="top", fontsize=5.2, color=S.INK, zorder=6,
                linespacing=1.05, path_effects=S.halo(1.6))
    ax.axhline(1.0, color=S.MUTED, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.text(0.015, 0.995, "Proposition 1 bound", transform=ax.transAxes, fontsize=5.5, color=S.MUTED,
            ha="left", va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.05, 100)
    ax.set_ylim(0.4, 1.04)
    ax.set_xlabel("Probability of a reversal within the century (%)")
    ax.set_ylabel("Cooling discount, E[cooling loss] / E[mass loss]")
    lg = ax.legend(loc="lower left", bbox_to_anchor=(-0.005, -0.015), ncol=2, fontsize=5.2, handlelength=1.9,
                   labelspacing=0.22, columnspacing=0.8, borderpad=0.25, handletextpad=0.4,
                   frameon=True, framealpha=0.92, edgecolor="none", facecolor="white")
    lg.set_zorder(6)


def main():
    d = data()
    k = d["forest"] & np.isfinite(d["coar_div"])
    w = np.cos(np.deg2rad(d["lat"]))[:, None] * np.ones((1, len(d["lon"])))
    print(f"forest cells {int(k.sum()):,}; rate median {100 * np.nanmedian(d['r0'][k]):.3f} %/yr; "
          f"CoaR_div median {100 * np.nanmedian(d['coar_div'][k]):.1f} %, area-weighted mean "
          f"{100 * np.sum(d['coar_div'][k] * w[k]) / np.sum(w[k]):.1f} %")
    kk = np.isfinite(d["disc"])
    print(f"cooling discount: median {np.nanmedian(d['disc'][kk]):.3f}, 10-90% "
          f"{np.nanpercentile(d['disc'][kk], 10):.3f}-{np.nanpercentile(d['disc'][kk], 90):.3f}, "
          f"above 1: {100 * np.mean(d['disc'][kk] > 1):.2f} % of cells")

    # the Equal Earth frame has height / width = 0.4283 (tools_ee_aspect.py), so every map rect is sized to it
    # exactly; otherwise cartopy letterboxes the map inside the rect and the figure loses printed width.
    FIG_H = 150 * S.MM
    AR = 0.4283

    def maprect(x, w, ytop):
        """Rect of a map panel of fractional width w whose TOP edge sits at ytop, in figure coordinates."""
        h = w * S.W2 * AR / FIG_H
        return [x, ytop - h, w, h]

    fig = plt.figure(figsize=(S.W2, FIG_H))
    panel_map(fig, maprect(0.040, 0.445, 0.970), d, "r0", S.RED, LogNorm(1e-4, 1e-1),
              "Natural-disturbance rate\n(share of canopy per year)",
              [1e-4, 1e-3, 1e-2, 1e-1], lambda t: f"{100 * t:g}%", "a", -0.068, left=True, boxed=True)
    panel_map(fig, maprect(0.545, 0.445, 0.970), d, "coar_div", S.PURPLE, Normalize(0, 1),
              "$\\mathrm{CoaR}_{0.95}$ of a regional portfolio\n(share of contracted cooling)",
              [0, 0.25, 0.5, 0.75, 1.0], lambda t: f"{100 * t:g}%", "b", -0.068, left=False)
    panel_map(fig, maprect(0.040, 0.445, 0.545), d, "disc", S.SEQ, Normalize(0.45, 0.85),
              "Cooling discount,\nE[cooling loss] / E[mass loss]",
              [0.5, 0.6, 0.7, 0.8], lambda t: f"{t:g}", "c", -0.068, left=True)
    axd = fig.add_axes([0.620, 0.085, 0.365, 0.350])
    panel_d(axd, d)
    S.label(axd, "d", x=-0.175, y=1.0)
    S.save(fig, "fig_ed5_global", raster=True)


if __name__ == "__main__":
    main()
