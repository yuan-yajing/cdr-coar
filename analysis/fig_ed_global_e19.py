"""Extended Data Fig. 1 of the article, redrawn to the figure standard of the article (new script; fig_ed5_global.py and
fig_coar_map_global.py are untouched and only imported).

Standard: the Nature-series checklist given on 2026-11-28 (no title in the file; no text over colour or over other
text; bold lowercase panel labels; 600 dpi for figures with maps; colour bars readable in greyscale), the shaded-colour
map recipe given on 2026-12-09 (global Robinson map, data colour multiplied by a real hillshade, blue ocean, cream land
without data, colour bar from the pure colour map and norm, horizontal, labelled with the unit), outward latitude and
longitude ticks (2026-12-02), and no value labels for numbers the axes already show.
  projection  Robinson, central meridian 0, 180 W-180 E and 56 S-80 N (the latitude band of the forest data)
  DEM         ETOPO 2022, every 24th point of the 15 arc-second model (0.1 degree, 60 S-80 N)
  hillshade   LightSource(azdeg=315, altdeg=45), vertical exaggeration 12, on the 0.1-degree grid with the true
              east-west spacing of each row; the normals of the whole grid are shaded in one call, so the min-max
              normalisation of shade_normals is global (shading by latitude blocks would band the relief)
  colour      rgb = cmap(norm(v)) x (0.40 + 0.60 hillshade); land without data cream #FFF4DE x the same factor;
              ocean #9EC5E8
  land        elevation > 0, plus ground at or below sea level inside the GISCO country polygons (Qattara, Lake Eyre,
              deep lake beds); below sea level outside them is water (Caspian and Black Sea, which the 0.1-degree
              grid cuts off from the ocean)
  data        the 0.5-degree cells, sampled onto the display grid by nearest cell and not smoothed (the recipe's
              Gaussian smoothing is left out, as in the regional maps, because each cell is a computed value)
  colours     panel c takes the green ramp: the blue ramp of fig_ed5_global.py has the ocean blue in its middle
  panel d     the curves of fig_ed5_global.panel_d; legend moved to the empty upper left and the pilot label to the
              empty lower right with a leader, so that no text lies on a curve
Inputs: out/20_global_coar.npz; MSD-data/dem/etopo2022_6min_global.nc; MSD-data/effis/gisco/
        CNTR_RG_10M_2020_4326.geojson; Natural Earth 1:50m coastline (local cartopy data).
Cache: out/fig_cache/map_global_rob_base.npz.   Output: paper/figures_draft/fig_ed_global_e19.pdf and .png (600 dpi).
Run: python -I fig_ed_global_e19.py    (reads downloaded files, so isolated mode; the user site is appended below)
"""
import os
import sys

USER_SITE = r"C:\Users\DELL\AppData\Roaming\Python\Python312\site-packages"
if USER_SITE not in sys.path:
    sys.path.append(USER_SITE)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:                       # -I drops the script directory; the style modules live next to it
    sys.path.insert(0, HERE)
import numpy as np                             # noqa: E402
import matplotlib.pyplot as plt                # noqa: E402
import cartopy.crs as ccrs                     # noqa: E402
from matplotlib.colors import LightSource, LogNorm, Normalize, to_rgb   # noqa: E402
from matplotlib.ticker import FuncFormatter    # noqa: E402
import fig_coar_style as S                     # noqa: E402
import fig_coar_map_global as MG               # noqa: E402
import fig_ed5_global as G                     # noqa: E402

AN = "C:/Users/DELL/Desktop/MSD-data"
DEM = os.path.join(AN, "dem", "etopo2022_6min_global.nc")
GISCO = MG.GISCO
PC = ccrs.PlateCarree()
ROB = ccrs.Robinson(central_longitude=0.0)
EXT_LL = MG.EXT_LL                             # (-180, 180, -56, 80)
NX = 2400                                      # display pixels across the map (about 690 per inch at 81 mm)
VE = 12.0
OCEAN, CREAM = to_rgb("#9EC5E8"), to_rgb("#FFF4DE")
COAST = "#3a3a3a"
XLOCS, YLOCS = (-120, -60, 0, 60, 120), (-30, 0, 30, 60)
BASE = os.path.join(S.CACHE, "map_global_rob_base.npz")


def _grid():
    """Display grid in projected metres (rows from the north), the lon/lat of every pixel and which pixels lie
    inside the Robinson outline (checked by projecting the pixel lon/lat back)."""
    P = ROB.transform_points(PC, np.array([EXT_LL[0], EXT_LL[1], 0.0, 0.0]),
                             np.array([0.0, 0.0, EXT_LL[2], EXT_LL[3]]))
    x0, x1, y0, y1 = P[0, 0], P[1, 0], P[2, 1], P[3, 1]
    ny = int(round(NX * (y1 - y0) / (x1 - x0)))
    X, Y = np.meshgrid(np.linspace(x0, x1, NX), np.linspace(y1, y0, ny))
    ll = PC.transform_points(ROB, X, Y)
    LON, LAT = ll[..., 0], ll[..., 1]
    px, py = (x1 - x0) / (NX - 1), (y1 - y0) / (ny - 1)
    with np.errstate(invalid="ignore"):
        back = ROB.transform_points(PC, np.nan_to_num(LON), np.nan_to_num(LAT))
        inside = (np.isfinite(LON) & np.isfinite(LAT) & (np.abs(LON) <= 180.0)
                  & (np.hypot(back[..., 0] - X, back[..., 1] - Y) < 0.5 * px))
    ext = np.array([x0 - px / 2, x1 + px / 2, y0 - py / 2, y1 + py / 2])
    return ext, LON, LAT, inside, px


def _relief():
    """ETOPO 2022 at 0.1 degree (rows from the north) and its hillshade, 0..1."""
    import xarray as xr
    d = xr.open_dataset(DEM)
    z, lat, lon = d["z"].values.astype(float), d["latitude"].values, d["longitude"].values
    d.close()
    if lat[0] < lat[-1]:
        z, lat = z[::-1], lat[::-1]
    nan = ~np.isfinite(z)
    z = np.where(nan, -1.0, z)                 # the one missing row (60 S) is open sea
    dy = abs(lat[1] - lat[0]) * 2 * np.pi * 6371.0e3 / 360.0
    dx = dy * np.maximum(np.cos(np.deg2rad(lat)), 0.05)
    gy, gx = np.gradient(VE * z)
    e_dy, e_dx = gy / (-dy), gx / dx[:, None]  # image convention, as LightSource.hillshade (dy enters negative)
    n = np.stack([-e_dx, -e_dy, np.ones_like(z)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    hs = LightSource(azdeg=315, altdeg=45).shade_normals(n)
    print(f"DEM {z.shape[1]} x {z.shape[0]}, missing {int(nan.sum())} values; hillshade median {np.median(hs):.3f}",
          flush=True)
    return z, lat, lon, hs


def _land(z, lat, lon):
    """Elevation > 0, plus ground at or below sea level inside the GISCO country polygons."""
    import pyogrio
    import shapely
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    res = float(abs(lon[1] - lon[0]))
    _, _, wkb, _ = pyogrio.raw.read(GISCO, columns=["CNTR_ID"])
    geoms = [g for g in shapely.from_wkb(wkb) if g is not None]
    poly = rasterize(((g, 1) for g in geoms), out_shape=z.shape, fill=0, dtype="uint8",
                     transform=from_origin(float(lon[0]) - res / 2, float(lat[0]) + res / 2, res, res)) > 0
    land = (z > 0) | poly
    print(f"land: elevation > 0 {np.mean(z > 0):.2%} of the DEM grid; added below sea level inside the polygons "
          f"{int((poly & (z <= 0)).sum()):,} px; above sea level outside them {int(((z > 0) & ~poly).sum()):,} px",
          flush=True)
    return land


def base():
    """Display grid (extent in m, pixel lon/lat, inside mask), hillshade and land mask on it; cached."""
    if os.path.exists(BASE):
        z = np.load(BASE)
        return z["ext"], z["lon"], z["lat"], z["inside"], z["hs"], z["land"]
    zz, la, lo, hs0 = _relief()
    land0 = _land(zz, la, lo)
    ext, LON, LAT, inside, px = _grid()
    res = float(abs(lo[1] - lo[0]))
    i = np.clip(np.rint((la[0] - np.nan_to_num(LAT)) / res).astype(int), 0, len(la) - 1)
    j = np.clip(np.rint((np.nan_to_num(LON) - lo[0]) / res).astype(int), 0, len(lo) - 1)
    hs = np.where(inside, hs0[i, j], np.nan).astype(np.float32)
    land = inside & land0[i, j]
    os.makedirs(S.CACHE, exist_ok=True)
    np.savez_compressed(BASE, ext=ext, lon=LON.astype(np.float32), lat=LAT.astype(np.float32), inside=inside,
                        hs=hs, land=land)
    print(f"display grid {LON.shape[1]} x {LON.shape[0]} px of {px / 1e3:.1f} km; inside the outline "
          f"{inside.mean():.1%}; land {land.sum() / inside.sum():.1%} of the inside", flush=True)
    return ext, LON.astype(np.float32), LAT.astype(np.float32), inside, hs, land


def shaded_image(lat, lon, v, cmap, norm):
    """RGBA display image: data colour x (0.40 + 0.60 hillshade), cream x the same factor on land without data,
    blue ocean, transparent outside the outline. Values beyond the norm take its end colours (as the colour bars
    with extensions); the ocean, from the DEM, is drawn over any cell that reaches into it."""
    ext, LON, LAT, inside, hs, land = base()
    dla, dlo = float(lat[1] - lat[0]), float(lon[1] - lon[0])
    i = np.rint((np.nan_to_num(LAT) - lat[0]) / dla).astype(int)
    j = np.rint((np.nan_to_num(LON) - lon[0]) / dlo).astype(int)
    ok = inside & (i >= 0) & (i < len(lat)) & (j >= 0) & (j < len(lon))
    vp = np.full(LAT.shape, np.nan)
    vp[ok] = v[i[ok], j[ok]]
    have = np.isfinite(vp)
    vv = np.where(have, np.clip(vp, norm.vmin, norm.vmax), norm.vmin)
    fac = 0.40 + 0.60 * np.nan_to_num(hs, nan=1.0)
    out = np.zeros(LAT.shape + (4,))
    out[..., :3] = np.clip(np.asarray(cmap(norm(vv)))[..., :3] * fac[..., None], 0, 1)
    nod = land & ~have
    out[nod, :3] = np.clip(np.array(CREAM)[None, :] * fac[nod][:, None], 0, 1)
    out[inside & ~land, :3] = OCEAN
    out[inside, 3] = 1.0
    return ext, out, int((have & land).sum())


def map_axes(fig, rect):
    ax = fig.add_axes(rect, projection=ROB)
    ax.set_extent(EXT_LL, crs=PC)
    ax.spines["geo"].set_visible(False)        # the frame is drawn as the outline of the lon-lat band (frame())
    ax.patch.set_visible(False)
    return ax


def frame(ax, lw=0.45):
    lo0, lo1, la0, la1 = EXT_LL
    n = 200
    xs = np.r_[np.linspace(lo0, lo1, n), np.full(n, lo1), np.linspace(lo1, lo0, n), np.full(n, lo0)]
    ys = np.r_[np.full(n, la0), np.linspace(la0, la1, n), np.full(n, la1), np.linspace(la1, la0, n)]
    P = ROB.transform_points(PC, xs, ys)
    ax.plot(P[:, 0], P[:, 1], color=S.INK2, lw=lw, transform=ax.transData, clip_on=False, zorder=8)


def draw(ax, lat, lon, v, cmap, norm):
    ext, img, n = shaded_image(lat, lon, v, cmap, norm)
    ax.imshow(img, extent=[float(e) for e in ext], transform=ROB, origin="upper", interpolation="nearest", zorder=0)
    ax.set_extent(EXT_LL, crs=PC)
    ax.coastlines(resolution=MG.COAST_RES, color=COAST, linewidth=0.25, zorder=3)
    frame(ax)
    return n


def coordinates(ax, left=True, bottom=True):
    """Latitude labels on the left edge, longitude labels on the bottom edge, and outward ticks where the
    meridians and parallels meet these edges (ticks also where the labels are left out)."""
    gl = ax.gridlines(crs=PC, draw_labels=True, xlocs=list(XLOCS), ylocs=list(YLOCS), linewidth=0,
                      x_inline=False, y_inline=False, rotate_labels=False, xpadding=3.2, ypadding=3.2)
    gl.top_labels = gl.right_labels = False
    gl.left_labels, gl.bottom_labels = left, bottom
    gl.xlabel_style = gl.ylabel_style = dict(size=5.5, color=S.INK2)
    tick = dict(color=S.INK2, ls="none", ms=2.2, mew=0.5, transform=ax.transData, clip_on=False, zorder=8)
    for lo in XLOCS:                           # meridian meets the bottom edge
        x, y = ROB.transform_point(lo, EXT_LL[2], PC)
        ax.plot([x], [y], marker=3, **tick)
    for la in YLOCS:                           # parallel meets the curved left edge
        x, y = ROB.transform_point(EXT_LL[0], la, PC)
        ax.plot([x], [y], marker=0, **tick)
    ax.set_extent(EXT_LL, crs=PC)
    return gl


def pilot(ax):
    """Outline of the pilot region, without a text label: the caption names it ("outline, the pilot region"), and
    any label inside the map would lie on the data colour or the ocean fill."""
    MG.box(ax, G.PILOT_LL, color=S.INK, lw=0.6)


def panel_map(fig, rect, d, field, cmap, norm, text, ticks, fmt, letter, lx, left=True, boxed=False, ext="neither"):
    ax = map_axes(fig, rect)
    n = draw(ax, d["lat"], d["lon"], d[field], cmap, norm)
    coordinates(ax, left=left, bottom=True)
    if boxed:
        pilot(ax)
    MG.colorbar(fig, ax, cmap, norm, text, ticks=ticks, fmt=fmt, dy=DY, h=HB, extend=ext)
    S.label(ax, letter, x=lx, y=1.0)
    v = d[field][np.isfinite(d[field])]
    print(f"panel {letter}: {v.size:,} cells with a value, {n:,} display pixels coloured; below the scale "
          f"{np.mean(v < norm.vmin):.1%}, above {np.mean(v > norm.vmax):.1%}", flush=True)
    return ax


def panel_d(ax, d):
    """The curves of fig_ed5_global.panel_d (median discount in bins of the reversal probability, by biome); the
    legend sits in the empty upper left and the pilot label in the empty lower right, joined to its star."""
    ok = np.isfinite(d["disc"]) & np.isfinite(d["el_mass"])
    for n, b in enumerate(G.SHOW):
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
                marker=S.MARK[n % len(S.MARK)], ms=2.2, mew=0, label=G.BIOME_NAME.get(b, str(b)))
    # the article's pilot portfolio under the process response (10_saturating.txt: E[mass] 57.8 %, discount 0.593)
    ax.plot([57.8], [0.593], marker="*", ms=6.0, color=S.INK, mew=0, zorder=6, ls="none")
    ax.annotate("Pilot of this article\n(process response)", (57.8, 0.593), xytext=(0.985, 0.075),
                textcoords="axes fraction", ha="right", va="bottom", fontsize=5.5, color=S.INK, zorder=6,
                linespacing=1.05, arrowprops=dict(arrowstyle="-", color=S.INK2, lw=0.4, shrinkA=1.0, shrinkB=2.5))
    ax.axhline(1.0, color=S.MUTED, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.text(0.015, 0.995, "Proposition 1 bound", transform=ax.transAxes, fontsize=5.5, color=S.MUTED,
            ha="left", va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.05, 100)
    ax.set_ylim(0.4, 1.04)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}"))
    ax.set_xlabel("Probability of a reversal within the century (%)")
    ax.set_ylabel("Cooling discount,\nE[cooling loss] / E[mass loss]")
    lg = ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.905), ncol=1, fontsize=5.5, handlelength=2.2,
                   labelspacing=0.25, borderpad=0.2, handletextpad=0.5, frameon=False)
    lg.set_zorder(6)


FIG_H = 112.0                                  # mm; the layout below is in mm and converted to figure fractions
DY, HB = 5.6 / FIG_H, 2.0 / FIG_H              # gap between a map and its colour bar, bar height


def main():
    d = G.data()
    P = ROB.transform_points(PC, np.array([EXT_LL[0], EXT_LL[1], 0.0, 0.0]), np.array([0.0, 0.0, EXT_LL[2], EXT_LL[3]]))
    AR = (P[3, 1] - P[2, 1]) / (P[1, 0] - P[0, 0])          # height / width of the Robinson band
    W = S.W2 / S.MM                                           # 183 mm

    def rect(x_mm, w_mm, top_mm, h_mm=None):
        h_mm = w_mm * AR if h_mm is None else h_mm
        return [x_mm / W, (top_mm - h_mm) / FIG_H, w_mm / W, h_mm / FIG_H]

    print(f"Robinson band height/width {AR:.4f}; map {81.4:.1f} x {81.4 * AR:.1f} mm", flush=True)
    fig = plt.figure(figsize=(S.W2, FIG_H * S.MM))
    panel_map(fig, rect(7.3, 81.4, 108.5), d, "r0", S.RED, LogNorm(1e-4, 1e-1),
              "Natural-disturbance rate\n(share of canopy per year)",
              [1e-4, 1e-3, 1e-2, 1e-1], lambda t: f"{100 * t:g}%", "a", -0.075, left=True, boxed=True, ext="both")
    panel_map(fig, rect(99.7, 81.4, 108.5), d, "coar_div", S.PURPLE, Normalize(0, 1),
              "$\\mathrm{CoaR}_{0.95}$ of a regional portfolio\n(share of contracted cooling)",
              [0, 0.25, 0.5, 0.75, 1.0], lambda t: f"{100 * t:g}%", "b", -0.075, left=False)
    panel_map(fig, rect(7.3, 81.4, 54.5), d, "disc", S.GREEN, Normalize(0.45, 0.85),
              "Cooling discount,\nE[cooling loss] / E[mass loss]",
              [0.5, 0.6, 0.7, 0.8], lambda t: f"{t:g}", "c", -0.075, left=True, ext="max")
    axd = fig.add_axes(rect(114.0, 66.0, 52.5, 41.0))
    panel_d(axd, d)
    S.label(axd, "d", x=-0.235, y=1.0 + 2.0 / 41.0)
    S.save(fig, "fig_ed_global_e19", raster=True)


if __name__ == "__main__":
    main()
