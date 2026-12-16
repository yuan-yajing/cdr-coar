"""Shaded-colour maps of the pilot region (recipe of 2026-12-09, adapted to a regional map).

Recipe: a data field drawn as colour multiplied by a real topographic hillshade, so that both the variable and the
relief are visible, a blue ocean, cream land where there is no data, and a colour bar built from the pure colour map
and norm (not from the shaded image), horizontal, labelled with the unit.
  DEM        ETOPO 2022 (local copy, 30 arc-seconds, 31.5-49.6 N, 126-115.5 W; ../dem/etopo2022_30s_uswest.nc)
  hillshade  LightSource(azdeg=315, altdeg=45).hillshade(z, vert_exag=VE, dx, dy), values 0..1
  colour     rgba = cmap(norm(v)); fac = 0.40 + 0.60 hillshade; shaded = clip(rgb * fac, 0, 1)
  fill       land without data: cream #FFF4DE x fac; ocean (elevation <= 0): blue #9EC5E8
  smoothing  optional Gaussian (sigma in cells) of the data before colouring, NaN restored afterwards
Adaptations (the pilot is three US states at 1/6 degree, not a global field):
  projection Albers equal-area for the pilot (as the maps of the previous article) instead of global Robinson;
  grid       the hillshade is computed on the display grid of the map (pixel size in metres) and the 1/6-degree
             data are sampled onto it (nearest cell), instead of regridding the hillshade onto the coarse data grid,
             which would leave about 20 relief pixels per cell side unused;
  smoothing  normalised (values and weights smoothed separately over the data cells), so that the edge of the
             cells does not bleed towards zero; default off, because each cell is a decision unit of the programme;
  land       elevation > 0 plus enclosed depressions that do not reach the edge of the grid (Death Valley, Salton
             Trough), which the plain elevation mask would draw as ocean;
  outlines   coast and national borders from the GISCO 1:10 million country polygons, state borders from the
             Census 1:500,000 counties (shared edges only), both local files (no download).
The display image is built rows-north-first (image convention of LightSource and of origin="upper").
"""
import os
import itertools
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
from pyproj import Transformer
from matplotlib.colors import LightSource, to_rgb
from scipy import ndimage
import fig_coar_style as S

AN = "C:/Users/DELL/Desktop/MSD-data"
DEM = os.path.join(AN, "dem", "etopo2022_30s_uswest.nc")
GISCO = os.path.join(AN, "effis", "gisco", "CNTR_RG_10M_2020_4326.geojson")
COUNTIES = os.path.join(AN, "protocols", "inputs", "census", "cb_2023_us_county_500k.shp")
CELLS = os.path.join(AN, "analysis", "out", "wu", "inla_pacific_cells.csv")
PC = ccrs.PlateCarree()
ALB = ccrs.AlbersEqualArea(central_longitude=-120.5, central_latitude=41.0, standard_parallels=(34.0, 47.0))
EXT_LL = (-124.9, -116.4, 32.4, 49.1)               # map frame, lon-lat (as the previous article)
BOX_LL = (-125.6, -115.7, 31.9, 49.5)               # display grid, a little larger than the frame
NX = 1600                                           # display pixels across the grid
VE = 6.0                                            # vertical exaggeration (pixel size in metres)
OCEAN, CREAM = to_rgb("#9EC5E8"), to_rgb("#FFF4DE")
XLOCS, YLOCS = (-124, -120), (34, 38, 42, 46)
LAB = dict(fontsize=5.8, color=S.INK2)
STATES = [("WA", -119.4, 47.5), ("ID", -116.25, 46.7), ("OR", -119.4, 43.3), ("NV", -117.6, 39.5), ("CA", -120.6, 37.1)]
BASE = os.path.join(S.CACHE, "map_base.npz")
LINES = os.path.join(S.CACHE, "map_lines.npz")


def cells():
    """lat, lon of the 1,803 pilot cells in the order of the pilot model (and of every per-cell output)."""
    import pandas as pd
    c = pd.read_csv(CELLS).sort_values("cell")
    return c.lat.values, c.lon.values


def _grid():
    fw = Transformer.from_crs("EPSG:4326", ALB.proj4_init, always_xy=True)
    lo, la = np.meshgrid(np.linspace(BOX_LL[0], BOX_LL[1], 120), np.linspace(BOX_LL[2], BOX_LL[3], 120))
    X, Y = fw.transform(lo, la)
    x0, x1, y0, y1 = X.min(), X.max(), Y.min(), Y.max()
    ny = int(round(NX * (y1 - y0) / (x1 - x0)))
    bw = Transformer.from_crs(ALB.proj4_init, "EPSG:4326", always_xy=True)
    xs, ys = np.linspace(x0, x1, NX), np.linspace(y1, y0, ny)              # rows from the north
    LON, LAT = bw.transform(*np.meshgrid(xs, ys))
    px = (x1 - x0) / (NX - 1)
    return np.array([x0 - px / 2, x1 + px / 2, y0 - px / 2, y1 + px / 2]), LON, LAT, px


def base():
    """Display grid (extent in m, pixel lon/lat), hillshade (0..1) and land mask; cached."""
    if os.path.exists(BASE):
        z = np.load(BASE)
        return z["ext"], z["lon"], z["lat"], z["hs"], z["land"]
    d = xr.open_dataset(DEM)
    zz, zlat, zlon = d["z"].values.astype(float), d["latitude"].values, d["longitude"].values
    ext, LON, LAT, px = _grid()
    fi = (LAT - zlat[0]) / (zlat[1] - zlat[0])
    fj = (LON - zlon[0]) / (zlon[1] - zlon[0])
    inside = (fi >= 0) & (fi <= len(zlat) - 1) & (fj >= 0) & (fj <= len(zlon) - 1)
    elev = ndimage.map_coordinates(zz, [fi, fj], order=1, mode="nearest")
    elev[~inside & (LON < -124.0)] = -1000.0                 # outside the DEM: open sea in the west
    elev[~inside & (LON >= -124.0)] = np.nanmax(elev)        # land in the east (outside the frame)
    hs = LightSource(azdeg=315, altdeg=45).hillshade(elev, vert_exag=VE, dx=px, dy=px)
    low, n = ndimage.label(elev <= 0)
    edge = np.unique(np.r_[low[0], low[-1], low[:, 0], low[:, -1]])
    ocean = np.isin(low, edge[edge > 0])
    land = ~ocean
    os.makedirs(S.CACHE, exist_ok=True)
    np.savez_compressed(BASE, ext=ext, lon=LON.astype(np.float32), lat=LAT.astype(np.float32),
                        hs=hs.astype(np.float32), land=land)
    print(f"map base: {LON.shape[1]} x {LON.shape[0]} px of {px:.0f} m; DEM outside {np.mean(~inside):.1%} of the grid;"
          f" enclosed depressions kept as land: {int((~ocean & (elev <= 0)).sum())} px", flush=True)
    return ext, LON, LAT, hs, land


def outlines():
    """Coast and national borders (GISCO) and shared state borders (Census) as lists of (lon, lat) arrays; cached."""
    if os.path.exists(LINES):
        z = np.load(LINES, allow_pickle=True)
        return list(z["coast"]), list(z["states"])
    import pyogrio
    import shapely
    box = shapely.box(BOX_LL[0] - 1, BOX_LL[2] - 1, BOX_LL[1] + 1, BOX_LL[3] + 1)
    _, _, wkb, f = pyogrio.raw.read(GISCO, columns=["CNTR_ID"])
    keep = np.isin(np.array(f[0]), ["US", "CA", "MX"])
    coast = []
    for g in shapely.from_wkb(wkb)[keep]:
        if g is None:
            continue
        g = g.intersection(box)
        for p in getattr(g, "geoms", [g]):
            if p.geom_type != "Polygon":
                continue
            for ring in [p.exterior, *p.interiors]:
                x, y = ring.xy
                coast.append(np.c_[x, y])
    _, _, wkb, f = pyogrio.raw.read(COUNTIES, columns=["STUSPS"])
    st, g = np.array(f[0]), shapely.from_wkb(wkb)
    geoms = {s: shapely.union_all(g[st == s]) for s in ("CA", "OR", "WA", "NV", "ID", "AZ", "UT", "MT")}
    states = []
    for a, b in itertools.combinations(geoms, 2):
        inter = geoms[a].boundary.intersection(geoms[b].boundary)
        parts = [p for p in getattr(inter, "geoms", [inter]) if p.geom_type in ("LineString", "MultiLineString")]
        if not parts:
            continue
        m = shapely.line_merge(shapely.union_all(parts)).simplify(0.003)
        for p in getattr(m, "geoms", [m]):
            x, y = p.xy
            states.append(np.c_[x, y])
    np.savez_compressed(LINES, coast=np.array(coast, dtype=object), states=np.array(states, dtype=object))
    return coast, states


def cell_grid(lat, lon, v):
    """Values of the 1/6-degree cells on their grid (NaN elsewhere) and the grid origin (cell centres)."""
    la0, lo0 = lat.min(), lon.min()
    i = np.rint((lat - la0) * 6).astype(int)
    j = np.rint((lon - lo0) * 6).astype(int)
    G = np.full((i.max() + 1, j.max() + 1), np.nan)
    G[i, j] = v
    return G, la0, lo0


def smooth(G, sigma):
    """Normalised Gaussian smoothing over the data cells; NaN restored where there was no cell."""
    ok = np.isfinite(G)
    num = ndimage.gaussian_filter(np.where(ok, G, 0.0), sigma, mode="constant")
    den = ndimage.gaussian_filter(ok.astype(float), sigma, mode="constant")
    out = np.where(ok, num / np.maximum(den, 1e-12), np.nan)
    return out


def shaded_image(lat, lon, v, cmap, norm, sigma=None):
    """RGB display image: data colour x (0.40 + 0.60 hillshade), cream land without data, blue ocean."""
    ext, LON, LAT, hs, land = base()
    G, la0, lo0 = cell_grid(lat, lon, v)
    if sigma:
        G = smooth(G, sigma)
    i = np.rint((LAT - la0) * 6).astype(int)
    j = np.rint((LON - lo0) * 6).astype(int)
    ok = (i >= 0) & (i < G.shape[0]) & (j >= 0) & (j < G.shape[1])
    vp = np.full(LAT.shape, np.nan)
    vp[ok] = G[i[ok], j[ok]]
    fac = 0.40 + 0.60 * hs
    rgb = np.asarray(cmap(norm(np.nan_to_num(vp, nan=norm.vmin))))[..., :3]
    out = np.clip(rgb * fac[..., None], 0, 1)
    nodata = land & ~np.isfinite(vp)
    out[nodata] = np.clip(np.array(CREAM)[None, :] * fac[nodata][:, None], 0, 1)
    out[~land] = OCEAN
    return ext, out


def map_axes(fig, rect):
    ax = fig.add_axes(rect, projection=ALB)
    ax.set_extent(EXT_LL, crs=PC)
    ax.spines["geo"].set_linewidth(0.5)
    ax.spines["geo"].set_edgecolor(S.INK2)
    return ax


def draw(ax, lat, lon, v, cmap, norm, sigma=None):
    ext, img = shaded_image(lat, lon, v, cmap, norm, sigma)
    ax.imshow(img, extent=[float(e) for e in ext], transform=ALB, origin="upper", interpolation="nearest",
              zorder=0)
    ax.set_extent(EXT_LL, crs=PC)
    coast, states = outlines()
    for a in states:
        ax.plot(a[:, 0], a[:, 1], color="#5a5a5a", lw=0.35, transform=PC, zorder=3)
    for a in coast:
        ax.plot(a[:, 0], a[:, 1], color=S.INK2, lw=0.45, transform=PC, zorder=4)


def coordinates(ax, left=True, bottom=True):
    gl = ax.gridlines(crs=PC, draw_labels=True, xlocs=list(XLOCS), ylocs=list(YLOCS), linewidth=0,
                      x_inline=False, y_inline=False, rotate_labels=False, xpadding=3, ypadding=3)
    gl.top_labels = gl.right_labels = False
    gl.left_labels, gl.bottom_labels = left, bottom
    gl.xlabel_style = gl.ylabel_style = dict(size=6, color=S.INK2)


def scale_bar(ax, km=200, x=0.07, y=0.05):
    x0, x1, y0, y1 = ax.get_extent(ALB)
    xs, ys = x0 + x * (x1 - x0), y0 + y * (y1 - y0)
    ax.plot([xs, xs + km * 1e3], [ys, ys], color=S.INK, lw=1.0, solid_capstyle="butt", transform=ALB, zorder=6)
    for xx in (xs, xs + km * 1e3):
        ax.plot([xx, xx], [ys, ys + 0.008 * (y1 - y0)], color=S.INK, lw=0.6, transform=ALB, zorder=6)
    ax.text(xs + km * 5e2, ys + 0.012 * (y1 - y0), f"{km} km", transform=ALB, ha="center", va="bottom", zorder=6,
            fontsize=5.8, color=S.INK)


def names(ax, states=True, ocean=True):
    """State abbreviations where no pilot cell lies, and the ocean name (italic) on the sea."""
    if states:
        for s, lo, la in STATES:
            ax.text(lo, la, s, transform=PC, ha="center", va="center", zorder=6, path_effects=S.halo(1.2), **LAB)
    if ocean:
        ax.text(-123.3, 35.2, "Pacific\nOcean", transform=PC, ha="center", va="center", style="italic",
                fontsize=5.8, color="#2c4a66", zorder=6, linespacing=1.0)


def colorbar(fig, ax, cmap, norm, text, ticks=None, fmt=None, dy=0.045, h=0.012, extend="neither"):
    """Horizontal colour bar under a map, from the pure colour map and norm."""
    import matplotlib.pyplot as plt
    fig.canvas.draw()
    p = ax.get_position()
    cax = fig.add_axes([p.x0 + 0.08 * p.width, p.y0 - dy - h, 0.84 * p.width, h])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = S.colorbar(fig, sm, cax, text, extend=extend, extendfrac=0.04)
    if ticks is not None:
        cb.set_ticks(ticks)
        if fmt:
            cb.set_ticklabels([fmt(t) for t in ticks])
    cb.ax.minorticks_off()
    return cb
