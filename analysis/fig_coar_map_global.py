"""Global maps in the CoaR style (new module; fig_coar_map.py, which draws the regional pilot maps, is untouched).

Same function names as fig_coar_map.py, so a figure script switches between regional and global by one import.
Style follows the flat world maps of the previous article (MSD-data/analysis/fig_map_global.py) rather than its
natural-colour variant, because the CoaR figures are flat and light:
  projection  Equal Earth (equal-area, so that a colour over an area is proportional to the area it stands for),
              central meridian 0, extent 180 W-180 E and 56 S-80 N (the latitude band of the forest data)
  land        pale grey where there is no data; the data colour is drawn only on cells that carry data
  ocean       white, so the figure keeps the light background of the other panels; coastlines in grey
  graticule   no lines; longitude labels at the bottom, latitude labels on the left, as the CoaR panels
Geometry:
  land mask   rasterised from the GISCO 1:10 million country polygons (the local file that fig_coar_map.py also
              uses), so that land below sea level stays land; cached on the display grid.
  coastline   Natural Earth 1:50 million physical coastline, read through cartopy. It is installed locally by
              tools_ne_install.py, because cartopy fetches Natural Earth from an S3 host this machine cannot
              reach; with the files in place nothing is downloaded at figure time.
Inputs: ../effis/gisco/CNTR_RG_10M_2020_4326.geojson under C:/Users/DELL/Desktop/MSD-data;
        {cartopy data_dir}/shapefiles/natural_earth/physical/ne_50m_coastline.shp
Cache: out/fig_cache/map_global_base.npz
"""
import os
import numpy as np
import cartopy.crs as ccrs
from matplotlib.colors import to_rgb
import fig_coar_style as S

AN = "C:/Users/DELL/Desktop/MSD-data"
GISCO = os.path.join(AN, "effis", "gisco", "CNTR_RG_10M_2020_4326.geojson")
PC = ccrs.PlateCarree()
EE = ccrs.EqualEarth(central_longitude=0.0)
EXT_LL = (-180, 180, -56, 80)
NX = 2400                                     # display pixels across the map
LAND, OCEAN, COAST = to_rgb("#eceae6"), to_rgb("#ffffff"), "#b4b1aa"
XLOCS = (-120, -60, 0, 60, 120)
YLOCS = (-40, 0, 40, 80)
BASE = os.path.join(S.CACHE, "map_global_base.npz")
COAST_RES = "50m"                             # Natural Earth coastline resolution (110m is too coarse at 90 mm)


def _grid():
    """Display grid in projected metres, with the lon/lat of every pixel (NaN outside the projection)."""
    x0, x1, _, _ = EE.x_limits + EE.y_limits
    pts = EE.transform_points(PC, np.array([EXT_LL[0], EXT_LL[1], 0.0, 0.0]),
                              np.array([0.0, 0.0, EXT_LL[2], EXT_LL[3]]))
    x0, x1 = pts[0, 0], pts[1, 0]
    y0, y1 = pts[2, 1], pts[3, 1]
    ny = int(round(NX * (y1 - y0) / (x1 - x0)))
    xs, ys = np.linspace(x0, x1, NX), np.linspace(y1, y0, ny)        # rows from the north
    X, Y = np.meshgrid(xs, ys)
    ll = PC.transform_points(EE, X, Y)
    px = (x1 - x0) / (NX - 1)
    return np.array([x0 - px / 2, x1 + px / 2, y0 - px / 2, y1 + px / 2]), ll[..., 0], ll[..., 1], px


def base():
    """Display grid (extent in m, pixel lon/lat) and a land mask on it; cached."""
    if os.path.exists(BASE):
        z = np.load(BASE)
        return z["ext"], z["lon"], z["lat"], z["land"]
    import pyogrio
    import shapely
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    ext, LON, LAT, px = _grid()
    # rasterise the country polygons on a plate-carree grid, then sample it at the pixel lon/lat
    res = 0.05
    nx, ny = int(round(360 / res)), int(round(180 / res))
    _, _, wkb, _ = pyogrio.raw.read(GISCO, columns=["CNTR_ID"])
    geoms = [g for g in shapely.from_wkb(wkb) if g is not None]
    arr = rasterize(((g, 1) for g in geoms), out_shape=(ny, nx),
                    transform=from_origin(-180.0, 90.0, res, res), fill=0, dtype="uint8")
    j = np.clip(((LON + 180.0) / res).astype(int), 0, nx - 1)
    i = np.clip(((90.0 - LAT) / res).astype(int), 0, ny - 1)
    land = (arr[i, j] > 0) & np.isfinite(LON) & np.isfinite(LAT)
    os.makedirs(S.CACHE, exist_ok=True)
    np.savez_compressed(BASE, ext=ext, lon=LON.astype(np.float32), lat=LAT.astype(np.float32), land=land)
    print(f"global map base: {LON.shape[1]} x {LON.shape[0]} px of {px / 1e3:.0f} km; land {land.mean():.1%} of the grid",
          flush=True)
    return ext, LON.astype(np.float32), LAT.astype(np.float32), land


def map_axes(fig, rect):
    ax = fig.add_axes(rect, projection=EE)
    ax.set_extent(EXT_LL, crs=PC)
    ax.spines["geo"].set_linewidth(0.4)
    ax.spines["geo"].set_edgecolor(S.INK2)
    ax.patch.set_facecolor(OCEAN)
    return ax


def shaded_image(lat, lon, v, cmap, norm):
    """RGB display image: pale land, the data colour where a cell carries data, white ocean.

    lat, lon are the cell-centre coordinate vectors of a regular grid and v the (len(lat), len(lon)) field with
    NaN where there is no value; the grid is sampled by nearest cell, so no interpolation invents values."""
    ext, LON, LAT, land = base()
    dla = float(lat[1] - lat[0])
    dlo = float(lon[1] - lon[0])
    i = np.rint((LAT - lat[0]) / dla).astype(int)
    j = np.rint((LON - lon[0]) / dlo).astype(int)
    ok = np.isfinite(LON) & (i >= 0) & (i < len(lat)) & (j >= 0) & (j < len(lon))
    vp = np.full(LAT.shape, np.nan, float)
    vp[ok] = v[i[ok], j[ok]]
    out = np.empty(LAT.shape + (3,), float)
    out[...] = OCEAN
    out[land] = LAND
    have = np.isfinite(vp)
    out[have] = np.asarray(cmap(norm(vp[have])))[..., :3]
    return ext, out


def draw(ax, lat, lon, v, cmap, norm):
    ext, img = shaded_image(lat, lon, v, cmap, norm)
    ax.imshow(img, extent=[float(e) for e in ext], transform=EE, origin="upper", interpolation="nearest", zorder=0)
    ax.set_extent(EXT_LL, crs=PC)
    ax.coastlines(resolution=COAST_RES, color=COAST, linewidth=0.25, zorder=3)


def coordinates(ax, left=True, bottom=True):
    gl = ax.gridlines(crs=PC, draw_labels=True, xlocs=list(XLOCS), ylocs=list(YLOCS), linewidth=0,
                      x_inline=False, y_inline=False, rotate_labels=False, xpadding=3, ypadding=3)
    gl.top_labels = gl.right_labels = False
    gl.left_labels, gl.bottom_labels = left, bottom
    gl.xlabel_style = gl.ylabel_style = dict(size=5.2, color=S.INK2)


def box(ax, ll, color=None, lw=0.7, label=None, dy=1.5):
    """Outline a lon-lat box (the pilot region) and optionally label it above its top-left corner."""
    lo0, lo1, la0, la1 = ll
    n = 40
    xs = np.r_[np.linspace(lo0, lo1, n), np.full(n, lo1), np.linspace(lo1, lo0, n), np.full(n, lo0)]
    ys = np.r_[np.full(n, la0), np.linspace(la0, la1, n), np.full(n, la1), np.linspace(la1, la0, n)]
    ax.plot(xs, ys, transform=PC, color=color or S.INK, lw=lw, zorder=6)
    if label:
        ax.text(lo0, la1 + dy, label, transform=PC, ha="left", va="bottom", fontsize=5.5, color=color or S.INK,
                zorder=6, path_effects=S.halo(1.2))


def colorbar(fig, ax, cmap, norm, text, ticks=None, fmt=None, dy=0.045, h=0.012, extend="neither"):
    """Horizontal colour bar under a map, from the pure colour map and norm (as fig_coar_map.colorbar)."""
    import matplotlib.pyplot as plt
    fig.canvas.draw()
    p = ax.get_position()
    cax = fig.add_axes([p.x0 + 0.18 * p.width, p.y0 - dy - h, 0.64 * p.width, h])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = S.colorbar(fig, sm, cax, text, extend=extend, extendfrac=0.04)
    if ticks is not None:
        cb.set_ticks(ticks)
        if fmt:
            cb.set_ticklabels([fmt(t) for t in ticks])
    cb.ax.minorticks_off()
    return cb
