"""26b - M1 data for every region: 1/6-degree cell-year records and two temperature conventions.

Loss record. GFC fire and other natural disturbance by year (CDR script 113, 1/12 degree, share of cell area),
aggregated exactly as CDR script 89 did for the pilot: 2x2 blocks aligned to even indices of the global 1/12-degree
grid, block mean of the loss share and of treecover2000, loss as a share of the canopy where the block canopy is
above 10% (89_fire_other_split.py:48-57). Events and severities as 105_cox_prepare.py: event = loss above 1e-4 of
the canopy, severity = that loss share in event cell-years.
Cells. se_australia: 1/6-degree cells with canopy above 10% whose centre is in the 25 box (140-154 E, 28-44 S).
mediterranean: same, with the centre in Portugal, Spain, France, Italy or Greece and at least half of the four
1/12-degree subcells in WWF biome 12. The five countries, not the whole biome, because EFFIS -- the perimeter record
that 25 used for the season and that the retrospective test and the fuel ceiling will use -- is the record CDR
scripts 77/154/155 assembled for these five; outside them its completeness before 2016 has not been checked.
pilot: the article's 1,803 cells and cell-years (out/m1_pacific.csv, m1_cells.csv) are kept as they are, and the
same aggregation is rebuilt from script 113 at those cells as an interface check (it must reproduce ev_fire and
sev_fire of the article).
Coordinates for the SPDE mesh: km in an equal-area projection, EPSG:5070 for the pilot (CDR script 91), EPSG:3577
(Australian Albers) and EPSG:3035 (LAEA Europe).

Temperature. ERA5 monthly 2 m temperature, nearest 0.25-degree point to each cell centre (as 04b). Two conventions:
  cur  mean over the months of the fire season ending in the GFC year (pilot: June-September of G, the article's
       convention; se_australia: October(G-1)-February(G); mediterranean: June-September of G; 25b)
  lag  T*_G = sum_j w_j T_season(G + j) / sum_j w_j, with w_j the share of GFC year G's explained fire loss that
       comes from the season ending in G + j (25b; j = -2, -1, 0, +1). For j = +1 only the months of that season
       on or before December of G enter (south-east Australia: October-December of G), because fires of its
       January-February are not booked in G (25: k = -1 is 0.03% there).
For each convention the terms of 04b: tclim (cell climatology 2001-2015 minus its regional mean), treg (regional
mean anomaly of year G, 2001-2022 mean removed), tloc (within-year local anomaly), treg1 (treg of G - 1). With
cur on the pilot these must equal the columns of out/m1_pacific.csv (interface check).

Usage: python -E -P 26b_region_prepare.py
Output: out/r_<region>.csv (cell, year, ev_/sev_ fire and other, temperature terms of both conventions with
        suffixes _cur and _lag), out/r_<region>_cells.csv (cell, x_km, y_km, lat, lon), out/26b_region_prepare.txt
"""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"D:\download\CoaR"
OUT = os.path.join(ROOT, "out")
WU = r"C:\Users\DELL\Desktop\MSD-data\analysis\out\wu"
GISCO = r"C:\Users\DELL\Desktop\MSD-data\effis\gisco\CNTR_RG_10M_2020_4326.geojson"
THR_N, TC_MIN = 1e-4, 0.10
TOL_T = 1e-4                                                  # K; see check 2 in pilot()
YEARS = np.arange(2001, 2023)
ERA5 = {"pilot": os.path.join(ROOT, "data", "era5_t2m_pacific_1981_2022.nc"),
        "se_australia": os.path.join(ROOT, "data", "era5_t2m_se_australia_1980_2023.nc"),
        "mediterranean": os.path.join(ROOT, "data", "era5_t2m_mediterranean_1980_2023.nc")}
CRS = {"pilot": "EPSG:5070", "se_australia": "EPSG:3577", "mediterranean": "EPSG:3035"}
REG = {"se_australia": dict(lon=(140.0, 154.0), lat=(-44.0, -28.0)),
       "mediterranean": dict(lon=(-10.0, 30.0), lat=(34.0, 46.0), countries=["PT", "ES", "FR", "IT", "EL"], biome=12)}
SB = os.path.join(OUT, "25b_season_booking.npz")
JS = tuple(int(j) for j in np.load(SB)["js"])                 # (-2, -1, 0, 1)
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def window6(lon, lat):
    """GFC fire/other loss (share of canopy) and canopy on the 1/6-degree cells of a lon/lat window.

    The 1/12-degree grid of script 113 starts at 80 N, 180 W, so 1/6-degree cell (i, j) is the 2x2 block of
    1/12-degree rows 2i, 2i+1 and columns 2j, 2j+1 -- the even-index alignment of 89_fire_other_split.py:48."""
    f = xr.open_dataset(os.path.join(WU, "gfc_fire_other_global.nc"))
    g = xr.open_dataset(os.path.join(WU, "gee_global_8km.nc"))
    assert np.array_equal(f.year.values, YEARS)
    assert abs(f.lat.values[0] - (80 - 1 / 24)) < 1e-9 and abs(f.lon.values[0] - (-180 + 1 / 24)) < 1e-9
    lat6_all = 80 - (np.arange(f.sizes["lat"] // 2) + 0.5) / 6
    lon6_all = -180 + (np.arange(f.sizes["lon"] // 2) + 0.5) / 6
    ii = np.where((lat6_all > lat[0]) & (lat6_all < lat[1]))[0]
    jj = np.where((lon6_all > lon[0]) & (lon6_all < lon[1]))[0]
    i0, i1, j0, j1 = ii[0], ii[-1] + 1, jj[0], jj[-1] + 1
    sl = (slice(2 * i0, 2 * i1), slice(2 * j0, 2 * j1))
    blk = lambda a: np.nanmean(a.reshape(a.shape[:-2] + (i1 - i0, 2, j1 - j0, 2)), axis=(-3, -1))
    with np.errstate(invalid="ignore"):
        tcb = blk(g.tc2000_mean.values[sl].astype("float64") / 100.0)
        b12 = blk((g.biome.values[sl] == 12).astype("float64"))
        out = {}
        for k in ("fire", "other"):
            fr = blk(f[f"loss_{k}"].values[(slice(None),) + sl].astype("float64"))
            out[k] = np.where(tcb[None] > TC_MIN, fr / np.where(tcb > 0, tcb, 1)[None], np.nan)   # 89 line 57
    return dict(lat=lat6_all[i0:i1], lon=lon6_all[j0:j1], tc=tcb, b12=b12, **out)
def select_cells(name, W):
    """Cell mask on the window: canopy above 10%, plus the region's country/biome rules (see the docstring)."""
    m = np.nan_to_num(W["tc"]) > TC_MIN
    r = REG[name]
    if "biome" in r:
        m &= np.nan_to_num(W["b12"]) >= 0.5
    if "countries" in r:
        import json
        with open(GISCO, encoding="utf-8") as fh:
            gc = json.load(fh)
        feats = [ft["geometry"] for ft in gc["features"] if ft["properties"].get("CNTR_ID") in r["countries"]]
        tr = from_origin(W["lon"][0] - 1 / 12, W["lat"][0] + 1 / 12, 1 / 6, 1 / 6)
        m &= rasterize([(x, 1) for x in feats], out_shape=m.shape, transform=tr, fill=0, dtype="uint8") == 1
    return m


def loss_records(W, m):
    lat2, lon2 = np.meshgrid(W["lat"], W["lon"], indexing="ij")
    lat, lon = lat2[m], lon2[m]
    F, O = np.nan_to_num(W["fire"][:, m]), np.nan_to_num(W["other"][:, m])     # (year, cell), as 105
    return lat, lon, F, O


def monthly_at(nc, lat, lon):
    """ERA5 monthly t2m at the nearest 0.25-degree point of each cell: dict (year, month) -> (cell,) in K."""
    ds = xr.open_dataset(nc)
    tn = "valid_time" if "valid_time" in ds.dims else "time"
    pts = ds["t2m"].sel(latitude=xr.DataArray(lat, dims="cell"), longitude=xr.DataArray(lon, dims="cell"),
                        method="nearest")
    tt = pd.to_datetime(pts[tn].values)
    v = pts.values
    assert np.isfinite(v).all(), "missing ERA5 values at some cells"
    return {(t.year, t.month): v[i] for i, t in enumerate(tt)}


def season_months(months, G, j):
    """(year, month) of the season ending in G + j that fall on or before December of G (booking in G possible)."""
    last = months[-1]
    ym = [(G + j - (1 if m > last else 0), m) for m in months]
    return [(y, m) for y, m in ym if y <= G]


def temperature(Tm, months, w, Gs):
    """cur: season ending in G; lag: booking-weighted mean of the seasons ending in G + j (25b)."""
    cur = np.array([np.mean([Tm[k] for k in season_months(months, G, 0)], 0) for G in Gs])
    lag = []
    for G in Gs:
        acc, ws = 0.0, 0.0
        for j, wj in zip(JS, w):
            if wj <= 0:
                continue
            acc = acc + wj * np.mean([Tm[k] for k in season_months(months, G, j)], 0)
            ws += wj
        lag.append(acc / ws)
    return dict(cur=cur, lag=np.array(lag))


def terms(T, Gs):
    """04b's decomposition (04b_m1_prepare.py:38-52) for years Gs; T is (year, cell)."""
    Gs = np.asarray(Gs)
    clim = T[(Gs >= 2001) & (Gs <= 2015)].mean(0)
    anom = T - clim[None]
    reg = anom.mean(1)
    treg = reg - reg[(Gs >= 2001) & (Gs <= 2022)].mean()
    tloc = anom - reg[:, None]
    return dict(treg=treg, tloc=tloc, tclim=clim - clim.mean())
def temp_columns(name, lat, lon):
    sb = np.load(SB)
    months, w = list(sb[f"{name}_months"]), sb[f"{name}_w"]
    Tm = monthly_at(ERA5[name], lat, lon)
    Gs = np.arange(2000, 2023)                                   # 2000 only for treg1 of 2001
    say(f"  season {[int(x) for x in months]}, booking weights j={list(JS)}: " + ", ".join(f"{x:.3f}" for x in w))
    cols = {}
    for conv, T in temperature(Tm, months, w, Gs).items():
        t = terms(T, Gs)
        cols[conv] = dict(treg=t["treg"][1:], treg1=t["treg"][:-1], tloc=t["tloc"][1:], tclim=t["tclim"])
        say(f"  {conv}: regional anomaly sd {t['treg'][1:].std():.2f} K, local sd {t['tloc'][1:].std():.2f} K, "
            f"climatology spread sd {t['tclim'].std():.2f} K")
    r = np.corrcoef(cols["cur"]["treg"], cols["lag"]["treg"])[0, 1]
    say(f"  correlation of the regional anomaly, cur vs lag: {r:.3f}")
    return cols


def frame(F, O, cols, n):
    ny = len(YEARS)
    d = pd.DataFrame(dict(cell=np.tile(np.arange(1, n + 1), ny), year=np.repeat(YEARS, n)))
    for k, X in (("fire", F), ("other", O)):
        x = X.ravel()
        d[f"ev_{k}"] = (x > THR_N).astype(int)
        d[f"sev_{k}"] = np.where(x > THR_N, x, np.nan)
    for conv, c in cols.items():
        d[f"treg_{conv}"] = np.repeat(c["treg"], n)
        d[f"treg1_{conv}"] = np.repeat(c["treg1"], n)
        d[f"tloc_{conv}"] = c["tloc"].ravel()
        d[f"tclim_{conv}"] = np.tile(c["tclim"], ny)
    return d


def describe(d, F):
    by = F.sum(1)
    say(f"  cell-years {len(d):,}; fire event rate {d.ev_fire.mean():.1%}, other {d.ev_other.mean():.1%}; fire severity "
        f"> 1 in {int((d.sev_fire > 1).sum())} cell-years (max {np.nanmax(d.sev_fire):.3f}); worst fire year "
        f"{YEARS[np.argmax(by)]} with {by.max() / by.sum():.1%} of the 22-year fire loss")


def region(name):
    say("=" * 100)
    r = REG[name]
    say(f"{name}: window {r['lon']} E, {r['lat']} N")
    W = window6(r["lon"], r["lat"])
    m = select_cells(name, W)
    lat, lon, F, O = loss_records(W, m)
    n = len(lat)
    x, y = transform("EPSG:4326", CRS[name], lon.tolist(), lat.tolist())
    cells = pd.DataFrame(dict(cell=np.arange(1, n + 1), x_km=np.array(x) / 1000, y_km=np.array(y) / 1000,
                              lat=lat, lon=lon))
    say(f"  cells {n:,} (canopy > {TC_MIN:.0%}" + (", biome 12 majority" if "biome" in r else "")
        + (", centre in " + "/".join(r["countries"]) if "countries" in r else "") + f"); projection {CRS[name]}")
    d = frame(F, O, temp_columns(name, lat, lon), n)
    describe(d, F)
    d.to_csv(os.path.join(OUT, f"r_{name}.csv"), index=False)
    cells.to_csv(os.path.join(OUT, f"r_{name}_cells.csv"), index=False)
def pilot():
    """The article's cells and records, with the two temperature conventions added; two interface checks."""
    say("=" * 100)
    say("pilot: the article's cells (out/m1_pacific.csv, m1_cells.csv)")
    # round_trip: pandas' default parser moves some x_km/y_km by one float64 step, which changes the INLA mesh of 26c
    # (1,913 nodes instead of the article's); found by 28c's interface check, see 28a_cox_region_prepare.py:cells
    d = pd.read_csv(os.path.join(OUT, "m1_pacific.csv"), float_precision="round_trip")
    cl = pd.read_csv(os.path.join(OUT, "m1_cells.csv"), float_precision="round_trip")
    n = len(cl)
    W = window6((-125.0, -114.0), (32.0, 49.0))
    i = np.rint((W["lat"][0] - cl.lat.values) * 6).astype(int)
    j = np.rint((cl.lon.values - W["lon"][0]) * 6).astype(int)
    off = max(np.abs(W["lat"][i] - cl.lat.values).max(), np.abs(W["lon"][j] - cl.lon.values).max())
    F = np.nan_to_num(W["fire"][:, i, j])
    yi, ci = d.year.values - YEARS[0], d.cell.values - 1
    ev = (F[yi, ci] > THR_N).astype(int)
    sev = np.where(F[yi, ci] > THR_N, F[yi, ci], np.nan)
    ok_ev = np.array_equal(ev, d.ev_fire.values)
    dsev = np.nanmax(np.abs(sev - d.sev_fire.values))
    say(f"  check 1 (loss record rebuilt from script 113 at the article's cells; cell-centre offset {off:.1e} deg): "
        f"ev_fire identical {ok_ev}, max |sev_fire difference| {dsev:.2e} -> {'PASS' if ok_ev and dsev < 1e-6 else 'FAIL'}")
    cols = temp_columns("pilot", cl.lat.values, cl.lon.values)
    iy = d.year.values - YEARS[0]
    for conv, c in cols.items():
        d[f"treg_{conv}"] = c["treg"][iy]
        d[f"treg1_{conv}"] = c["treg1"][iy]
        d[f"tloc_{conv}"] = c["tloc"][iy, ci]
        d[f"tclim_{conv}"] = c["tclim"][ci]
    dmax = max(np.abs(d[f"{t}_cur"] - d[t]).max() for t in ("treg", "treg1", "tloc", "tclim"))
    # ERA5 t2m is float32, whose spacing near 300 K is 3.05e-5 K; 04b and this script sum in a different order, so
    # agreement can only be asked to a few spacings. 1e-4 K is about three; the first run differed by 1.4e-6 K.
    say(f"  check 2 (convention cur equals the article's 04b columns treg/treg1/tloc/tclim): max |difference| "
        f"{dmax:.2e} K (tolerance {TOL_T:.0e} K, float32 data) -> {'PASS' if dmax < TOL_T else 'FAIL'}")
    d.to_csv(os.path.join(OUT, "r_pilot.csv"), index=False)
    cl.to_csv(os.path.join(OUT, "r_pilot_cells.csv"), index=False)
    describe(d, F)
    return ok_ev and dsev < 1e-6 and dmax < TOL_T


def main():
    ok = pilot()
    for name in REG:
        region(name)
    say("\ninterface checks: " + ("PASS" if ok else "FAIL -- do not use the outputs"))
    with open(os.path.join(OUT, "26b_region_prepare.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
