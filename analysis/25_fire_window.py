"""25 - Which GFC year records a fire, by ignition month; the fire-season temperature window of each region, from data.

Why. The temperature covariate of M1 is a fire-season mean, and GFC records loss by calendar year only. In the pilot
the season (June-September) sits inside one calendar year, so the convention was harmless. In south-east Australia
the season straddles the year boundary, and a GFC year then holds parts of two seasons. Choosing the window by fit
quality would be a forking path, so the window is fixed here from a separate record: fire perimeters with ignition
dates, which say when each fire burned, set against the GFC loss of the same cells, which says in which year GFC
booked it.

Method. For every ignition year Y and month m the perimeters are rasterised to the burned share B_Ym(c) of each
1/12-degree forest cell c (1/96-degree subcells). The GFC fire loss of cell c in year G (share of cell area, CDR
script 113) is regressed on
    L_G(c) = sum_{k, m} beta_km B_{G-k, m}(c) + a_G + e,      k = G - Y in {-1, 0, 1, 2},
by non-negative least squares. beta_km is the GFC fire loss per unit burned area that a month-m fire puts into the
year k after ignition; a_G absorbs GFC fire loss that no perimeter explains. k = -1 (GFC booking a fire before it
started) is physically impossible and kept as a falsification check. The contribution of (k, m) to a GFC year is
beta_km times the burned area of that month, so the timeline of where a GFC year's fire loss comes from is known in
months relative to January of that year.
Rule, fixed before any result was seen: the window is the shortest run of consecutive months holding at least 80%
of the GFC year's explained fire loss (70% and 90% are reported beside it, not used). The pilot is run through the
same method with MTBS; if it does not return June-September, that is reported, not tuned away.
Uncertainty: resampling 1-degree blocks of cells (spatial dependence of fires), 200 draws; and a split of the GFC
years at 2013 (Landsat 8), because the year assignment may depend on image availability.

Records. Pilot: MTBS perimeters, incident type Wildfire, CA/OR/WA. South-east Australia with Tasmania
(140-154 E, 28-44 S): Geoscience Australia Bushfire Boundaries 2024 V3, fire type Bushfire (script 47's choice;
47.8% of records are prescribed burns); records dated 1 January are dropped because the record piles up there
(5.5% of Bushfire records against 0.27% for a uniform date; tools_firedate_probe.py) and the month is then unknown.
Mediterranean: EFFIS perimeters of at least 30 ha (CDR script 77) in Portugal, Spain, France, Italy and Greece
(scripts 77/154/155), 2000-2015 extract obtained on request plus the public layer from 2016, on biome-12 forest cells.

Usage: python -E -P 25_fire_window.py            (pyogrio/rasterio/shapely in the user site)
Output: out/25_fire_window.txt, out/25_fire_window.npz
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pyogrio
import shapely
import xarray as xr
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from scipy.optimize import nnls

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MSD = r"C:\Users\DELL\Desktop\MSD-data"
WU = os.path.join(MSD, "analysis", "out", "wu")
SRC = dict(
    mtbs=os.path.join(MSD, "mtbs_raw", "perims", "mtbs_perims_DD.shp"),
    ga=os.path.join(MSD, "extracted", "australia_gdb", "Bushfire_Boundaries_Historical_2024_V3.gdb"),
    ef_pub=os.path.join(MSD, "effis", "layer", "effis_layer", "modis.ba.poly.shp"),
    ef_req=os.path.join(MSD, "effis_request_2026", "6b468071851543ee9e890bc65e8bbe07.shp"),
    gisco=os.path.join(MSD, "effis", "gisco", "CNTR_RG_10M_2020_4326.geojson"),
    states=os.path.join(MSD, "data_availabilityMC_publish", "data_availabilityMC_publish", "inputData",
                        "cb_2018_us_state_500k", "cb_2018_us_state_500k.shp"),
)
ROOT = r"D:\download\CoaR"                       # project convention (coar_core.ROOT); outputs in ROOT\out
OUT_TXT = os.path.join(ROOT, "out", "25_fire_window.txt")
OUT_NPZ = os.path.join(ROOT, "out", "25_fire_window.npz")
RES, SUB = 1.0 / 12.0, 8              # GFC grid of script 113; subcells per cell side for the burned share
TC_MIN = 10.0                         # forest cell: canopy 2000 above 10% (article and script 20)
KS = (-1, 0, 1, 2)                    # GFC year minus ignition year
SHARE, SHARES_SIDE = 0.80, (0.70, 0.90)
NBOOT, BLOCK_DEG, SEED = 200, 1.0, 2025
GFC_YEARS = np.arange(2001, 2023)
MED5 = ["PT", "ES", "FR", "IT", "EL"]
MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
REGIONS = {
    "pilot": dict(lon=(-125.0, -114.0), lat=(32.0, 49.0), source="mtbs", states=["CA", "OR", "WA"]),
    "se_australia": dict(lon=(140.0, 154.0), lat=(-44.0, -28.0), source="ga"),
    "mediterranean": dict(lon=(-10.0, 30.0), lat=(34.0, 46.0), source="effis", countries=MED5, biome=12),
}
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def to_geojson_4326(wkb, crs):
    g = [json.loads(shapely.to_geojson(x)) if x is not None else None for x in shapely.from_wkb(wkb)]
    ok = np.array([x is not None for x in g])
    g = [x for x in g if x is not None]
    if crs not in ("EPSG:4326", "OGC:CRS84"):
        g = transform_geom(crs, "EPSG:4326", g)
    return g, ok


def frame(dates, area, geoms, label):
    d = pd.to_datetime(pd.Series(dates), errors="coerce")
    f = pd.DataFrame(dict(date=d.values, area=pd.to_numeric(pd.Series(area), errors="coerce").values))
    f["geom"] = geoms
    f = f[f.date.notna()].copy()
    f["year"], f["month"] = f.date.dt.year.astype(int), f.date.dt.month.astype(int)
    say(f"  {label}: {len(f):,} perimeters with a date, {f.area.sum() / 1e6:.2f} Mha")
    return f


def read_mtbs(box):
    meta, _, wkb, arrs = pyogrio.raw.read(SRC["mtbs"], columns=["incid_type", "ig_date", "burnbndac"],
                                          bbox=(box["lon"][0], box["lat"][0], box["lon"][1], box["lat"][1]))
    a = dict(zip(meta["fields"], arrs))
    keep = np.asarray(a["incid_type"]) == "Wildfire"
    g, ok = to_geojson_4326(wkb[keep], meta["crs"])
    acres = np.asarray(a["burnbndac"], float)[keep][ok]
    return frame(np.asarray(a["ig_date"])[keep][ok], acres * 0.404686, g, "MTBS Wildfire in the box")


def read_ga(box):
    meta, _, wkb, arrs = pyogrio.raw.read(SRC["ga"], columns=["ignition_date", "fire_type", "area_ha"],
                                          bbox=(box["lon"][0], box["lat"][0], box["lon"][1], box["lat"][1]))
    a = dict(zip(meta["fields"], arrs))
    d = pd.to_datetime(pd.Series(a["ignition_date"]), errors="coerce")
    bush = (np.asarray(a["fire_type"]) == "Bushfire") & d.notna().values
    jan1 = bush & (d.dt.month.values == 1) & (d.dt.day.values == 1)
    ar = pd.to_numeric(pd.Series(a["area_ha"]), errors="coerce").fillna(0).values
    say(f"  GA Bushfire in the box: {int(bush.sum()):,}; dated 1 January {int(jan1.sum()):,} "
        f"({jan1.sum() / bush.sum():.1%} of records, {ar[jan1].sum() / ar[bush].sum():.1%} of area) -> dropped")
    keep = bush & ~jan1
    g, ok = to_geojson_4326(wkb[keep], meta["crs"])
    return frame(d.values[keep][ok], ar[keep][ok], g, "GA Bushfire kept")


def read_effis(box):
    out = []
    meta, _, wkb, arrs = pyogrio.raw.read(SRC["ef_req"], columns=["initialdat", "area_ha", "iso2"])
    a = dict(zip(meta["fields"], arrs))
    ar = pd.to_numeric(pd.Series(a["area_ha"]), errors="coerce").fillna(0).values
    keep = np.isin(np.asarray(a["iso2"]).astype(str), MED5) & (ar >= 30)
    g, ok = to_geojson_4326(wkb[keep], meta["crs"])
    out.append(frame(np.asarray(a["initialdat"])[keep][ok], ar[keep][ok], g, "EFFIS 2000-2015 (request), >= 30 ha"))
    meta, _, wkb, arrs = pyogrio.raw.read(SRC["ef_pub"], columns=["FIREDATE", "AREA_HA", "COUNTRY"])
    a = dict(zip(meta["fields"], arrs))
    ar = pd.to_numeric(pd.Series(a["AREA_HA"]), errors="coerce").fillna(0).values
    keep = np.isin(np.asarray(a["COUNTRY"]).astype(str), MED5) & (ar >= 30)
    g, ok = to_geojson_4326(wkb[keep], meta["crs"])
    f = frame(np.asarray(a["FIREDATE"])[keep][ok], ar[keep][ok], g, "EFFIS 2016- (public), >= 30 ha")
    out.append(f[f.year >= 2016])
    return pd.concat(out, ignore_index=True)


def last_full_year(f):
    """Last calendar year the record covers completely: the year of its final date if that date is in December,
    else the year before (GA ends 2024-10-14, so 2023). A count of active months cannot be used: MTBS maps only
    large fires, and the pilot has no winter ones, so no year has fires in every month."""
    dmax = f.date.max()
    y_last = dmax.year if dmax.month == 12 else dmax.year - 1
    cnt = f.groupby("year").size()
    say(f"  record final date {dmax.date()} -> complete through {y_last}; perimeters in the last years: "
        + ", ".join(f"{y}:{cnt.get(y, 0)}" for y in range(y_last - 3, dmax.year + 1)))
    return int(y_last), int(f.year.min())
def region_grid(r):
    """Rows/cols of the 1/12-degree GFC grid inside the box, forest mask, optional admin and biome masks."""
    g = xr.open_dataset(os.path.join(WU, "gee_global_8km.nc"))
    lat, lon = g.lat.values, g.lon.values                     # lat descending from 79.958, lon ascending
    ri = np.where((lat > r["lat"][0]) & (lat < r["lat"][1]))[0]
    ci = np.where((lon > r["lon"][0]) & (lon < r["lon"][1]))[0]
    r0, r1, c0, c1 = ri[0], ri[-1] + 1, ci[0], ci[-1] + 1
    top, left = lat[r0] + RES / 2, lon[c0] - RES / 2
    shape = (r1 - r0, c1 - c0)
    m = g.tc2000_mean.values[r0:r1, c0:c1] > TC_MIN
    if "biome" in r:
        m &= g.biome.values[r0:r1, c0:c1] == r["biome"]
    tr = from_origin(left, top, RES, RES)
    if "states" in r:
        meta, _, wkb, arrs = pyogrio.raw.read(SRC["states"], columns=["STUSPS"])
        keep = np.isin(np.asarray(arrs[0]).astype(str), r["states"])
        gj, _ = to_geojson_4326(wkb[keep], meta["crs"])
        m &= rasterize([(x, 1) for x in gj], out_shape=shape, transform=tr, fill=0, dtype="uint8") == 1
    if "countries" in r:
        with open(SRC["gisco"], encoding="utf-8") as fh:
            gc = json.load(fh)
        feats = [ft["geometry"] for ft in gc["features"] if ft["properties"].get("CNTR_ID") in r["countries"]]
        assert len(feats) == len(r["countries"]), [ft["properties"].get("CNTR_ID") for ft in gc["features"]][:5]
        m &= rasterize([(x, 1) for x in feats], out_shape=shape, transform=tr, fill=0, dtype="uint8") == 1
    return dict(r0=r0, r1=r1, c0=c0, c1=c1, top=top, left=left, shape=shape, forest=m,
                lat=lat[r0:r1], lon=lon[c0:c1])


def burned_share(G, geoms):
    """Burned share of each 1/12-degree cell (union of the perimeters), from 1/96-degree subcells."""
    ny, nx = G["shape"]
    tr = from_origin(G["left"], G["top"], RES / SUB, RES / SUB)
    if not geoms:
        return np.zeros((ny, nx), np.float32)
    b = rasterize([(x, 1) for x in geoms], out_shape=(ny * SUB, nx * SUB), transform=tr, fill=0, dtype="uint8")
    return b.reshape(ny, SUB, nx, SUB).mean(axis=(1, 3)).astype(np.float32)


def burn_stack(G, f, years):
    """B[(year, month)] -> burned share on the forest cells of the region (vector over cells)."""
    fm = G["forest"]
    B = {}
    for y in years:
        for m in range(1, 13):
            sel = f[(f.year == y) & (f.month == m)]
            B[(y, m)] = burned_share(G, list(sel.geom))[fm] if len(sel) else np.zeros(int(fm.sum()), np.float32)
    return B


def gfc_fire_loss(G):
    f = xr.open_dataset(os.path.join(WU, "gfc_fire_other_global.nc"))
    assert np.array_equal(f.year.values, GFC_YEARS)
    x = f.loss_fire.values[:, G["r0"]:G["r1"], G["c0"]:G["c1"]]
    return np.nan_to_num(x[:, G["forest"]]).astype(np.float64)          # (year, cell)
COLS = [(k, m) for k in KS for m in range(1, 13)]


def design(B, L, Gs):
    """Rows: (GFC year, cell); columns: the 48 (k, month) burned shares, then one intercept per GFC year."""
    n = L.shape[1]
    X = np.zeros((len(Gs) * n, len(COLS) + len(Gs)))
    y = np.zeros(len(Gs) * n)
    for gi, G in enumerate(Gs):
        rows = slice(gi * n, (gi + 1) * n)
        y[rows] = L[G - GFC_YEARS[0]]
        for j, (k, m) in enumerate(COLS):
            X[rows, j] = B[(G - k, m)]
        X[rows, len(COLS) + gi] = 1.0
    return X, y


def block_stats(X, y, blk, nG):
    """Per-block X'X and X'y, so a block bootstrap is a weighted sum of small matrices."""
    rb = np.tile(blk, nG)
    ub = np.unique(blk)
    XtX = np.zeros((len(ub), X.shape[1], X.shape[1]))
    Xty = np.zeros((len(ub), X.shape[1]))
    for i, b in enumerate(ub):
        s = rb == b
        XtX[i] = X[s].T @ X[s]
        Xty[i] = X[s].T @ y[s]
    return ub, XtX, Xty


def solve(XtX, Xty):
    """Non-negative least squares from the normal equations (Cholesky), dropping columns that never vary."""
    act = np.diag(XtX) > 0
    A, b = XtX[np.ix_(act, act)], Xty[act]
    A = A + np.eye(len(A)) * 1e-10 * np.mean(np.diag(A))
    R = np.linalg.cholesky(A).T                                   # A = R'R
    z = np.linalg.solve(R.T, b)
    x = np.zeros(XtX.shape[0])
    x[act] = nnls(R, z, maxiter=50 * len(A))[0]
    return x


def timeline(beta, A):
    """Contribution of each month, relative to January of the GFC year (t = -24..23), to the GFC year's fire loss."""
    c = np.zeros(48)
    for j, (k, m) in enumerate(COLS):
        c[-12 * k + (m - 1) + 24] += beta[j] * A[m - 1]
    return c                                                      # index t + 24


def shortest_window(c, share):
    """Shortest run of consecutive months (physical part, t = -24..11) holding at least `share` of its total."""
    p = c[:36]
    tot = p.sum()
    if tot <= 0:
        return None
    for L in range(1, 37):
        sums = np.array([p[s:s + L].sum() for s in range(0, 36 - L + 1)])
        s = int(np.argmax(sums))
        if sums[s] >= share * tot - 1e-12:
            return s - 24, s - 24 + L - 1, sums[s] / tot         # first and last t, share held
    return None


def tname(t):
    y = t // 12
    return f"{MON[t % 12]}({'G' if y == 0 else f'G{y:+d}'})"
READ = dict(mtbs=read_mtbs, ga=read_ga, effis=read_effis)


def fit_window(B, L, Gs, w, blk_cells):
    X, y = design(B, L, Gs)
    ub, XtX, Xty = block_stats(X, y, blk_cells, len(Gs))
    beta = solve(XtX.sum(0), Xty.sum(0))
    yrs = range(min(Gs), max(Gs) + 1)                              # typical years: the span of the GFC years
    Ab = np.zeros((len(ub), 12))
    for i, b in enumerate(ub):
        s = blk_cells == b
        for m in range(1, 13):
            Ab[i, m - 1] = np.mean([(w[s] * B[(yy, m)][s]).sum() for yy in yrs])
    return beta, XtX, Xty, Ab


def run_region(name, r, rng):
    say("=" * 100)
    say(f"{name}: box {r['lon']} E, {r['lat']} N; record {r['source']}")
    G = region_grid(r)
    n = int(G["forest"].sum())
    say(f"  forest cells (canopy > {TC_MIN:.0f}%{', biome ' + str(r['biome']) if 'biome' in r else ''}"
        f"{', ' + '/'.join(r.get('states', r.get('countries', [])))}): {n:,}")
    f = READ[r["source"]](r)
    y_last, y_first = last_full_year(f)
    Gs = [g for g in GFC_YEARS if g - max(KS) >= y_first and g - min(KS) <= y_last]
    need = range(min(Gs) - max(KS), max(Gs) - min(KS) + 1)
    say(f"  ignition years in the record {y_first}-{y_last} (last with >= 11 months); GFC years used "
        f"{Gs[0]}-{Gs[-1]} ({len(Gs)})")
    B = burn_stack(G, f[f.year.isin(list(need))], need)
    L = gfc_fire_loss(G)
    la2, lo2 = np.meshgrid(G["lat"], G["lon"], indexing="ij")
    cl, co = la2[G["forest"]], lo2[G["forest"]]
    w = np.cos(np.deg2rad(cl))
    blk = (np.floor(cl / BLOCK_DEG) * 1000 + np.floor(co / BLOCK_DEG)).astype(int)
    beta, XtX, Xty, Ab = fit_window(B, L, Gs, w, blk)
    A = Ab.sum(0)
    c = timeline(beta, A)
    win = {s: shortest_window(c, s) for s in (SHARE,) + SHARES_SIDE}
    fals = c[36:].sum() / c.sum()

    say(f"\n  by ignition month: share of burned area; GFC loss per burned area booked k years after ignition")
    say(f"  {'month':>5s} {'burned':>7s} {'k=-1':>8s} {'k=0':>8s} {'k=1':>8s} {'k=2':>8s} {'in ign. yr':>10s}")
    B3 = beta[:len(COLS)].reshape(len(KS), 12)
    for m in range(12):
        phys = B3[1:, m].sum()
        f0 = B3[1, m] / phys if phys > 0 else np.nan
        say(f"  {MON[m]:>5s} {A[m] / A.sum():7.1%} " + " ".join(f"{B3[i, m]:8.4f}" for i in range(len(KS)))
            + f" {f0:10.1%}")
    say(f"  falsification: share of explained GFC fire loss booked BEFORE ignition (k = -1): {fals:.2%}")

    say("\n  where a GFC year's explained fire loss comes from (months relative to January of GFC year G):")
    tot = c[:36].sum()
    for t in range(-24, 12):
        if c[t + 24] / tot >= 0.005:
            say(f"    {tname(t):>9s} {c[t + 24] / tot:6.1%} " + "#" * int(round(100 * c[t + 24] / tot)))
    for s, wv in win.items():
        tag = "RULE" if s == SHARE else "side"
        say(f"  {tag} shortest window holding >= {s:.0%}: {tname(wv[0])} .. {tname(wv[1])} "
            f"({wv[1] - wv[0] + 1} months, holds {wv[2]:.1%})")

    nb = XtX.shape[0]
    bw, f0b = [], []
    for _ in range(NBOOT):
        cnt = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
        bb = solve(np.tensordot(cnt, XtX, 1), cnt @ Xty)
        cb = timeline(bb, cnt @ Ab)
        wv = shortest_window(cb, SHARE)
        bw.append((wv[0], wv[1]))
        b3 = bb[:len(COLS)].reshape(len(KS), 12)
        f0b.append(b3[1] / np.where(b3[1:].sum(0) > 0, b3[1:].sum(0), np.nan))
    bw, f0b = np.array(bw), np.array(f0b)
    same = np.mean((bw[:, 0] == win[SHARE][0]) & (bw[:, 1] == win[SHARE][1]))
    say(f"  block bootstrap ({NBOOT} draws, {BLOCK_DEG:.0f}-degree blocks, {nb} blocks): rule window reproduced in "
        f"{same:.0%}; start 90% {tname(int(np.percentile(bw[:, 0], 5)))}..{tname(int(np.percentile(bw[:, 0], 95)))}, "
        f"end 90% {tname(int(np.percentile(bw[:, 1], 5)))}..{tname(int(np.percentile(bw[:, 1], 95)))}")
    big = [m for m in range(12) if A[m] / A.sum() >= 0.05]
    say("  share booked in the ignition year, 90% interval, months with >= 5% of burned area: "
        + "; ".join(f"{MON[m]} {np.nanpercentile(f0b[:, m], 5):.0%}-{np.nanpercentile(f0b[:, m], 95):.0%}"
                    for m in big))
    for lab, sub in (("GFC years <= 2012", [g for g in Gs if g <= 2012]), ("GFC years >= 2013", [g for g in Gs if g >= 2013])):
        bs, _, _, Abs = fit_window(B, L, sub, w, blk)
        wv = shortest_window(timeline(bs, Abs.sum(0)), SHARE)
        say(f"  split {lab:18s}: rule window {tname(wv[0])} .. {tname(wv[1])} (holds {wv[2]:.1%})")
    return dict(beta=beta, A=A, c=c, win=np.array(win[SHARE][:2]), boot_win=bw, boot_f0=f0b, Gs=np.array(Gs), n=n)


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    for name, r in REGIONS.items():
        res[name] = run_region(name, r, rng)
    p = res["pilot"]["win"]
    say("\n" + "=" * 100)
    say(f"pilot check: the article uses June-September (t = 5..8); the rule gives {tname(int(p[0]))}..{tname(int(p[1]))}"
        f" -> {'reproduced' if tuple(p) == (5, 8) else 'NOT reproduced, see the pilot table'}")
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")
    np.savez(OUT_NPZ, cols=np.array(COLS), **{f"{k}_{q}": v for k, d in res.items() for q, v in d.items()})
    say(f"written {OUT_TXT}, {OUT_NPZ}")


if __name__ == "__main__":
    main()
