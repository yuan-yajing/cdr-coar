"""28a - Data for the regional base hazard: the article's Cox model (CDR scripts 91, 105) on every region.

The article's base fire and other-disturbance rates (Cox_clim, CDR 105_cox_pilot.py) come from a cloglog frequency
model and a gamma severity model with covariates (CDR 105_cox_prepare.py, 91_inla_prepare.py):
  fwi   FWI 95th percentile of the calendar year (CDR script 73, CEMS GEFF v4.1, 0.25 degree), standardised within
        the cell over 2001-2022
  sm    ERA5 root-zone soil moisture (0-100 cm, layer-thickness weights 0.07/0.21/0.72), mean over the summer
        months June-September, standardised within the cell over 2001-2022
  fwic, smc  the 2001-2015 means of the same two quantities, standardised across cells
Events and severities as 26b (loss above 1e-4 of the canopy).

What changes by region, and why (fixed before any fit):
  sm months: the article's June-September is the pilot's fire season (25b: 93.0% of forest burned area). For the
       other regions the same role is played by their own 25b fire season ending in the GFC year (the cur
       convention of 26b): south-east Australia October(G-1)-February(G), Mediterranean June-September of G.
       June-September in Australia would be winter.
  fwi: kept as the calendar year, as in the article. Script 73 made no fire year, so for south-east Australia the
       calendar-year p95 mixes the end of one season with the start of the next. Only the anomaly is affected; the
       base rate sets the anomalies to zero. A fire-season FWI from the daily files in D:/CEMS_FWI is possible
       but not done here.
  cells: pilot = the article's 1,803 cells (inla_pacific_cells.csv); the other two rebuilt with 26b's functions,
       so the Mediterranean does not wait for its ERA5 temperature (and south-east Australia must equal
       r_se_australia_cells.csv).
Interface check: on the pilot every column must equal CDR out/wu/cox_pacific.csv (ev/sev identical or within
1e-6, covariates within 1e-6 standard deviations).

Usage: python -E -P 28a_cox_region_prepare.py
Output: out/cox_<region>.csv (cell, year, ev_/sev_ fire and other, fwi, sm, fwic, smc), out/cox_<region>_cells.csv
        (cell, x_km, y_km, lat, lon), out/28a_cox_region_prepare.txt
"""
import glob
import importlib.util as ilu
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


R26 = _load("r26b", os.path.join(HERE, "26b_region_prepare.py"))
OUT, WU, YEARS = R26.OUT, R26.WU, R26.YEARS
FWI = os.path.join(WU, "fwi_annual_025.npz")
SM_FILES = r"D:/ERA5_SM/swvl_*.grib"
SM_W = {"swvl1": 0.07, "swvl2": 0.21, "swvl3": 0.72}
TOL = 1e-6
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def cells(name):
    """lat, lon, F, O (year, cell) and the cells table of a region."""
    if name == "pilot":
        # round_trip: pandas' default parser moved some x_km/y_km by one float64 step (4.5e-13 km), and that alone
        # changed the INLA mesh from the article's 1,934 nodes to 1,905, and with it the field u by up to 1.07 at
        # single cells (first 28c run, FAIL). Fitting the article's own cox_pacific.csv with 28b gave 1,934 nodes and
        # the article's coefficients to 1e-4, so the coordinates were the only cause. Why one step moves fmesher's
        # mesh was not examined.
        cl = pd.read_csv(os.path.join(WU, "inla_pacific_cells.csv"), float_precision="round_trip")
        W = R26.window6((-125.0, -114.0), (32.0, 49.0))
        i = np.rint((W["lat"][0] - cl.lat.values) * 6).astype(int)
        j = np.rint((cl.lon.values - W["lon"][0]) * 6).astype(int)
        F, O = np.nan_to_num(W["fire"][:, i, j]), np.nan_to_num(W["other"][:, i, j])
        return cl.lat.values, cl.lon.values, F, O, cl[["cell", "x_km", "y_km", "lat", "lon"]]
    W = R26.window6(R26.REG[name]["lon"], R26.REG[name]["lat"])
    lat, lon, F, O = R26.loss_records(W, R26.select_cells(name, W))
    from rasterio.warp import transform
    x, y = transform("EPSG:4326", R26.CRS[name], lon.tolist(), lat.tolist())
    cl = pd.DataFrame(dict(cell=np.arange(1, len(lat) + 1), x_km=np.array(x) / 1000, y_km=np.array(y) / 1000,
                           lat=lat, lon=lon))
    return lat, lon, F, O, cl


def fwi_at(lat, lon):
    """Calendar-year FWI p95 at the cells, (22, n); indexing of 91_inla_prepare.py:61-64."""
    f = np.load(FWI)
    fy = f["years"]
    fi = np.clip(np.rint((89.875 - lat) / 0.25).astype(int), 0, 719)
    fj = np.clip(np.rint((lon + 179.875) / 0.25).astype(int), 0, 1439)
    a = f["p95"][(fy >= 2001) & (fy <= 2022)][:, fi, fj].astype("float64")
    assert a.shape[0] == len(YEARS)
    return a


def sm_regions(reqs):
    """Root-zone soil moisture, mean over each region's season months ending in G, for all regions in one pass.

    reqs: name -> (lat, lon, months). Returns name -> (22, n). The pixel choice and the weights are those of
    91_inla_prepare.py:30-49 (nearest 0.25-degree point, lat 90 -> -90, lon 0 -> 359.75)."""
    import eccodes
    need, acc, cnt, ix = {}, {}, {}, {}
    for name, (lat, lon, months) in reqs.items():
        il = np.rint((90.0 - lat) / 0.25).astype(int)
        io = np.rint((lon % 360) / 0.25).astype(int) % 1440
        ix[name] = (il, io)
        acc[name] = np.zeros((len(YEARS), len(lat)))
        cnt[name] = np.zeros(len(YEARS))
        for g, G in enumerate(YEARS):
            for ym in R26.season_months(tuple(months), int(G), 0):
                need.setdefault(ym, []).append((name, g))
    for fn in sorted(glob.glob(SM_FILES)):
        with open(fn, "rb") as fh:
            while (h := eccodes.codes_grib_new_from_file(fh)) is not None:
                dd = eccodes.codes_get(h, "dataDate")
                ym = (dd // 10000, dd // 100 % 100)
                if ym in need:
                    sn = eccodes.codes_get(h, "shortName")
                    v = eccodes.codes_get_values(h).reshape(721, 1440)
                    for name, g in need[ym]:
                        il, io = ix[name]
                        acc[name][g] += SM_W[sn] * v[il, io]
                        if sn == "swvl1":
                            cnt[name][g] += 1
                eccodes.codes_release(h)
    out = {}
    for name, (_, _, months) in reqs.items():
        assert np.all(cnt[name] == len(months)), f"{name}: months found per year {cnt[name]}"
        out[name] = acc[name] / cnt[name][:, None]
    return out


def assemble(F, O, fwi, sm):
    """Cell-year frame of 91 + 105: anomalies within the cell, climatologies across cells."""
    n = F.shape[1]
    z = lambda a: (a - np.nanmean(a, 0)) / np.where(np.nanstd(a, 0) > 0, np.nanstd(a, 0), 1)    # 91:66
    zs = lambda a: (a - np.nanmean(a)) / np.nanstd(a)                                             # 105:50
    tr = (YEARS >= 2001) & (YEARS <= 2015)
    fwic, smc = np.nanmean(fwi[tr], 0), np.nanmean(sm[tr], 0)
    d = pd.DataFrame(dict(cell=np.tile(np.arange(1, n + 1), len(YEARS)), year=np.repeat(YEARS, n)))
    for k, X in (("fire", F), ("other", O)):
        x = X.ravel()
        d[f"ev_{k}"] = (x > R26.THR_N).astype(int)
        d[f"sev_{k}"] = np.where(x > R26.THR_N, x, np.nan)
    d["fwi"] = np.nan_to_num(z(fwi)).ravel()
    d["sm"] = np.nan_to_num(z(sm)).ravel()
    d["fwic"] = np.tile(np.nan_to_num(zs(fwic)), len(YEARS))
    d["smc"] = np.tile(np.nan_to_num(zs(smc)), len(YEARS))
    miss = dict(fwi=int(np.isnan(fwi).all(0).sum()), sm=int(np.isnan(sm).all(0).sum()))
    return d, miss


def check_pilot(d):
    ref = pd.read_csv(os.path.join(WU, "cox_pacific.csv")).sort_values(["year", "cell"]).reset_index(drop=True)
    d = d.sort_values(["year", "cell"]).reset_index(drop=True)
    ok = len(ref) == len(d) and (ref.cell.values == d.cell.values).all() and (ref.year.values == d.year.values).all()
    res = {}
    for c in ("ev_fire", "ev_other"):
        res[c] = int((ref[c].values != d[c].values).sum())
    for c in ("sev_fire", "sev_other", "fwi", "sm", "fwic", "smc"):
        a, b = ref[c].values, d[c].values
        same_nan = np.array_equal(np.isnan(a), np.isnan(b))
        res[c] = float(np.nanmax(np.abs(a - b))) if same_nan else np.inf
    ok = ok and all(res[c] == 0 for c in ("ev_fire", "ev_other")) and all(res[c] < TOL for c in res if c[:2] != "ev")
    say("  interface check against CDR out/wu/cox_pacific.csv: "
        + ", ".join(f"{k} {'mismatches ' + str(v) if k[:2] == 'ev' else f'{v:.1e}'}" for k, v in res.items())
        + f" -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    names = ("pilot", "se_australia", "mediterranean")
    months = {k: tuple(int(m) for m in np.load(R26.SB)[f"{k}_months"]) for k in names}
    got = {k: cells(k) for k in names}
    say("soil-moisture months (fire season of 25b ending in the GFC year): "
        + "; ".join(f"{k} {months[k]}" for k in names))
    sm = sm_regions({k: (got[k][0], got[k][1], months[k]) for k in names})
    ok = True
    for k in names:
        lat, lon, F, O, cl = got[k]
        say("=" * 100)
        d, miss = assemble(F, O, fwi_at(lat, lon), sm[k])
        say(f"{k}: {len(cl):,} cells, {len(d):,} cell-years; fire event rate {d.ev_fire.mean():.1%}, other "
            f"{d.ev_other.mean():.1%}; cells without any FWI value {miss['fwi']}, without soil moisture {miss['sm']}")
        say(f"  cross-cell correlation of the climatologies fwic-smc {np.corrcoef(d.fwic[:len(cl)], d.smc[:len(cl)])[0, 1]:+.2f}")
        if k == "pilot":
            ok = check_pilot(d)
        else:
            ref = os.path.join(OUT, f"r_{k}_cells.csv")
            if os.path.exists(ref):
                r = pd.read_csv(ref)
                same = len(r) == len(cl) and np.allclose(r[["lat", "lon"]].values, cl[["lat", "lon"]].values)
                say(f"  cells equal 26b's {os.path.basename(ref)}: {same}")
                ok = ok and same
        d.to_csv(os.path.join(OUT, f"cox_{k}.csv"), index=False)
        cl.to_csv(os.path.join(OUT, f"cox_{k}_cells.csv"), index=False)
    say("\ninterface checks: " + ("PASS" if ok else "FAIL -- do not use the outputs"))
    with open(os.path.join(OUT, "28a_cox_region_prepare.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
