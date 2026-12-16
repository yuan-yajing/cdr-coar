"""34c (prepare) - The drought index D of the plan's Eq. (11) at the pilot cells, observed and projected.

Observed  D_it = SPEIbase v2.11 SPEI-12 of September of year t (October t-1 .. September t; the water year that ends
          with the fire season of convention cur), the 0.5-degree point nearest to each pilot cell, 2001-2022.
          SPEIbase is CRU TS 4.09 precipitation minus FAO-56 Penman-Monteith PET (MSD-data/spei/spei12.nc).
Projected the CMIP6 SPEI-12 of CDR script 78 (24 models, the same FAO-56 formula, each model standardized on its
          own 1985-2014): per model the period mean of SPEI-12 ('mean') minus the baseline mean ('ref_mean') for
          2021-2050 and 2071-2100, SSP3-7.0 taken as the mean of SSP2-4.5 and SSP5-8.5 (as the temperature of 09:
          cmip6_deltas.nc), the 1-degree point nearest to each cell (CDR 87's lookup), multi-model mean.
          Baseline: the changes are relative to 1985-2014 (centre 1999.5) while the century replay is relative to
          2001-2022 (centre 2011.5); the change already reached by 2011.5 is removed by linear interpolation between
          1999.5 (0) and 2035.5 (near): dD(2035) = near - near/3, dD(2085) = far - near/3. The unadjusted changes are
          kept as a sensitivity (larger drying).
          Known limit (stated in CDR 78): FAO-56 has a fixed surface resistance, so it leaves out the stomatal
          closure under higher CO2 and overstates future drying.
Missing values (nearest point without data) are filled with the state median, as CDR 88 does for its multipliers.
Output: out/34c_spei_pilot.csv (cell, year, spei), out/34c_dD.npz, out/34c_prepare.txt
"""
import os
import sys
import numpy as np
import pandas as pd
import xarray as xr

OUT = r"D:\download\CoaR\out"
MSD = r"C:\Users\DELL\Desktop\MSD-data"
SPEI = os.path.join(MSD, "spei", "spei12.nc")
CM = os.path.join(MSD, "analysis", "out", "wu", "cmip6_spei")
YEARS = range(2001, 2023)
LOG = []


def say(s=""):
    print(s)
    LOG.append(s)


def fill_state(v, st):
    v = v.copy()
    n = 0
    for k in np.unique(st):
        m = (st == k) & ~np.isfinite(v)
        n += int(m.sum())
        v[m] = np.nanmedian(v[st == k])
    return v, n


def main():
    cl = pd.read_csv(os.path.join(OUT, "r_pilot_cells.csv"), float_precision="round_trip").sort_values("cell")
    lat, lon, st = cl.lat.values, cl.lon.values, cl.state.values
    say(__doc__.split("\n")[0])
    say(f"pilot cells {len(cl)}")
    # observed
    x = xr.open_dataset(SPEI).spei
    t = x.time.dt
    x = x.isel(time=np.where((t.month.values == 9) & (t.year.values >= 2001) & (t.year.values <= 2022))[0])
    yrs = x.time.dt.year.values
    assert list(yrs) == list(YEARS)
    p = x.sel(lat=xr.DataArray(lat, dims="cell"), lon=xr.DataArray(lon, dims="cell"), method="nearest")
    dlat = np.abs(p.lat.values - lat).max()
    dlon = np.abs(p.lon.values - lon).max()
    V = p.values.astype("float64")                                         # (year, cell)
    bad = ~np.isfinite(V).all(0)
    say(f"SPEIbase: nearest point within {dlat:.3f} deg lat, {dlon:.3f} deg lon; cells without data at the nearest "
        f"point {int(bad.sum())}")
    for i in range(len(YEARS)):
        V[i], _ = fill_state(V[i], st)
    rows = pd.DataFrame(dict(cell=np.repeat(cl.cell.values[None], len(YEARS), 0).ravel(),
                             year=np.repeat(np.array(YEARS)[:, None], len(cl), 1).ravel(), spei=V.ravel()))
    rows.to_csv(os.path.join(OUT, "34c_spei_pilot.csv"), index=False)
    ym = V.mean(1)
    say(f"pilot-mean D 2001-2022: mean {ym.mean():+.2f}, sd {ym.std(ddof=1):.2f}, min {ym.min():+.2f} "
        f"({YEARS[int(ym.argmin())]}), max {ym.max():+.2f} ({YEARS[int(ym.argmax())]}); cell-year sd {V.std():.2f}")
    # projected
    i = np.clip(np.rint((lat + 89.5) / 1.0).astype(int), 0, 179)
    j = np.clip(np.rint((lon + 179.5) / 1.0).astype(int), 0, 359)
    fs = sorted(f for f in os.listdir(CM) if f.endswith(".npz") and not f.startswith("sm_"))
    near, far, names = [], [], []
    for f in fs:
        z = np.load(os.path.join(CM, f), allow_pickle=False)
        d = (z["mean"][1:3] - z["ref_mean"][None, None]).mean(0)[:, i, j].astype("float64")   # (period, cell)
        if not np.isfinite(d).any():
            say(f"  {f}: no values at the pilot cells, left out")
            continue
        near.append(fill_state(d[0], st)[0]); far.append(fill_state(d[1], st)[0]); names.append(f[:-4])
    near, far = np.array(near), np.array(far)
    nn = int((~np.isfinite(near)).sum() + (~np.isfinite(far)).sum())
    assert nn == 0, nn
    a_n, a_f = near.mean(0), far.mean(0)
    dD = {"near": a_n - a_n / 3, "far": a_f - a_n / 3, "near_unadj": a_n, "far_unadj": a_f}
    say(f"CMIP6 SPEI-12 change, {len(names)} models, SSP3-7.0 as mean of SSP2-4.5 and SSP5-8.5 (pilot-mean, "
        f"z units; negative = drier):")
    for k in ("near", "far"):
        pm = (near if k == "near" else far).mean(1)
        say(f"  {k:4s} vs 1985-2014: multi-model mean {pm.mean():+.2f}, model range {pm.min():+.2f} .. {pm.max():+.2f}, "
            f"models drier {int((pm < 0).sum())}/{len(pm)}")
    say(f"  used (vs 2001-2022, linear removal of the change by 2011.5): 2035 {dD['near'].mean():+.2f}, "
        f"2085 {dD['far'].mean():+.2f}; cell range 2085 {dD['far'].min():+.2f} .. {dD['far'].max():+.2f}")
    np.savez(os.path.join(OUT, "34c_dD.npz"), models=np.array(names), near_models=near, far_models=far, **dD)
    with open(os.path.join(OUT, "34c_prepare.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    sys.exit(main())
