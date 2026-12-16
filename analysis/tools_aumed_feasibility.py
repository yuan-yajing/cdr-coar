"""Can Australia and the Mediterranean go through the pilot's full chain? Counting, not guessing.

The pilot chain fits a Cox-type model (cloglog frequency + gamma severity, year iid + SPDE) to GFC fire loss on
a 1/6-degree grid: 1,803 forest cells x 22 years. This counts the same quantities for two candidate regions from
the global fire/other split the CDR article already made (MSD-data script 113), at its native 1/12 degree and
aggregated 2x2 to 1/6 degree as the pilot, so the INLA problem size and the number of fire events are numbers.

It also reports the share of each region's 22-year fire loss that falls in its single worst year, because a
region whose record is dominated by one season (Australia 2019/20) gives a year effect estimated from one point.

Reads (derived data of the CDR analysis, not downloads):
  MSD-data/analysis/out/wu/gfc_fire_other_global.nc  loss_fire, loss_other (year, lat, lon), share of cell area
  MSD-data/analysis/out/wu/gee_global_8km.nc          tc2000_mean, biome (same grid)
  MSD-data/analysis/out/wu/cmip6_deltas.nc            only to report whether it covers the two regions
Usage: python -E -P tools_aumed_feasibility.py
"""
import os
import sys

import numpy as np
import xarray as xr

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WU = r"C:\Users\DELL\Desktop\MSD-data\analysis\out\wu"
TC_MIN, THR = 10.0, 1e-4          # canopy threshold of script 20; event threshold THR_N of 105_cox_prepare.py
PILOT = dict(cells=1803, years=22)

# Boxes. The Mediterranean box is the one of CDR script 77 (Portugal, Spain, France, Italy, Greece live in it),
# cut at 46 N so that it is Mediterranean rather than all of France; the biome-12 count is the stricter version.
REG = {
    "Australia (all)":          dict(lon=(112.0, 154.0), lat=(-44.0, -10.0), biome=None),
    "SE Australia (Black Summer)": dict(lon=(140.0, 154.0), lat=(-39.5, -28.0), biome=None),
    "SE Australia + Tasmania":  dict(lon=(140.0, 154.0), lat=(-44.0, -28.0), biome=None),
    "N Australia (north of 20S)": dict(lon=(112.0, 154.0), lat=(-20.0, -10.0), biome=None),
    "SW Australia":             dict(lon=(112.0, 125.0), lat=(-36.0, -28.0), biome=None),
    "Mediterranean box":        dict(lon=(-10.0, 30.0), lat=(34.0, 46.0), biome=None),
    "Mediterranean biome 12":   dict(lon=(-10.0, 30.0), lat=(34.0, 46.0), biome=12),
    "Pacific pilot (check)":    dict(lon=(-125.0, -116.0), lat=(32.0, 49.0), biome=None),
}

f = xr.open_dataset(os.path.join(WU, "gfc_fire_other_global.nc"))
g = xr.open_dataset(os.path.join(WU, "gee_global_8km.nc"))
print("fire/other file vars:", list(f.data_vars), "dims:", dict(f.sizes))
yrs = f["year"].values if "year" in f.coords else np.arange(f.sizes[list(f.sizes)[0]])
print(f"years {int(yrs[0])}-{int(yrs[-1])} ({len(yrs)})\n")

lat = f["lat"].values
lon = f["lon"].values
fire = f["loss_fire"].values                       # (year, lat, lon)
tc = g["tc2000_mean"].values
bio = g["biome"].values
assert tc.shape == fire.shape[1:], (tc.shape, fire.shape)


def coarsen2(a):
    """2x2 block mean on the last two axes (1/12 -> 1/6 degree), trimming an odd edge."""
    ny, nx = a.shape[-2] // 2 * 2, a.shape[-1] // 2 * 2
    a = a[..., :ny, :nx]
    return a.reshape(a.shape[:-2] + (ny // 2, 2, nx // 2, 2)).mean(axis=(-3, -1))


print(f"{'region':30s} {'scale':>6s} {'cells':>7s} {'cell-yr':>8s} {'x pilot':>8s} {'events':>7s} "
      f"{'ev rate':>8s} {'sev>1':>6s} {'worst yr':>9s} {'its share':>9s}")
for name, r in REG.items():
    la = (lat >= r["lat"][0]) & (lat <= r["lat"][1])
    lo = (lon >= r["lon"][0]) & (lon <= r["lon"][1])
    sub_f = fire[:, la][:, :, lo]
    sub_tc = tc[la][:, lo]
    sub_b = bio[la][:, lo]
    for scale in ("1/12", "1/6"):
        if scale == "1/6":
            ff = coarsen2(np.nan_to_num(sub_f))
            tt = coarsen2(np.nan_to_num(sub_tc))
            bb = coarsen2((sub_b == r["biome"]).astype(float)) >= 0.5 if r["biome"] else None
        else:
            ff, tt = np.nan_to_num(sub_f), np.nan_to_num(sub_tc)
            bb = (sub_b == r["biome"]) if r["biome"] else None
        m = tt > TC_MIN
        if bb is not None:
            m &= bb
        n = int(m.sum())
        if n == 0:
            print(f"  {name:28s} {scale:>6s} {0:7d}")
            continue
        x = ff[:, m]                                # (year, cell), share of cell area
        # loss as a share of the canopy, as the article's severity (sev = loss / canopy share)
        canopy = tt[m] / 100.0
        sev = x / canopy[None]
        ev = sev > THR
        cy = n * x.shape[0]
        by_year = (x * 1.0).sum(1)
        wk = int(np.argmax(by_year))
        share = by_year[wk] / max(by_year.sum(), 1e-30)
        print(f"  {name:28s} {scale:>6s} {n:7,} {cy:8,} {cy / (PILOT['cells'] * PILOT['years']):8.1f} "
              f"{int(ev.sum()):7,} {ev.mean():8.1%} {int((sev > 1).sum()):6d} {int(yrs[wk]):9d} {share:9.1%}")

c = xr.open_dataset(os.path.join(WU, "cmip6_deltas.nc"))
print("\ncmip6_deltas.nc vars:", list(c.data_vars)[:8], "dims:", dict(c.sizes))
for k in ("lat", "lon"):
    if k in c.coords:
        v = c[k].values
        print(f"  {k}: {v.min():.2f} .. {v.max():.2f} ({v.size})")
