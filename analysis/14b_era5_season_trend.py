"""14b - Observed fire-season versus annual warming at the pilot cells and in the WNA box, ERA5 1981-2022.

Checks whether the amplification of June-September warming over annual warming that the CMIP6 Atlas gives for the
AR6 region WNA (14_fire_season_ratio.py) also holds at the pilot cells. Linear trends 1981-2022 of the pilot-mean
(nearest ERA5 point of each cell, as in 04b) annual and June-September 2 m temperature. ERA5 covers 32-49.5 N,
125-116 W here, so the comparison is within the pilot box only.

Run: python -I 14b_era5_season_trend.py   (appends to out/14_fire_season_ratio.txt)
"""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.stdout.reconfigure(encoding="utf-8")
ROOT = "D:/download/CoaR"
t = xr.open_dataset(os.path.join(ROOT, "data", "era5_t2m_pacific_1981_2022.nc")).t2m
c = pd.read_csv(os.path.join(ROOT, "out", "m1_cells.csv"))
pts = t.sel(latitude=xr.DataArray(c.lat.values), longitude=xr.DataArray(c.lon.values), method="nearest")
mon = pts.valid_time.dt.month
yr = pts.valid_time.dt.year
ann = pts.groupby(yr).mean().mean("dim_0").values
jjas = pts.where(mon.isin([6, 7, 8, 9])).groupby(yr).mean().mean("dim_0").values
years = np.unique(yr.values)
out = ["", "14b - ERA5 1981-2022, pilot-cell mean (nearest point of each of the 1,803 cells), linear trends:"]
for lab, (y0, y1) in (("1981-2022", (1981, 2022)), ("2001-2022", (2001, 2022))):
    k = (years >= y0) & (years <= y1)
    sa = 10 * np.polyfit(years[k], ann[k], 1)[0]
    sj = 10 * np.polyfit(years[k], jjas[k], 1)[0]
    out.append(f"  {lab}: annual {sa:+.3f} K/decade, June-September {sj:+.3f} K/decade, ratio {sj / sa:.2f}")
out.append("  (a trend ratio over 42 years mixes forced warming with internal variability; it is a consistency check "
           "of the sign of the seasonal amplification, not an estimate of it)")
print("\n".join(out))
with open(os.path.join(ROOT, "out", "14_fire_season_ratio.txt"), "a", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
