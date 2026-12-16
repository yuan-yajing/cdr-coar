"""Why does 20_global_coar.py give a much higher rate on the pilot cells than the article's hazard?

Compares, on the pilot cells only:
  (a) the article's per-cell base rate (Cox fit + LANDFIRE replacement floor), out/wu/cox_hazard.npz
  (b) the article's raw observed loss rate at 1/6 degree, out/wu/pacific_fire_other_16km.npz
  (c) what 20_global_coar.py derives from the global 1/12-degree field at 0.5 degree
to find out whether the difference is the aggregation, the canopy division or the shrinkage/floor.
Usage: python -E -P tools_global_pilot_check.py"""
import sys
import numpy as np
import pandas as pd
import xarray as xr

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WU = "C:/Users/DELL/Desktop/MSD-data/analysis/out/wu"
c = pd.read_csv(WU + "/inla_pacific_cells.csv").sort_values("cell")
print(f"pilot cells {len(c):,}; lat {c.lat.min():.2f}..{c.lat.max():.2f}, lon {c.lon.min():.2f}..{c.lon.max():.2f}")

hz = np.load(WU + "/cox_hazard.npz")
print("cox_hazard keys:", list(hz.keys()))
for k in hz.keys():
    a = hz[k]
    if a.ndim == 1 and a.size == len(c):
        print(f"  (a) {k}: median {100 * np.nanmedian(a):.3f} %/yr, 10-90% "
              f"{100 * np.nanpercentile(a, 10):.3f}-{100 * np.nanpercentile(a, 90):.3f}")

z = np.load(WU + "/pacific_fire_other_16km.npz")
fire, other, zlat, zlon = z["fire"], z["other"], z["lat"], z["lon"]
tot = (fire + other).mean(0)                       # mean annual loss, share of CANOPY (script 89 output)
i = np.abs(zlat[:, None] - c.lat.values[None]).argmin(0)
j = np.abs(zlon[:, None] - c.lon.values[None]).argmin(0)
rp = tot[i, j]
print(f"  (b) observed 1/6-deg loss rate on the pilot cells: median {100 * np.nanmedian(rp):.3f} %/yr, "
      f"10-90% {100 * np.nanpercentile(rp, 10):.3f}-{100 * np.nanpercentile(rp, 90):.3f}; "
      f"zeros {np.mean(rp == 0):.1%}")

ds = xr.open_dataset(WU + "/gee_global_8km.nc")
glat, glon = ds["lat"].values, ds["lon"].values
tc = ds["tc2000_mean"].values
ln = ds["loss_nat_gfw"].values.mean(0)
gi = np.abs(glat[:, None] - c.lat.values[None]).argmin(0)
gj = np.abs(glon[:, None] - c.lon.values[None]).argmin(0)
area_rate = ln[gi, gj]
cover = tc[gi, gj]
print(f"  (c) global 1/12-deg loss_nat_gfw at the pilot cells, as a share of cell AREA: "
      f"median {100 * np.nanmedian(area_rate):.4f} %/yr")
print(f"      canopy cover there: median {np.nanmedian(cover):.1f} %")
with np.errstate(invalid="ignore", divide="ignore"):
    canopy_rate = area_rate / np.clip(cover / 100, 0.02, None)
print(f"      divided by cover -> share of canopy: median {100 * np.nanmedian(canopy_rate):.3f} %/yr")
print(f"      ratio (c)/(b) of the medians: {np.nanmedian(canopy_rate) / np.nanmedian(rp):.2f}")

# is the 1/6-degree record itself a share of canopy, or of area?
print("\nis (b) a share of canopy or of area? script 89 says 'occupying tree-canopy fraction'.")
print(f"  (b) median {100 * np.nanmedian(rp):.3f} %/yr vs (c) area-based median {100 * np.nanmedian(area_rate):.4f} %/yr"
      f"  -> ratio {np.nanmedian(rp) / max(np.nanmedian(area_rate), 1e-12):.2f}")

# 0.5-degree aggregation: does averaging over 36 cells raise or lower the rate at the pilot?
f = 6
ny, nx = tc.shape[0] // f * f, tc.shape[1] // f * f
blk_rate = ln[:ny, :nx].reshape(ny // f, f, nx // f, f).mean(axis=(1, 3))
blk_tc = tc[:ny, :nx].reshape(ny // f, f, nx // f, f).mean(axis=(1, 3))
clat = glat[:ny].reshape(-1, f).mean(1)
clon = glon[:nx].reshape(-1, f).mean(1)
ci = np.abs(clat[:, None] - c.lat.values[None]).argmin(0)
cj = np.abs(clon[:, None] - c.lon.values[None]).argmin(0)
with np.errstate(invalid="ignore", divide="ignore"):
    half = blk_rate[ci, cj] / np.clip(blk_tc[ci, cj] / 100, 0.02, None)
print(f"\nat 0.5 deg on the pilot cells: cover median {np.nanmedian(blk_tc[ci, cj]):.1f} %, "
      f"canopy rate median {100 * np.nanmedian(half):.3f} %/yr")
print(f"  distinct 0.5-deg cells covered: {len(set(zip(ci.tolist(), cj.tolist())))}")
