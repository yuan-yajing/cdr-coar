"""Probe the global 1/12-degree fields before using them in 20_global_coar.py: ranges, missing-value conventions
and how many cells survive each mask. Usage: python -E -P tools_global_probe.py"""
import sys
import numpy as np
import xarray as xr

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WU = "C:/Users/DELL/Desktop/MSD-data/analysis/out/wu"
ds = xr.open_dataset(WU + "/gee_global_8km.nc")

for v in ("tc2000_mean", "biome", "managed_frac"):
    a = ds[v].values
    print(f"{v}: shape {a.shape} dtype {a.dtype}  finite {np.isfinite(a).mean():.3f}  "
          f"min {np.nanmin(a):.4g} max {np.nanmax(a):.4g}  zeros {np.mean(a == 0):.3f}")

a = ds["tc2000_mean"].values
print(f"tc2000 > 10: {np.mean(a > 10):.4f} of all cells = {int((a > 10).sum()):,}")

ln = ds["loss_nat_gfw"].values
print(f"loss_nat_gfw: shape {ln.shape}  finite {np.isfinite(ln).mean():.3f}  "
      f"min {np.nanmin(ln):.4g} max {np.nanmax(ln):.4g}")
r = np.nanmean(ln, axis=0)
print(f"mean rate: finite {np.isfinite(r).mean():.3f}  nonzero {np.mean(r > 0):.4f}  "
      f"median over nonzero {np.median(r[r > 0]):.4g}")

b = ds["biome"].values
u, cnt = np.unique(np.rint(b[np.isfinite(b)]).astype(int), return_counts=True)
print("biome codes:", dict(zip(u.tolist(), cnt.tolist())))

# the coarsening used by 20: how many 1/12-deg cells per 0.5-deg cell have FINITE tc2000?
f = 6
ny, nx = a.shape[0] // f * f, a.shape[1] // f * f
blk = a[:ny, :nx].reshape(ny // f, f, nx // f, f)
n = np.isfinite(blk).sum(axis=(1, 3))
print(f"\nat 0.5 deg (f={f}): max cells-with-data per block {n.max()} (so MIN_N must be <= {n.max()})")
print(f"blocks with n >= 30: {int((n >= 30).sum()):,}; n >= 18: {int((n >= 18).sum()):,}")
tcm = np.nanmean(blk, axis=(1, 3))
print(f"blocks with mean cover > 10 %: {int(np.nansum(tcm > 10)):,}")
