"""Feasibility arithmetic for taking the regional analyses global.

The question is not whether a global map can be drawn -- script 20 already does that -- but whether the
temperature response, which is the article's scientific core, can be estimated per region rather than once for
the Pacific pilot. That needs, in each region: enough forest cells, enough fire events to fit a frequency and a
severity part, and a temperature record. This script counts what is actually available, so the answer is an
arithmetic one rather than an impression.

Reads: out/wu/gee_global_8km.nc (tc2000_mean, loss_nat_gfw, biome, mat, map) -- the same file ED Fig. 5 uses.
Usage: python -E -P tools_global_feasibility.py
"""
import os
import sys

import numpy as np
import xarray as xr

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
AN = r"C:\Users\DELL\Desktop\MSD-data\analysis"
TC_MIN = 10.0                      # per cent canopy, as script 20
# WWF biome codes that carry forest, with short names
BIOME = {1: "tropical moist broadleaf", 2: "tropical dry broadleaf", 3: "tropical conifer",
         4: "temperate broadleaf", 5: "temperate conifer", 6: "boreal/taiga",
         7: "tropical savanna", 8: "temperate savanna", 9: "flooded savanna",
         10: "montane grassland", 11: "tundra", 12: "mediterranean", 13: "desert xeric", 14: "mangrove"}

d = xr.open_dataset(os.path.join(AN, "out", "wu", "gee_global_8km.nc"))
tc = d.tc2000_mean.values
bio = d.biome.values
bio = np.where(np.isfinite(bio), bio, np.nan)
loss = d.loss_nat_gfw.values                       # (year, lat, lon), share of the cell lost
ny = loss.shape[0]
forest = tc > TC_MIN

print(f"grid {tc.shape[0]} x {tc.shape[1]} at 1/12 degree; {ny} years")
print(f"forest cells (canopy > {TC_MIN:.0f}%): {forest.sum():,} of {tc.size:,} ({forest.mean():.1%})")
print(f"pilot for comparison: 1,803 cells x 22 years = 39,666 cell-years\n")

ev = (loss > 1e-4) & forest[None]                  # event definition as in the article: loss above 1e-4 of the canopy
print(f"{'biome':28s} {'cells':>9s} {'cell-years':>11s} {'events':>9s} {'ev rate':>8s} "
      f"{'x pilot rows':>12s} {'INLA':>6s}")
rows = []
for code, name in sorted(BIOME.items()):
    m = forest & (bio == code)
    n = int(m.sum())
    if n == 0:
        continue
    e = int(ev[:, m].sum())
    cy = n * ny
    rows.append((name, n, cy, e, e / max(cy, 1)))
    # A SPDE field on much more than ~50k rows is not practical on this machine (the pilot takes ~1 min at 39,666)
    verdict = "ok" if cy <= 60_000 else ("split" if cy <= 2_000_000 else "no")
    print(f"  {name:26s} {n:9,} {cy:11,} {e:9,} {e / max(cy, 1):8.3%} {cy / 39666:12.1f} {verdict:>6s}")

tot_n = sum(r[1] for r in rows)
tot_cy = sum(r[2] for r in rows)
tot_e = sum(r[3] for r in rows)
print(f"\n  {'all forest biomes':26s} {tot_n:9,} {tot_cy:11,} {tot_e:9,} {tot_e / tot_cy:8.3%} "
      f"{tot_cy / 39666:12.1f}")
