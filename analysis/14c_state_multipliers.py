"""14c - State medians of the ceiling-A headroom and of the 2080s fire multiplier of the interannual response under
ceiling A (Results, Extended Data Fig. 3d,e), from 09/10 outputs; old (annual warming, backup) and new (fire season).
Run: python -I 14c_state_multipliers.py   (appends to out/14_fire_season_ratio.txt)"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = "D:/download/CoaR"
OUT = os.path.join(ROOT, "out")
AN = r"C:\Users\DELL\Desktop\MSD-data\analysis"
cells = pd.read_csv(os.path.join(OUT, "m1_cells.csv")).sort_values("cell")
rall = np.load(os.path.join(OUT, "10_landfire_rates.npz"))["allfire"]
r0 = np.load(os.path.join(AN, "out", "wu", "cox_hazard.npz"))["Cox_floor_fire"]


def sat(r0, b, dT, cap):
    c = np.maximum(cap, r0)
    return c / (1 + (c / r0 - 1) * np.exp(-b * dT))


def run(z9, t10, lab):
    m = re.search(r"warming \((?:annual mean|fire season), pilot\): 2030s ([0-9.]+) K, 2080s ([0-9.]+) K", t10)
    dTf = float(m.group(2))
    b = np.log(np.maximum(z9["mult_interannual"][1], 1e-9)) / dTf
    mf = sat(r0, b, dTf, rall) / r0
    head = np.maximum(rall, r0) / r0
    out = [f"  {lab} (2080s warming {dTf:.2f} K): all cells headroom {np.median(head):.1f}, multiplier {np.median(mf):.2f}"]
    for st in ("WA", "OR", "CA"):
        k = (cells.state == st).values
        out.append(f"    {st}: n {k.sum()}, headroom median {np.median(head[k]):.1f}, multiplier median {np.median(mf[k]):.1f}")
    return out


L = ["", "14c - ceiling A by state, interannual response, 2080s"]
L += run(np.load(os.path.join(OUT, "backup_before_fire_season", "09_warming_hazard.npz")),
         open(os.path.join(OUT, "backup_before_fire_season", "10_saturating.txt"), encoding="utf-8").read(), "old")
L += run(np.load(os.path.join(OUT, "09_warming_hazard.npz")),
         open(os.path.join(OUT, "10_saturating.txt"), encoding="utf-8").read(), "new")
print("\n".join(L))
with open(os.path.join(OUT, "14_fire_season_ratio.txt"), "a", encoding="utf-8") as f:
    f.write("\n".join(L) + "\n")
