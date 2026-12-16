"""Aspect ratio of the Equal Earth frame used by fig_coar_map_global, so that the panel rect can be sized to it
exactly (otherwise cartopy letterboxes the map inside the rect and the figure loses printed width).
Usage: python -E -P tools_ee_aspect.py"""
import sys
import numpy as np
import cartopy.crs as ccrs

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PC = ccrs.PlateCarree()
EE = ccrs.EqualEarth(central_longitude=0.0)
EXT = (-180, 180, -56, 80)

p = EE.transform_points(PC, np.array([EXT[0], EXT[1], 0.0, 0.0]), np.array([0.0, 0.0, EXT[2], EXT[3]]))
x0, x1, y0, y1 = p[0, 0], p[1, 0], p[2, 1], p[3, 1]
print(f"x {x0:.0f} .. {x1:.0f}  ({(x1 - x0) / 1e6:.3f} Mm)")
print(f"y {y0:.0f} .. {y1:.0f}  ({(y1 - y0) / 1e6:.3f} Mm)")
print(f"aspect height/width = {(y1 - y0) / (x1 - x0):.4f}")
for W in (183.0,):
    for frac in (0.46, 0.47, 0.48, 0.49):
        w_mm = frac * W
        print(f"  panel width {frac:.2f} of {W:g} mm = {w_mm:.1f} mm -> height {w_mm * (y1 - y0) / (x1 - x0):.1f} mm")
