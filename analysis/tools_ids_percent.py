"""Area of the IDS mortality polygons of the pilot box by percent-mortality class (percent_mid), 2021-2025.
Reads the downloaded GeoJSON pages (untrusted data); run isolated.
Usage: python -I tools_ids_percent.py <dir> [<dir> ...]
"""
import glob
import json
import os
import sys
from collections import defaultdict

acres = defaultdict(float)
count = defaultdict(int)
for d in sys.argv[1:]:
    for p in sorted(glob.glob(os.path.join(d, "ids_mortality_*.geojson"))):
        with open(p, encoding="utf-8") as f:
            for ft in json.load(f)["features"]:
                pr = ft["properties"]
                if not ft.get("geometry") or pr.get("survey_year") not in (2021, 2022, 2023, 2024, 2025):
                    continue
                k = float(pr["percent_mid"])
                acres[k] += float(pr["acres"] or 0)
                count[k] += 1
tot = sum(acres.values())
print(f"polygons {sum(count.values()):,}, {tot / 1e3:,.0f} k acres")
cum = 0.0
for k in sorted(acres):
    cum += acres[k]
    print(f"  percent_mid {k:5.1f}: {count[k]:7,d} polygons, {acres[k] / 1e3:8,.0f} k acres, "
          f"{100 * acres[k] / tot:5.1f}% of area, cumulative {100 * cum / tot:5.1f}%")
mean = sum(k * a for k, a in acres.items()) / tot
print(f"area-weighted mean percent_mid {mean:.1f}")
