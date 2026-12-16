"""Field completeness of the downloaded IDS mortality pages by survey year (survey method, percent_mid, legacy
fields). Reads the GeoJSON pages as data. Usage: python -I tools_ids_fields.py <ids_pilot dir>"""
import collections
import glob
import json
import os
import sys

src = sys.argv[1]
by = collections.defaultdict(collections.Counter)
acres = collections.Counter()
keys = None
n = 0
for p in sorted(glob.glob(os.path.join(src, "ids_mortality_*.geojson"))):
    with open(p, encoding="utf-8") as f:
        g = json.load(f)
    for ft in g["features"]:
        a = ft["properties"]
        keys = keys or sorted(a)
        y = a.get("survey_year")
        n += 1
        by[y]["n"] += 1
        acres[y] += float(a.get("acres") or 0)
        for k in ("percent_mid", "legacy_severity", "legacy_tpa", "host_group", "dca_common_name"):
            v = a.get(k)
            if v not in (None, "", -1, "-1"):
                by[y][k] += 1
        if ft.get("geometry") is None:
            by[y]["nogeom"] += 1
print("features", n)
print("fields", keys)
print("year      n   acres(k)  percent_mid  legacy_sev  legacy_tpa  host  agent  nogeom")
for y in sorted(by):
    c = by[y]
    print(f"{y}  {c['n']:6d}  {acres[y] / 1e3:8.0f}  {c['percent_mid']:11d}  {c['legacy_severity']:10d}  "
          f"{c['legacy_tpa']:10d}  {c['host_group']:4d}  {c['dca_common_name']:5d}  {c['nogeom']:6d}")
