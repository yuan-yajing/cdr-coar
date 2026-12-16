"""Decode the column structure of the Busch et al. (2024) MAC workbook.

Column names are MAC_<method>_<harvest>_<screen>_<baseline>_<adopt>_<unit>. This prints the distinct
unit suffixes per sheet, the price grid, and -- for the units that matter to the portfolio optimiser --
the cost-quantity pairs of the "minimum-cost option" curve, which is the one the article's cost
assumption would have to be replaced by.

Untrusted downloaded data; needs openpyxl from user site-packages.
    python -E -P tools_cost_cols.py <workbook.xlsx>
"""
import sys
from collections import OrderedDict

import openpyxl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
wb = openpyxl.load_workbook(sys.argv[1], read_only=True, data_only=True)

BIOME = {f"b{i}": n for i, n in enumerate(
    ["tropical moist broadleaf", "tropical dry broadleaf", "tropical conifer",
     "temperate broadleaf", "temperate conifer", "boreal/taiga", "tropical savanna",
     "temperate savanna", "flooded savanna", "montane grassland", "tundra",
     "mediterranean", "desert xeric", "mangrove"], start=1)}


def sheet_rows(ws):
    return [r for r in ws.iter_rows(values_only=True)]


for name in ("Core results", "alt1"):
    ws = wb[name]
    rows = sheet_rows(ws)
    hdr = [("" if c is None else str(c)) for c in rows[0]]
    units = OrderedDict()
    for h in hdr[1:]:
        if not h:
            continue
        units.setdefault(h.rsplit("_", 1)[-1], 0)
        units[h.rsplit("_", 1)[-1]] += 1
    print(f"=== {name}: {len(hdr) - 1} MAC columns, {len(units)} distinct unit suffixes")
    print("   ", ", ".join(f"{k}({v})" for k, v in units.items())[:1200])
    prices = [r[0] for r in rows[1:] if r[0] is not None]
    print(f"    price grid ({len(prices)}): {prices}\n")

# The curve the optimiser would use: minimum-cost option, with harvest, standard screens, per unit.
ws = wb["Core results"]
rows = sheet_rows(ws)
hdr = [("" if c is None else str(c)) for c in rows[0]]
pick = {h.rsplit("_", 1)[-1]: i for i, h in enumerate(hdr) if h.startswith("MAC_mi_whrv_sGr_bu_ad_")}
prices = [r[0] for r in rows[1:] if r[0] is not None]
print("minimum-cost-option curve, GtCO2 cumulative by 2050, per unit")
print(f"  {'price $/tCO2':>13s} " + " ".join(f"{u:>9s}" for u in pick))
for ri, p in enumerate(prices, start=1):
    if p not in (0, 20, 50, 100, 200):
        continue
    vals = []
    for u, ci in pick.items():
        v = rows[ri][ci]
        vals.append("      n/a" if v is None else f"{float(v) / 1e9:9.2f}")
    print(f"  {p:>13g} " + " ".join(vals))

print("\nbiome labels present:")
for u in pick:
    if u in BIOME:
        print(f"  {u}: {BIOME[u]}")
