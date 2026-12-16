"""Exact coverage check on the Busch et al. (2024) MAC workbook.

What matters for regional cost curves is not that country curves exist but which units exist. The article's three study
regions are California (USA), Mato Grosso (BRA) and Papua (IDN), and a global portfolio also needs the
boreal zone (CAN, RUS) and Australia. This lists every unit suffix per sheet and tests those names
explicitly, so the gap is a counted fact rather than an impression.

Untrusted downloaded data; needs openpyxl from user site-packages.
    python -E -P tools_cost_units.py <workbook.xlsx>
"""
import sys

import openpyxl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
wb = openpyxl.load_workbook(sys.argv[1], read_only=True, data_only=True)

WANT = ["USA", "BRA", "IDN", "CAN", "RUS", "AUS", "ESP", "PRT", "GRC", "FRA", "SWE", "FIN"]
AGG = ["total", "tot", "AFRI", "AMER", "ASIA"]


def units_of(ws):
    for r in ws.iter_rows(values_only=True):
        hdr = [("" if c is None else str(c)) for c in r]
        break
    out, seen = [], set()
    for h in hdr[1:]:
        if not h:
            continue
        u = h.rsplit("_", 1)[-1]
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


for name in wb.sheetnames:
    if name == "Description":
        continue
    u = units_of(wb[name])
    ctry = [x for x in u if x not in AGG and not x.startswith("b")]
    biome = [x for x in u if x.startswith("b") and x[1:].isdigit()]
    print(f"{name:14s} units={len(u):4d}  countries={len(ctry):4d}  biomes={len(biome):3d}  "
          f"aggregates={[x for x in u if x in AGG]}")
    if biome:
        print(f"{'':14s} biome codes: {biome}")
    hit = [w for w in WANT if w in u]
    miss = [w for w in WANT if w not in u]
    print(f"{'':14s} present: {hit}")
    print(f"{'':14s} ABSENT : {miss}")
