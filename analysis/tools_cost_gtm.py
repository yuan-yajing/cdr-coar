"""Turn Austin et al. (2020) Supplementary Data 1 into a per-region cost curve.

The sheet gives, for each of GTM's 16 regions and each carbon-price/discount scenario, the average
annual mitigation (GtCO2e) and the annual investment (billion USD). Dividing the second by the first
gives an average cost per tonne for that region at that price -- which is the quantity script 116
currently assumes is identical across regions. This prints that table so the spread is a number.

A caveat the printout makes explicit: investment/mitigation is an AVERAGE cost over the region's whole
response at that price, not the marginal cost; the price itself is the marginal cost by construction.
The average is the right input for a budget constraint, the price for an optimality condition.

Untrusted downloaded data; needs openpyxl from user site-packages.
    python -E -P tools_cost_gtm.py <austin2020_SD1.xlsx>
"""
import sys

import openpyxl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
wb = openpyxl.load_workbook(sys.argv[1], read_only=True, data_only=True)
ws = wb["Sheet1"]
rows = [r for r in ws.iter_rows(values_only=True)]

# Columns: 0 Region, 1 Scenario, then pairs (2035, 2055) for A..F.
# A total mitigation, B afforestation, C avoided deforestation, D management, E rotation, F investment.
COL = {"total": 2, "affor": 4, "avdef": 6, "mgmt": 8, "rot": 10, "inv": 12}
YEAR = {"2035": 0, "2055": 1}

data = {}            # region -> scenario -> dict
region = None
for r in rows[2:]:
    if r[0]:
        region = str(r[0]).strip()
    if not r[1]:
        continue
    scen = str(r[1]).strip()
    rec = {}
    for k, c in COL.items():
        for y, off in YEAR.items():
            v = r[c + off]
            rec[f"{k}_{y}"] = None if v is None else float(v)
    data.setdefault(region, {})[scen] = rec

regions = list(data)
scens = list(next(iter(data.values())))
print(f"{len(regions)} regions, {len(scens)} scenarios")
print("regions:", regions)
print("scenarios:", scens, "\n")

for scen in ("$20@3%", "$35@3%", "$50@3%", "$100@3%"):
    if scen not in scens:
        continue
    print(f"--- {scen}, year 2055")
    print(f"  {'region':26s} {'mitig GtCO2/yr':>15s} {'invest B$/yr':>13s} {'avg $/tCO2':>11s} "
          f"{'affor share':>12s}")
    out = []
    for g in regions:
        rec = data[g][scen]
        m, inv, af = rec["total_2055"], rec["inv_2055"], rec["affor_2055"]
        if m is None or inv is None or m <= 0:
            out.append((g, m, inv, None, None))
            continue
        out.append((g, m, inv, inv * 1e9 / (m * 1e9), (af or 0.0) / m))
    for g, m, inv, c, s in sorted(out, key=lambda x: (x[3] is None, x[3] or 0)):
        cs = "        n/a" if c is None else f"{c:11.2f}"
        ss = "         n/a" if s is None else f"{s:12.1%}"
        print(f"  {g:26s} {0 if m is None else m:15.4f} {0 if inv is None else inv:13.3f} {cs} {ss}")
    fin = [x[3] for x in out if x[3] is not None and x[3] > 0]
    if fin:
        print(f"  spread: min {min(fin):.2f}, max {max(fin):.2f}, ratio {max(fin) / min(fin):.1f}x "
              f"across {len(fin)} regions")
    print()
