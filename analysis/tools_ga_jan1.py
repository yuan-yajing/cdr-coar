"""Where are the GA Bushfire records dated 1 January? (script 25 dropped them: 40.3% of records, 42.2% of area in the
south-east box, against 5.5% of records nationally.)

If they sit before 2001 they do not touch the GFC years; if they sit inside 2000-2023 the burned-share stack of
script 25 is missing that area, which matters most if they are concentrated in one season (2019/20). This counts
them by state and by year, within the south-east box, and also checks whether the capture_date or extinguish_date
of those records carries a usable month.
Usage: python -E -P tools_ga_jan1.py
"""
import sys

import numpy as np
import pandas as pd
import pyogrio

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
GA = r"C:\Users\DELL\Desktop\MSD-data\extracted\australia_gdb\Bushfire_Boundaries_Historical_2024_V3.gdb"
BOX = (140.0, -44.0, 154.0, -28.0)

meta, _, _, arrs = pyogrio.raw.read(GA, columns=["ignition_date", "capture_date", "extinguish_date", "fire_type",
                                                 "area_ha", "state", "agency", "capt_method"],
                                    bbox=BOX, read_geometry=False)
d = pd.DataFrame(dict(zip(meta["fields"], arrs)))
d = d[d.fire_type == "Bushfire"].copy()
for c in ("ignition_date", "capture_date", "extinguish_date"):
    d[c] = pd.to_datetime(d[c], errors="coerce")
d["area_ha"] = pd.to_numeric(d.area_ha, errors="coerce").fillna(0)
d = d[d.ignition_date.notna()]
d["jan1"] = (d.ignition_date.dt.month == 1) & (d.ignition_date.dt.day == 1)
d["year"] = d.ignition_date.dt.year
print(f"Bushfire records in the box with a date: {len(d):,}; dated 1 January {int(d.jan1.sum()):,} "
      f"({d.jan1.mean():.1%}), area {d.area_ha[d.jan1].sum() / 1e6:.2f} of {d.area_ha.sum() / 1e6:.2f} Mha")

print("\nby state: records, share dated 1 January, area dated 1 January (Mha)")
g = d.groupby("state")
print(pd.DataFrame(dict(n=g.size(), jan1_share=g.jan1.mean().round(3),
                        jan1_Mha=g.apply(lambda x: x.area_ha[x.jan1].sum() / 1e6).round(3))).to_string())

print("\nby year 1995-2024: records, 1-January records, burned Mha, 1-January Mha, 1-January share of area")
w = d[(d.year >= 1995) & (d.year <= 2024)]
g = w.groupby("year")
t = pd.DataFrame(dict(n=g.size(), n_jan1=g.jan1.sum(), Mha=(g.area_ha.sum() / 1e6).round(3),
                      jan1_Mha=g.apply(lambda x: x.area_ha[x.jan1].sum() / 1e6).round(3)))
t["jan1_area_share"] = (t.jan1_Mha / t.Mha).round(3)
print(t.to_string())

j = d[d.jan1 & (d.year >= 2000) & (d.year <= 2023)]
print(f"\n1-January records 2000-2023: {len(j):,}, {j.area_ha.sum() / 1e6:.2f} Mha")
print("  by state:", j.groupby("state").area_ha.sum().div(1e6).round(3).to_dict())
print("  by agency:", j.groupby("agency").area_ha.sum().div(1e6).round(3).sort_values(ascending=False).head(8).to_dict())
print("  by capt_method:", j.groupby("capt_method").area_ha.sum().div(1e6).round(3).sort_values(ascending=False).head(8).to_dict())
for c in ("capture_date", "extinguish_date"):
    ok = j[c].notna() & ~((j[c].dt.month == 1) & (j[c].dt.day == 1))
    print(f"  {c}: present and not 1 January for {ok.mean():.1%} of these records ({j.area_ha[ok].sum() / 1e6:.2f} Mha)")
    if ok.any():
        lag = (j[c] - j.ignition_date)[ok].dt.days
        print(f"    days after the 1-January ignition date: median {lag.median():.0f}, "
              f"10% {lag.quantile(.1):.0f}, 90% {lag.quantile(.9):.0f}")
        print("    month of that date (area share):",
              (j.area_ha[ok].groupby(j[c][ok].dt.month).sum() / j.area_ha[ok].sum()).round(3).to_dict())
