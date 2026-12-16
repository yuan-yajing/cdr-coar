"""Inspect the date fields of the two fire-perimeter records before using them to fix a temperature window.

The window step (script 25) maps each fire's ignition month to the GFC year that records it. That is only as good
as the dates, so this checks, without assuming: the format of the field, the share missing, and whether dates pile
up on the 1st of a month or on 1 January (a sign of a default value standing in for an unknown day). Also the CRS
and the countries the EFFIS layers cover, because the Mediterranean analysis region has to be fixed against what the
validation record actually covers.

Usage: python -E -P tools_firedate_probe.py
"""
import sys

import numpy as np
import pandas as pd
import pyogrio

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
GA = r"C:\Users\DELL\Desktop\MSD-data\extracted\australia_gdb\Bushfire_Boundaries_Historical_2024_V3.gdb"
EF_PUB = r"C:\Users\DELL\Desktop\MSD-data\effis\layer\effis_layer\modis.ba.poly.shp"
EF_REQ = r"C:\Users\DELL\Desktop\MSD-data\effis_request_2026\6b468071851543ee9e890bc65e8bbe07.shp"


def date_quality(name, d, extra=None):
    d = pd.to_datetime(d, errors="coerce")
    ok = d.notna()
    print(f"  {name}: {len(d):,} records, date missing {(~ok).mean():.1%}")
    dd = d[ok]
    print(f"    range {dd.min()} .. {dd.max()}")
    print(f"    on day 1 of a month {np.mean(dd.dt.day == 1):.1%} (1/30.4 = 3.3% if uniform); "
          f"on 1 January {np.mean((dd.dt.day == 1) & (dd.dt.month == 1)):.2%} (0.27% if uniform)")
    has_time = np.mean((dd.dt.hour != 0) | (dd.dt.minute != 0))
    print(f"    with a time of day {has_time:.1%}")
    return d


print("=== GA Bushfire Boundaries 2024 V3 (Bushfire type, ignition 1998-2024) ===")
info = pyogrio.read_info(GA)
print("  crs", info["crs"])
meta, _, _, arrs = pyogrio.raw.read(GA, columns=["ignition_date", "capture_date", "extinguish_date",
                                                  "fire_type", "area_ha", "state"], read_geometry=False)
ga = pd.DataFrame(dict(zip(meta["fields"], arrs)))
ga = ga[ga.fire_type == "Bushfire"].copy()
for c in ("ignition_date", "capture_date", "extinguish_date"):
    ga[c] = pd.to_datetime(ga[c], errors="coerce")
ga = ga[(ga.ignition_date >= "1998-01-01") & (ga.ignition_date < "2025-01-01")]
date_quality("ignition_date", ga.ignition_date)
both = ga.ignition_date.notna() & ga.extinguish_date.notna()
dur = (ga.extinguish_date - ga.ignition_date)[both].dt.days
print(f"    ignition..extinguish both present {both.mean():.1%}; duration days median {dur.median():.0f}, "
      f"90% {dur.quantile(.9):.0f}, negative {np.mean(dur < 0):.1%}")
cap = ga.capture_date.notna()
lag = (ga.capture_date - ga.ignition_date)[cap].dt.days
print(f"    capture_date present {cap.mean():.1%}; capture - ignition median {lag.median():.0f} d, "
      f"negative {np.mean(lag < 0):.1%}")
print("    records by state:", ga.state.value_counts().to_dict())
big = ga.area_ha >= 2000
print(f"    fires >= 2000 ha: {int(big.sum()):,}, their area {ga.area_ha[big].sum() / ga.area_ha.sum():.1%} of the total")

print("\n=== EFFIS public layer (2016-2025) ===")
info = pyogrio.read_info(EF_PUB)
print("  crs", info["crs"], "| fields", list(info["fields"])[:20])
meta, _, _, arrs = pyogrio.raw.read(EF_PUB, columns=["FIREDATE", "LASTUPDATE", "COUNTRY", "AREA_HA"],
                                    read_geometry=False)
ep = pd.DataFrame(dict(zip(meta["fields"], arrs)))
ep["AREA_HA"] = pd.to_numeric(ep.AREA_HA, errors="coerce")       # stored as text in the shapefile
print("  FIREDATE samples:", list(ep.FIREDATE.astype(str).sample(5, random_state=1)))
d = date_quality("FIREDATE", ep.FIREDATE)
ep["year"] = d.dt.year
box = ["PT", "ES", "FR", "IT", "EL", "HR", "SI", "AL", "ME", "BA", "MK", "TR", "CY", "MA", "DZ", "TN", "LY",
       "IL", "LB", "SY", "MT"]
tab = ep[ep.AREA_HA >= 30].groupby(["COUNTRY", "year"]).size().unstack(fill_value=0)
tab = tab.loc[[c for c in box if c in tab.index]]
print("  records >= 30 ha by country (rows) and year (cols):")
print(tab.to_string())

print("\n=== EFFIS request extract (2000-2015) ===")
info = pyogrio.read_info(EF_REQ)
print("  crs", info["crs"], "| fields", list(info["fields"])[:24])
meta, _, _, arrs = pyogrio.raw.read(EF_REQ, columns=["initialdat", "area_ha", "iso2", "map_source"],
                                    read_geometry=False)
er = pd.DataFrame(dict(zip(meta["fields"], arrs)))
er["area_ha"] = pd.to_numeric(er.area_ha, errors="coerce")
print("  initialdat dtype", er.initialdat.dtype, "samples:", list(er.initialdat.astype(str).sample(5, random_state=1)))
d = date_quality("initialdat", er.initialdat)
print("  map_source:", er.map_source.value_counts().to_dict())
print("  countries:", er.iso2.value_counts().to_dict())
