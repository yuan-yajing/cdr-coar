"""27 - Long-record fire frequency per cell from perimeters, and whether it can stand in for LANDFIRE outside the US.

Why. The pilot's base fire hazard is max(Cox rate, LANDFIRE floor) and the floor binds in 60.2% of the pilot cells
(MSD-data out/wu/cox_hazard.npz: LF_fire > Cox_clim_fire); the fuel ceiling of 10 is LANDFIRE's all-fire rate
1/FRI_ALLFIR. LANDFIRE exists for the US only. The candidate substitute in south-east Australia and the
Mediterranean is the observed fire frequency of a long perimeter record (GA, EFFIS). Before it is used there, it is
tested where both exist: the pilot, with MTBS against LANDFIRE.

Quantity. Mean annual burned share of each 1/6-degree cell, sum over years of the burned share of the cell (union of
that year's perimeters, 1/96-degree subcells) divided by the number of years. Records: pilot MTBS Wildfire
1984-2025 (42 years; MTBS maps fires of at least 1,000 acres in the West, so smaller fires are missing); south-east
Australia GA Bushfire 1990-2023 (34 years; 1990 is where script 47 found the record stable; records dated 1 January
are kept here because only the year matters for a frequency); Mediterranean EFFIS >= 30 ha 2000-2025 (26 years).
Comparison in the pilot, cell by cell (the 1,803 cells of the article): Spearman rank correlation and the median
ratio against LANDFIRE all-fire (10_landfire_rates.npz 'allfire', the ceiling) and stand-replacing ('replac', the
floor), and against the Cox rate of the article. What the comparison can and cannot show: MTBS is a contemporary
record under fire suppression, LANDFIRE a reconstructed historical regime, so a level difference is expected and
is itself the finding; the rank correlation says whether the perimeter record carries the same spatial pattern.
Usage: python -E -P 27_perimeter_rates.py
Output: out/27_perimeter_rates.txt, out/27_perimeter_rates.npz (per region: rate per cell, cell lat/lon)
"""
import importlib.util as ilu
import os
import sys

import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fn):
    s = ilu.spec_from_file_location(name, os.path.join(HERE, fn))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m25 = _load("m25", "25_fire_window.py")
m26g = None
OUT = os.path.join(m25.ROOT, "out")
WU = m25.WU
SUB = 16                                            # 1/96-degree subcells of a 1/6-degree cell
YEARS = {"pilot": (1984, 2025), "se_australia": (1990, 2023), "mediterranean": (2000, 2025)}
say = m25.say


def read_all(region):
    r = m25.REGIONS[region]
    if region == "se_australia":                    # keep 1-January records: only the year is used here
        import pyogrio
        meta, _, wkb, arrs = pyogrio.raw.read(m25.SRC["ga"], columns=["ignition_date", "fire_type", "area_ha"],
                                              bbox=(r["lon"][0], r["lat"][0], r["lon"][1], r["lat"][1]))
        a = dict(zip(meta["fields"], arrs))
        d = pd.to_datetime(pd.Series(a["ignition_date"]), errors="coerce")
        keep = (np.asarray(a["fire_type"]) == "Bushfire") & d.notna().values
        g, ok = m25.to_geojson_4326(wkb[keep], meta["crs"])
        return m25.frame(d.values[keep][ok], np.asarray(a["area_ha"])[keep][ok], g, "GA Bushfire incl. 1 January")
    return m25.READ[r["source"]](r)


def cell_centres(region):
    p = os.path.join(OUT, "m1_cells.csv" if region == "pilot" else f"r_{region}_cells.csv")
    if os.path.exists(p):
        c = pd.read_csv(p)
        return c.lat.values, c.lon.values
    m26b = _load("m26b", "26b_region_prepare.py")
    rr = m26b.REG[region]
    W = m26b.window6(rr["lon"], rr["lat"])
    lat, lon, _, _ = m26b.loss_records(W, m26b.select_cells(region, W))
    return lat, lon


def rates(region):
    lat, lon = cell_centres(region)
    f = read_all(region)
    y0, y1 = YEARS[region]
    f = f[(f.year >= y0) & (f.year <= y1)]
    top, left = lat.max() + 1 / 12, lon.min() - 1 / 12
    ny, nx = int(round((top - lat.min()) * 6)) + 1, int(round((lon.max() - left) * 6)) + 1
    tr = from_origin(left, top, 1 / (6 * SUB), 1 / (6 * SUB))
    ii = np.rint((top - 1 / 12 - lat) * 6).astype(int)
    jj = np.rint((lon - left - 1 / 12) * 6).astype(int)
    acc = np.zeros(len(lat))
    for y in range(y0, y1 + 1):
        g = list(f[f.year == y].geom)
        if not g:
            continue
        b = rasterize([(x, 1) for x in g], out_shape=(ny * SUB, nx * SUB), transform=tr, fill=0, dtype="uint8")
        acc += b.reshape(ny, SUB, nx, SUB).mean(axis=(1, 3))[ii, jj]
    rate = acc / (y1 - y0 + 1)
    say(f"  {region}: {len(lat):,} cells, {y1 - y0 + 1} years, {len(f):,} perimeters; mean annual burned share "
        f"median {np.median(rate):.4f}, mean {rate.mean():.4f}, cells never burned {np.mean(acc == 0):.1%}")
    return lat, lon, rate
def compare(label, a, b, la, lb):
    ok = np.isfinite(a) & np.isfinite(b)
    rho = spearmanr(a[ok], b[ok]).correlation
    pos = ok & (a > 0) & (b > 0)
    ratio = np.median(a[pos] / b[pos]) if pos.any() else np.nan
    say(f"    {label:42s} Spearman {rho:+.3f}  median {la}/{lb} {ratio:7.3f}  (cells both > 0: {pos.sum():,})")
    return rho, ratio


def gfc_rate(region):
    """Mean annual GFC fire loss share of the canopy per cell, 2001-2022 (26b record), in cell order."""
    d = pd.read_csv(os.path.join(OUT, f"r_{region}.csv"), usecols=["cell", "sev_fire"])
    return d.fillna(0.0).groupby("cell").sev_fire.mean().sort_index().values


def main():
    res = {}
    for region in ("pilot", "se_australia", "mediterranean"):
        say("=" * 100)
        lat, lon, rate = rates(region)
        res[region] = dict(lat=lat, lon=lon, rate=rate)
        if os.path.exists(os.path.join(OUT, f"r_{region}.csv")):
            compare("perimeter rate vs GFC fire loss 2001-2022", rate, gfc_rate(region), "perim", "GFC")
        if region != "pilot":
            continue
        lf = np.load(os.path.join(OUT, "10_landfire_rates.npz"))
        cox = np.load(os.path.join(WU, "cox_hazard.npz"))
        say("  pilot, against the inputs of the article (1,803 cells):")
        compare("MTBS rate vs LANDFIRE all-fire (ceiling A)", rate, lf["allfire"], "MTBS", "allfire")
        compare("MTBS rate vs LANDFIRE stand-replacing (floor)", rate, lf["replac"], "MTBS", "replac")
        compare("MTBS rate vs Cox rate of the article", rate, cox["Cox_clim_fire"], "MTBS", "Cox")
        compare("LANDFIRE all-fire vs Cox rate (reference)", lf["allfire"], cox["Cox_clim_fire"], "allfire", "Cox")
        compare("LANDFIRE stand-replacing vs Cox rate (reference)", lf["replac"], cox["Cox_clim_fire"], "replac", "Cox")
    with open(os.path.join(OUT, "27_perimeter_rates.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(m25.LOG) + "\n")
    np.savez(os.path.join(OUT, "27_perimeter_rates.npz"),
             **{f"{g}_{k}": v for g, d in res.items() for k, v in d.items()})


if __name__ == "__main__":
    main()
