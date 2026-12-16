"""26a - ERA5 monthly mean 2 m temperature for the two new regions, 1980-2023, 0.25 degree (same product as 04a).

Dataset reanalysis-era5-single-levels-monthly-means (Copernicus CDS), key from ~/.cdsapirc, request as in 04a.
Years 1980-2023 rather than 04a's 1981-2022: the south-east Australian fire season is October-February (25b), so
the season ending in GFC year 2022 + 1 needs January-February 2023, and the season ending in 2001 needs
October-December 2000; 1980 keeps the 1981-2022 trend window of 04a complete for seasons that start in 1980.
Areas, with a half-degree margin around the 25/25b boxes:
  se_australia   N -27.5, W 139.5, S -44.5, E 154.5   (box 140-154 E, 28-44 S)
  mediterranean  N  46.5, W -10.5, S  33.5, E  30.5   (box -10-30 E, 34-46 N)
Output: D:/download/CoaR/data/era5_t2m_<region>_1980_2023.nc (written as .part, renamed after a size check).
Usage: python -E -P 26a_fetch_era5_regions.py      (cdsapi and requests are in the user site, as for 04a)
"""
import os
import sys

import cdsapi

OUT = r"D:\download\CoaR\data"
AREAS = {"se_australia": [-27.5, 139.5, -44.5, 154.5], "mediterranean": [46.5, -10.5, 33.5, 30.5]}
YEARS = range(1980, 2024)


def fetch(region, area):
    target = os.path.join(OUT, f"era5_t2m_{region}_{YEARS[0]}_{YEARS[-1]}.nc")
    if os.path.exists(target):
        print("exists:", target, flush=True)
        return
    req = dict(product_type=["monthly_averaged_reanalysis"], variable=["2m_temperature"],
               year=[str(y) for y in YEARS], month=[f"{m:02d}" for m in range(1, 13)],
               time=["00:00"], area=area, data_format="netcdf", download_format="unarchived")
    part = target + ".part"
    cdsapi.Client(quiet=True, progress=False).retrieve("reanalysis-era5-single-levels-monthly-means", req, part)
    size = os.path.getsize(part)
    if size < 100_000:
        raise RuntimeError(f"{region}: download too small ({size} bytes)")
    os.replace(part, target)
    print("saved", target, size, "bytes", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    todo = sys.argv[1:] or list(AREAS)
    for r in todo:
        fetch(r, AREAS[r])


if __name__ == "__main__":
    main()
