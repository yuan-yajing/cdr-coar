"""04a - ERA5 monthly mean 2 m temperature over the pilot region (CA, OR, WA), 1981-2022, 0.25 degree.

Dataset reanalysis-era5-single-levels-monthly-means (Copernicus CDS), key from ~/.cdsapirc.
Area N 49.5, W -125.0, S 32.0, E -116.0 (pilot cells 32.5-49 N, 124.7-116.5 W, with margin).
Output: D:/download/CoaR/data/era5_t2m_pacific_1981_2022.nc (written as .part, renamed after a size check).
"""
import os
import cdsapi

OUT = r"D:\download\CoaR\data"
TARGET = os.path.join(OUT, "era5_t2m_pacific_1981_2022.nc")


def main():
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(TARGET):
        print("exists:", TARGET)
        return
    req = dict(product_type=["monthly_averaged_reanalysis"], variable=["2m_temperature"],
               year=[str(y) for y in range(1981, 2023)], month=[f"{m:02d}" for m in range(1, 13)],
               time=["00:00"], area=[49.5, -125.0, 32.0, -116.0], data_format="netcdf",
               download_format="unarchived")
    part = TARGET + ".part"
    cdsapi.Client(quiet=True, progress=False).retrieve("reanalysis-era5-single-levels-monthly-means", req, part)
    size = os.path.getsize(part)
    if size < 100_000:
        raise RuntimeError(f"download too small ({size} bytes)")
    os.replace(part, TARGET)
    print("saved", TARGET, size, "bytes")


if __name__ == "__main__":
    main()
