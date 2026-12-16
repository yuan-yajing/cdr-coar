"""15 - Gridded monthly CMIP6 temperature of the IPCC AR6 Atlas for the fire-season / annual warming ratio
of the pilot cells themselves, replacing the regional rescaling of 14 (WNA June-September/annual times the
pilot annual ratio).

Source: CDS dataset projections-climate-atlas, doi 10.24381/cds.5292a2b0, CC-BY 4.0; the IPCC-WGI AR6
Interactive Atlas dataset v2.0-final made by Instituto de Fisica de Cantabria (IFCA, CSIC-UC), the same
product and version as the regional CSVs of 14, so the two are directly comparable. Each experiment is
ONE uncompressed NetCDF4 file inside a zip (ssp245: t_CMIP6_ssp245_mon_201501-210012.nc, 4.3 GB), model as
a dimension of 34 members named <institute>_<model>_<member>, 1 deg global grid (not 0.5), lon -180..180.
The 19 models of MSD-data script 53 are all in it with the same members except TaiESM1, which is absent.
There is no area or model keyword, so the whole global field must be downloaded (3.4 GB per experiment).

Run: python -E -P 15_fetch_atlas_grid.py <experiment> ...   (historical ssp2_4_5 ssp5_8_5; cdsapi is in
the user site, so -E -P rather than -I)
Output: D:/download/CoaR/data_ext/cds_atlas_grid/<experiment>.zip"""
import os
import sys

import cdsapi

OUT = "D:/download/CoaR/data_ext/cds_atlas_grid"
PERIOD = {"historical": "1850-2014"}


def main(exps):
    c = cdsapi.Client()
    for e in exps:
        p = os.path.join(OUT, e + ".zip")
        if os.path.exists(p):
            print("have", p, os.path.getsize(p) // 1024, "kB")
            continue
        req = {"origin": "cmip6", "experiment": e, "domain": "global",
               "period": PERIOD.get(e, "2015-2100"),
               "variable": "monthly_mean_of_daily_mean_temperature"}
        print("request", req, flush=True)
        c.retrieve("projections-climate-atlas", req, p)
        print("saved", p, os.path.getsize(p) // 1024, "kB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["historical", "ssp2_4_5", "ssp5_8_5"])

# Mapping of the pilot cells onto this grid (checked 2026-12-10, before the data arrived):
#   1,803 cells at 1/6 deg -> 92 distinct 1-deg points (median 18 cells per point);
#   by state WA 26, OR 31, CA 39 points, so the pilot region is still resolved internally.
#   The field has no land-sea mask (global, degC), unlike the regional CSVs of 14, which use the WNA
#   LAND aggregation. The 8 points of the westernmost column (lon -124.5) are about half ocean and carry
#   63 of the 1,803 cells (3.5%), so the ocean contamination of the ratio is below 1% of it.
