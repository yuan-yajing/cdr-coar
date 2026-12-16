"""04b - M1 data: fire-season temperature on the pilot cells, joined to the Cox data of the CDR article.

Temperature (ERA5 monthly 2 m, 04a), nearest 0.25-degree point to each 1/6-degree pilot cell:
    T_it   fire-season (June-September) mean, K
    tclim  cell climatology 2001-2015 minus its pilot mean (space-for-time contrast, K)
    treg   pilot-mean anomaly of year t (interannual regional signal, K; mean over 2001-2022 removed)
    tloc   T_it - clim_i - treg_t (within-year local anomaly, K)
    treg1  treg of the previous year (lagged response of other disturbance)
    trend  regional fire-season warming trend 1981-2022 (K/decade, reported only)
Cox data: out/wu/cox_pacific.csv and out/wu/inla_pacific_cells.csv of the CDR analysis (events ev_fire/ev_other,
severity sev_fire/sev_other, FWI/SM anomalies fwi/sm, climatologies fwic/smc).
Output: D:/download/CoaR/out/m1_pacific.csv, m1_cells.csv, m1_prepare.txt
"""
import os
import numpy as np
import pandas as pd
import xarray as xr

AN = r"C:\Users\DELL\Desktop\MSD-data\analysis"
OUT = r"D:\download\CoaR\out"
NC = r"D:\download\CoaR\data\era5_t2m_pacific_1981_2022.nc"


def main():
    d = pd.read_csv(os.path.join(AN, "out", "wu", "cox_pacific.csv"))
    cl = pd.read_csv(os.path.join(AN, "out", "wu", "inla_pacific_cells.csv"))
    ds = xr.open_dataset(NC)
    tv = "t2m"
    tname = "valid_time" if "valid_time" in ds.dims else "time"
    t = ds[tv]
    mon = t[tname].dt.month
    js = t.where(mon.isin([6, 7, 8, 9])).groupby(t[tname].dt.year).mean(tname)        # (year, lat, lon)
    pts = js.sel(latitude=xr.DataArray(cl.lat.values, dims="cell"), longitude=xr.DataArray(cl.lon.values, dims="cell"),
                 method="nearest")
    years = pts.year.values
    T = pts.values                                                                    # (year, cell), K
    assert np.isfinite(T).all(), "missing ERA5 values at some cells"
    sel = (years >= 2001) & (years <= 2015)
    clim = T[sel].mean(0)
    anom = T - clim[None, :]
    reg = anom.mean(1)
    k = (years >= 2001) & (years <= 2022)
    treg = reg - reg[k].mean()
    tloc = anom - reg[:, None]
    yr = pd.Series(np.arange(len(years)), index=years)
    a = d.cell.values - 1
    iy = yr.loc[d.year.values].values
    d["treg"] = treg[iy]
    d["treg1"] = treg[iy - 1]
    d["tloc"] = tloc[iy, a]
    tc = clim - clim.mean()
    d["tclim"] = tc[a]
    d.to_csv(os.path.join(OUT, "m1_pacific.csv"), index=False)
    cl.assign(tclim=tc).to_csv(os.path.join(OUT, "m1_cells.csv"), index=False)
    slope = np.polyfit(years, reg, 1)[0] * 10
    lines = [__doc__.split("\n")[0], "",
             f"cells {len(cl)}, cell-years {len(d)} ({d.year.min()}-{d.year.max()})",
             f"fire-season regional anomaly 2001-2022: sd {treg[k].std():.2f} K, range {treg[k].min():+.2f} to "
             f"{treg[k].max():+.2f} K; trend 1981-2022 {slope:+.2f} K/decade",
             f"local anomaly sd {d.tloc.std():.2f} K; climatology spread sd {tc.std():.2f} K "
             f"(range {tc.min():+.1f} to {tc.max():+.1f})",
             f"correlations: treg-fwi {np.corrcoef(d.treg, d.fwi)[0, 1]:.2f}, treg-sm {np.corrcoef(d.treg, d.sm)[0, 1]:.2f}, "
             f"tclim-fwic {np.corrcoef(d.tclim, d.fwic)[0, 1]:.2f}, tclim-smc {np.corrcoef(d.tclim, d.smc)[0, 1]:.2f}",
             "regional anomaly by year: " + ", ".join(f"{y}:{v:+.2f}" for y, v in zip(years[k], treg[k]))]
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUT, "m1_prepare.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
