"""15b - Fire-season (June-September) over annual warming AT THE PILOT CELLS from the gridded monthly CMIP6
fields of the IPCC AR6 Atlas (15_fetch_atlas_grid.py), replacing the regional rescaling of 14, which took the
June-September/annual warming of the whole WNA region and applied it to the pilot annual ratio.

Grid: t(member=34, time, lat=180, lon=360) float32 degC, cell centres -89.5..89.5 and -179.5..179.5,
time in days since 1850-01-01 (standard calendar). The 1,803 pilot cells fall on 92 one-degree points, each
weighted by the number of cells it carries. Global means are cos(lat)-weighted over the whole field.
Baseline 2001-2022 = historical 2001-2014 + scenario 2015-2022, as in 14; "mid" = mean of SSP2-4.5 and
SSP5-8.5 of the multi-model mean warming, the convention of the Methods.

Run: python -E -P 15b_grid_season_ratio.py      (netCDF4 is in the user site)
Output: out/15_fire_season_grid.txt, out/15_fire_season_grid.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = "D:/download/CoaR"
GRID = os.path.join(ROOT, "data_ext", "cds_atlas_grid")
OUT = os.path.join(ROOT, "out")
NC = {"historical": "t_CMIP6_historical_mon_185001-201412.nc",
      "ssp245": "t_CMIP6_ssp245_mon_201501-210012.nc",
      "ssp585": "t_CMIP6_ssp585_mon_201501-210012.nc"}
JJAS = (6, 7, 8, 9)
BASE = (2001, 2022)
DEC = {"2030s": (2030, 2039), "2080s": (2080, 2089)}
MINE = ("ACCESS-ESM1-5 BCC-CSM2-MR CESM2 CESM2-WACCM CMCC-CM2-SR5 CNRM-ESM2-1 CanESM5 EC-Earth3-Veg "
        "EC-Earth3-Veg-LR INM-CM4-8 INM-CM5-0 IPSL-CM6A-LR KIOST-ESM MIROC-ES2L MPI-ESM1-2-LR NorESM2-LM "
        "NorESM2-MM TaiESM1 UKESM1-0-LL").split()
def pilot_points():
    """The one-degree points carrying the pilot cells: row and column indices and the cell count of each."""
    c = pd.read_csv(os.path.join(OUT, "m1_cells.csv"))
    g = pd.DataFrame({"glat": np.floor(c.lat) + 0.5, "glon": np.floor(c.lon) + 0.5})
    w = g.groupby(["glat", "glon"]).size().rename("n").reset_index()
    w["i"] = ((w.glat + 89.5).round()).astype(int)          # lat index, centres -89.5 .. 89.5
    w["j"] = ((w.glon + 179.5).round()).astype(int)          # lon index, centres -179.5 .. 179.5
    return w


def open_nc(key):
    import netCDF4 as nc
    p = os.path.join(GRID, NC[key])
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}; extract it from {key}.zip first")
    return nc.Dataset(p, "r")


def years_months(d):
    import netCDF4 as nc
    t = d.variables["time"]
    dt = nc.num2date(t[:], t.units, getattr(t, "calendar", "standard"))
    return (np.array([x.year for x in dt], dtype=int),
            np.array([x.month for x in dt], dtype=int))


def field_mean(var, m, idx, w, coslat):
    """Mean over the selected times for member m: (pilot weighted mean, global cos-lat weighted mean)."""
    x = np.ma.masked_invalid(var[m, idx, :, :]).mean(axis=0)
    pil = float(np.ma.average(x[w.i.values, w.j.values], weights=w.n.values))
    glo = float(np.ma.average(x, weights=np.broadcast_to(coslat[:, None], x.shape)))
    return pil, glo


def sel(years, months, period, season):
    k = (years >= period[0]) & (years <= period[1])
    if season:
        k &= np.isin(months, JJAS)
    return np.where(k)[0]


def main():
    w = pilot_points()
    print(f"pilot cells on {len(w)} one-degree points, {int(w.n.sum())} cells, "
          f"lat {w.glat.min()}..{w.glat.max()}, lon {w.glon.min()}..{w.glon.max()}")
    coast = (w.glon == -124.5)
    print(f"  of which {coast.sum()} points are partly ocean (lon -124.5), carrying {int(w[coast].n.sum())} cells")

    dh = open_nc("historical")
    hmod = [str(x) for x in dh.variables["gcm_model"][:]]      # 35 members, own order
    yh, mh = years_months(dh)
    coslat = np.cos(np.deg2rad(dh.variables["lat"][:]))
    rows = []
    for scen in ("ssp245", "ssp585"):
        ds = open_nc(scen)
        ys, ms = years_months(ds)
        smod = [str(x) for x in ds.variables["gcm_model"][:]]  # 34 members, a different order
        for name in MINE:
            if name not in smod or name not in hmod:
                where = "the scenario" if name not in smod else "historical"
                print(f"  {scen} {name}: absent from {where} ensemble, skipped")
                continue
            m, mhist = smod.index(name), hmod.index(name)
            acc = {}
            for season in (False, True):
                # baseline: historical 2001-2014 + scenario 2015-2022
                bh_p, bh_g = field_mean(dh.variables["t"], mhist, sel(yh, mh, (2001, 2014), season), w, coslat)
                bs_p, bs_g = field_mean(ds.variables["t"], m, sel(ys, ms, (2015, 2022), season), w, coslat)
                nh = len(sel(yh, mh, (2001, 2014), season)); ns = len(sel(ys, ms, (2015, 2022), season))
                b_p = (bh_p * nh + bs_p * ns) / (nh + ns)
                b_g = (bh_g * nh + bs_g * ns) / (nh + ns)
                for dec, per in DEC.items():
                    f_p, f_g = field_mean(ds.variables["t"], m, sel(ys, ms, per, season), w, coslat)
                    acc[(season, dec)] = (f_p - b_p, f_g - b_g)
            for dec in DEC:
                ap, ag = acc[(False, dec)]
                jp, jg = acc[(True, dec)]
                rows.append(dict(scen=scen, model=name, dec=dec, pilot_ann=ap, pilot_jjas=jp,
                                 glob_ann=ag, glob_jjas=jg))
            print(f"  {scen} {name:18s} 2080s pilot ann {acc[(False, '2080s')][0]:+.2f} "
                  f"JJAS {acc[(True, '2080s')][0]:+.2f} global ann {acc[(False, '2080s')][1]:+.2f}", flush=True)
        ds.close()
    dh.close()
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "15_grid_per_model.csv"), index=False)
    report(pd.DataFrame(rows))


def report(df):
    L = ["15b - Fire-season over annual warming at the pilot cells, gridded CMIP6 of the IPCC AR6 Atlas",
         f"(CDS projections-climate-atlas, doi 10.24381/cds.5292a2b0; {df.model.nunique()} of the 19 models of "
         "MSD-data script 53 on the 1-degree Atlas grid; 92 grid points weighted by the pilot cells they carry)",
         "",
         f"{'scenario':9s} {'decade':7s} {'n':>3s} {'global ann':>11s} {'pilot ann':>10s} {'pilot JJAS':>11s} "
         f"{'ratio ann':>10s} {'ratio JJAS':>11s} {'JJAS/ann':>9s}"]
    agg = {}
    for (sc, dec), g in df.groupby(["scen", "dec"]):
        ga, pa, pj = g.glob_ann.mean(), g.pilot_ann.mean(), g.pilot_jjas.mean()
        agg[(sc, dec)] = (ga, pa, pj, len(g))
        L.append(f"{sc:9s} {dec:7s} {len(g):3d} {ga:+11.2f} {pa:+10.2f} {pj:+11.2f} "
                 f"{pa / ga:10.3f} {pj / ga:11.3f} {pj / pa:9.3f}")
    L.append("")
    out = {}
    for dec in DEC:
        ga = np.mean([agg[(s, dec)][0] for s in ("ssp245", "ssp585")])
        pa = np.mean([agg[(s, dec)][1] for s in ("ssp245", "ssp585")])
        pj = np.mean([agg[(s, dec)][2] for s in ("ssp245", "ssp585")])
        out[dec] = dict(ratio_rg=pj / ga, ratio_rg_annual=pa / ga, jjas_over_annual=pj / pa,
                        global_ann=ga, pilot_ann=pa, pilot_jjas=pj)
        L.append(f"mid (mean of the two scenarios) {dec}: global {ga:+.2f} K, pilot annual {pa:+.2f} K, "
                 f"pilot JJAS {pj:+.2f} K")
        L.append(f"  ratio annual {pa / ga:.4f}, ratio JJAS {pj / ga:.4f}, JJAS/annual {pj / pa:.4f}")
    old = json.load(open(os.path.join(OUT, "14_fire_season.json"), encoding="utf-8"))
    L += ["",
          f"comparison with 14 (regional rescaling): ratio_rg {old['ratio_rg']:.4f} -> {out['2080s']['ratio_rg']:.4f} "
          f"({100 * (out['2080s']['ratio_rg'] / old['ratio_rg'] - 1):+.1f}%)",
          f"  annual ratio {old['ratio_rg_annual']:.4f} -> {out['2080s']['ratio_rg_annual']:.4f}",
          f"  JJAS/annual 2080s {old['jjas_over_annual']['2080s']:.4f} -> {out['2080s']['jjas_over_annual']:.4f}",
          f"  observed fire sensitivity per K global: 0.940 x {out['2080s']['ratio_rg']:.4f} = "
          f"{0.94 * out['2080s']['ratio_rg']:.3f} (was {0.94 * old['ratio_rg']:.3f})"]
    txt = "\n".join(L)
    print(); print(txt)
    open(os.path.join(OUT, "15_fire_season_grid.txt"), "w", encoding="utf-8").write(txt + "\n")
    json.dump({"ratio_rg": out["2080s"]["ratio_rg"], "ratio_rg_annual": out["2080s"]["ratio_rg_annual"],
               "jjas_over_annual": {d: out[d]["jjas_over_annual"] for d in DEC},
               "per_decade": out, "n_models": int(df.model.nunique()), "source": "CDS projections-climate-atlas"},
              open(os.path.join(OUT, "15_fire_season_grid.json"), "w", encoding="utf-8"), indent=1)
    print("\nwritten out/15_fire_season_grid.{txt,json} and out/15_grid_per_model.csv")


if __name__ == "__main__":
    main()
