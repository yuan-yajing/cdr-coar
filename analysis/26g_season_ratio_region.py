"""26g - Fire-season warming per K of global annual-mean warming at the cells of every region (15b, generalised).

15b computed, at the pilot cells on the 1-degree CMIP6 grid of the IPCC AR6 Atlas, the June-September warming of the
2030s and 2080s over 2001-2022 against global annual-mean warming; ratio_rg = 1.476584 (out/15_fire_season_grid.json)
converts the per-K-regional elasticities of M1 to per K global. This does the same for every region with its own
fire season from 25b (pilot and Mediterranean June-September, south-east Australia October-February), reading each
model's fields once for all regions. Method, models, baseline and scenario mean are 15b's (15b_grid_season_ratio.py:
28-33, 60-65, 99-107, 136-141); only the point set and the months change.
Season months across the year boundary: the decade mean of October-February is taken as the mean over the months
10, 11, 12, 1, 2 inside the decade's years, as 15b takes June-September; the one-season shift at the decade edges is
a fifth of a season in ten and is ignored. The ratio does not depend on the temperature convention (cur or lag of
26b): lag is a weighted mean of seasons with weights summing to one, so its decade mean is the season's decade mean.
Interface check: the pilot must reproduce 15b's ratio_rg to 1e-4.
Usage: python -E -P 26g_season_ratio_region.py      (netCDF4 is in the user site)
Output: out/26g_season_ratio_region.txt, out/26g_season_ratio_region.json, out/26g_per_model.csv
"""
import importlib.util as ilu
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sp = ilu.spec_from_file_location("m15b", os.path.join(HERE, "15b_grid_season_ratio.py"))
m15b = ilu.module_from_spec(sp)
sp.loader.exec_module(m15b)
OUT = m15b.OUT
SB = np.load(os.path.join(OUT, "25b_season_booking.npz"))
REGIONS = ("pilot", "se_australia", "mediterranean")
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def cells(region):
    """Cell centres: 26b's cells file, or -- if 26b has not yet run for the region (it waits for ERA5) -- the same
    cells rebuilt with 26b's own window6/select_cells, which do not need temperature."""
    p = os.path.join(OUT, f"r_{region}_cells.csv")
    if os.path.exists(p):
        return pd.read_csv(p)
    s = ilu.spec_from_file_location("m26b", os.path.join(HERE, "26b_region_prepare.py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    r = m.REG[region]
    W = m.window6(r["lon"], r["lat"])
    lat, lon, _, _ = m.loss_records(W, m.select_cells(region, W))
    say(f"  {region}: cells file not yet written by 26b; {len(lat):,} cells rebuilt with 26b's functions")
    return pd.DataFrame(dict(lat=lat, lon=lon))


def points(region):
    """One-degree points carrying the region's cells and the number of cells on each (15b.pilot_points)."""
    c = cells(region)
    g = pd.DataFrame({"glat": np.floor(c.lat) + 0.5, "glon": np.floor(c.lon) + 0.5})
    w = g.groupby(["glat", "glon"]).size().rename("n").reset_index()
    w["i"] = ((w.glat + 89.5).round()).astype(int)
    w["j"] = ((w.glon + 179.5).round()).astype(int)
    return w


def sel(years, months, period, mset):
    k = (years >= period[0]) & (years <= period[1])
    if mset is not None:
        k &= np.isin(months, mset)
    return np.where(k)[0]
def field(var, m, idx):
    return np.ma.masked_invalid(var[m, idx, :, :]).mean(axis=0)


def at(x, w):
    return float(np.ma.average(x[w.i.values, w.j.values], weights=w.n.values))


def main():
    W = {g: points(g) for g in REGIONS}
    MS = {g: tuple(int(v) for v in SB[f"{g}_months"]) for g in REGIONS}
    for g in REGIONS:
        say(f"{g}: {int(W[g].n.sum()):,} cells on {len(W[g])} one-degree points; fire season months {MS[g]}")
    sets = {"ann": None, **{ms: ms for ms in set(MS.values())}}
    dh = m15b.open_nc("historical")
    hmod = [str(x) for x in dh.variables["gcm_model"][:]]
    yh, mh = m15b.years_months(dh)
    coslat = np.cos(np.deg2rad(dh.variables["lat"][:]))
    rows = []
    for scen in ("ssp245", "ssp585"):
        ds = m15b.open_nc(scen)
        ys, ms_ = m15b.years_months(ds)
        smod = [str(x) for x in ds.variables["gcm_model"][:]]
        for name in m15b.MINE:
            if name not in smod or name not in hmod:
                say(f"  {scen} {name}: absent, skipped (as 15b)")
                continue
            m, mhist = smod.index(name), hmod.index(name)
            acc = {}
            for key, mset in sets.items():
                ih, is_ = sel(yh, mh, (2001, 2014), mset), sel(ys, ms_, (2015, 2022), mset)
                bh, bs = field(dh.variables["t"], mhist, ih), field(ds.variables["t"], m, is_)
                base = (bh * len(ih) + bs * len(is_)) / (len(ih) + len(is_))
                for dec, per in m15b.DEC.items():
                    acc[(key, dec)] = field(ds.variables["t"], m, sel(ys, ms_, per, mset)) - base
            for dec in m15b.DEC:
                ga = float(np.ma.average(acc[("ann", dec)], weights=np.broadcast_to(coslat[:, None],
                                                                                   acc[("ann", dec)].shape)))
                for g in REGIONS:
                    rows.append(dict(scen=scen, model=name, dec=dec, region=g, glob_ann=ga,
                                     reg_ann=at(acc[("ann", dec)], W[g]), reg_season=at(acc[(MS[g], dec)], W[g])))
            say(f"  {scen} {name:18s} done", )
        ds.close()
    dh.close()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "26g_per_model.csv"), index=False)
    report(df, MS)


def report(df, MS):
    out = {}
    say("")
    for g in REGIONS:
        out[g] = {}
        for dec in m15b.DEC:
            agg = df[(df.region == g) & (df.dec == dec)].groupby("scen")[["glob_ann", "reg_ann", "reg_season"]].mean()
            ga, ra, rs = agg.glob_ann.mean(), agg.reg_ann.mean(), agg.reg_season.mean()     # mid = mean of scenarios
            out[g][dec] = dict(ratio_rg=rs / ga, ratio_rg_annual=ra / ga, season_over_annual=rs / ra,
                               global_ann=ga, reg_ann=ra, reg_season=rs)
        # per-model spread of the 2080s ratio (scenario mean per model), as 22 used for the pilot
        pm = df[(df.region == g) & (df.dec == "2080s")].groupby("model")[["glob_ann", "reg_season"]].mean()
        rr = pm.reg_season / pm.glob_ann
        o = out[g]["2080s"]
        o.update(model_median=float(rr.median()), model_p10=float(rr.quantile(0.1)),
                 model_p90=float(rr.quantile(0.9)), n_models=int(len(rr)))
        say(f"{g:14s} season {MS[g]}: 2080s ratio_rg {o['ratio_rg']:.4f} (annual {o['ratio_rg_annual']:.4f} x "
            f"season/annual {o['season_over_annual']:.4f}); per model median {o['model_median']:.3f}, "
            f"10-90% {o['model_p10']:.3f}-{o['model_p90']:.3f} ({o['n_models']} models); 2030s ratio_rg "
            f"{out[g]['2030s']['ratio_rg']:.4f}")
    ref = json.load(open(os.path.join(OUT, "15_fire_season_grid.json"), encoding="utf-8"))["ratio_rg"]
    d = abs(out["pilot"]["2080s"]["ratio_rg"] - ref)
    say(f"\ninterface check: pilot 2080s ratio_rg {out['pilot']['2080s']['ratio_rg']:.6f} vs 15b {ref:.6f}, "
        f"|difference| {d:.1e} -> {'PASS' if d < 1e-4 else 'FAIL'}")
    with open(os.path.join(OUT, "26g_season_ratio_region.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(OUT, "26g_season_ratio_region.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
