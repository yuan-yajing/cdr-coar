"""14 - Fire-season (June-September) warming of the pilot region relative to global warming, CMIP6.

The Methods convert the regional temperature sensitivity to global warming with 1.22, the pilot-mean ANNUAL warming
over the global annual-mean warming (cmip6_deltas.nc of MSD-data script 53: 22 models of Wu et al. Table S3,
baseline 2001-2022, decade 2080-2089, mean of SSP2-4.5 and SSP5-8.5; 0.5-degree interpolated, nearest cell). The
regional term of the hazard model is the June-September temperature, so the matching ratio uses the June-September
warming of the pilot region.

Data: monthly tas of the IPCC WGI Atlas aggregated on the AR6 reference regions (Iturbide et al. 2020, ESSD 12,
2959; github.com/IPCC-WG1/Atlas, datasets-aggregated-regionally), fetched by 14_fetch_atlas.sh: land means of the
region WNA (western North America, which contains the pilot cells) and the land+sea column "world" (global mean).
19 of the 22 models of script 53 are in the Atlas (no CanESM5-CanOE, EC-Earth3-CC, ACCESS-ESM1-5 r32 -> r1,
MIROC-ES2L r2 -> r1, EC-Earth3-Veg r12 -> r1). WNA is larger than the pilot box (it reaches the Rockies and the
desert south-west), so the pilot-box annual ratio of cmip6_deltas.nc is computed for the same models and the
fire-season ratio is reported both for WNA and rescaled to the pilot box with the annual pilot/WNA factor.
(A direct read of the gridded Pangeo CMIP6 store was tried first; at 0.2-0.4 MB/s it needed hours per model.)

Run: python -I 14_fire_season_ratio.py
Output: out/14_fire_season_ratio.txt
"""
import glob
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.stdout.reconfigure(encoding="utf-8")
ROOT = "D:/download/CoaR"
AN = r"C:\Users\DELL\Desktop\MSD-data\analysis"
ATLAS = os.path.join(ROOT, "data_ext", "ipcc_atlas")
OUT = os.path.join(ROOT, "out", "14_fire_season_ratio.txt")
SCEN = ["ssp245", "ssp370", "ssp585"]
BASE = (2001, 2022)
DEC = {"2030s": (2030, 2039), "2080s": (2080, 2089)}
JJAS = [6, 7, 8, 9]


def read(area, model, exp, member):
    f = os.path.join(ATLAS, area, f"CMIP6_{model}_{exp}_{member}.csv")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(io.StringIO("".join(l for l in io.open(f, encoding="utf-8") if not l.startswith("#"))))
    d["year"] = d.date.str[:4].astype(int)
    d["month"] = d.date.str[5:7].astype(int)
    return d


def models():
    out = []
    for f in sorted(glob.glob(os.path.join(ATLAS, "land", "CMIP6_*_historical_*.csv"))):
        b = os.path.basename(f)[6:-4]
        m, mem = b.split("_historical_")
        out.append((m, mem))
    return out


def pmean(d, col, y0, y1, months=None):
    k = (d.year >= y0) & (d.year <= y1)
    if months is not None:
        k &= d.month.isin(months)
    n = int(k.sum())
    want = (y1 - y0 + 1) * (12 if months is None else len(months))
    assert n == want, (col, y0, y1, n, want)
    return float(d.loc[k, col].mean())


def deltas(m, mem):
    """Warming of WNA land (annual, JJAS) and of the global mean (annual) vs 2001-2022 for each scenario."""
    hl, hs = read("land", m, "historical", mem), read("landsea", m, "historical", mem)
    res = {}
    for sc in SCEN:
        fl, fs = read("land", m, sc, mem), read("landsea", m, sc, mem)
        if fl is None or fs is None:
            continue
        L, S = pd.concat([hl, fl]), pd.concat([hs, fs])
        b = {"ann": pmean(L, "WNA", *BASE), "jjas": pmean(L, "WNA", *BASE, JJAS), "glob": pmean(S, "world", *BASE)}
        for d, (y0, y1) in DEC.items():
            res[(sc, d)] = {"ann": pmean(L, "WNA", y0, y1) - b["ann"],
                            "jjas": pmean(L, "WNA", y0, y1, JJAS) - b["jjas"],
                            "glob": pmean(S, "world", y0, y1) - b["glob"]}
    return res


def pilot_box(names):
    """Pilot-mean annual warming and global annual warming of cmip6_deltas.nc per model (script 53 cache), 2080s,
    for the Atlas models; returns {model: {scen: (pilot, global)}}."""
    c = pd.read_csv(os.path.join(ROOT, "out", "m1_cells.csv"))
    out = {}
    for m in names:
        f = os.path.join(AN, "out", "wu", "cmip6_cache", f"{m}.nc")
        if not os.path.exists(f):
            continue
        x = xr.open_dataset(f).dT.sel(decade=2080)
        g = x.weighted(np.cos(np.deg2rad(x.lat))).mean(("lat", "lon"))
        p = x.sel(lat=xr.DataArray(c.lat.values), lon=xr.DataArray(c.lon.values), method="nearest").mean("dim_0")
        out[m] = {s: (float(p.sel(scen=s)), float(g.sel(scen=s))) for s in ("ssp245", "ssp585")}
    return out


def main():
    ms = models()
    R = {m: deltas(m, mem) for m, mem in ms}
    L = ["14 - Fire-season (June-September) warming of the pilot region relative to global warming, CMIP6",
         f"IPCC WGI Atlas regional means (Iturbide et al. 2020), {len(ms)} models of MSD-data script 53; region WNA "
         f"(land); global = 'world' (land+sea); baseline {BASE[0]}-{BASE[1]} (historical + scenario)",
         "ratio = multi-model mean regional warming / multi-model mean global warming ('mid' = mean of SSP2-4.5 and "
         "SSP5-8.5, the convention of the 1.22 of the Methods)", ""]

    def ens(sc, d):
        scs = ["ssp245", "ssp585"] if sc == "mid" else [sc]
        rows = [{k: np.mean([R[m][(s, d)][k] for s in scs]) for k in ("ann", "jjas", "glob")}
                for m in R if all((s, d) in R[m] for s in scs)]
        df = pd.DataFrame(rows)
        return df.mean(), df

    L.append(f"{'scenario':8s} {'decade':6s} {'n':>3s} {'global':>7s} {'WNA ann':>8s} {'WNA JJAS':>9s} "
             f"{'ratio ann':>9s} {'ratio JJAS':>10s} {'JJAS/ann':>8s}  per-model JJAS/global p10-p90")
    E = {}
    for sc in ["mid"] + SCEN:
        for d in DEC:
            mu, df = ens(sc, d)
            E[(sc, d)] = mu
            pm = df.jjas / df.glob
            L.append(f"{sc:8s} {d:6s} {len(df):3d} {mu.glob:+7.2f} {mu.ann:+8.2f} {mu.jjas:+9.2f} "
                     f"{mu.ann / mu.glob:9.3f} {mu.jjas / mu.glob:10.3f} {mu.jjas / mu.ann:8.3f}  "
                     f"{np.percentile(pm, 10):.2f}-{np.percentile(pm, 90):.2f}")

    # pilot box (gridded, annual) vs WNA (annual) for the same models: rescaling of the JJAS ratio
    pb = pilot_box([m for m, _ in ms])
    both = [m for m in pb if ("ssp245", "2080s") in R[m] and ("ssp585", "2080s") in R[m]]
    pil = np.mean([np.mean([pb[m][s][0] for s in ("ssp245", "ssp585")]) for m in both])
    glo53 = np.mean([np.mean([pb[m][s][1] for s in ("ssp245", "ssp585")]) for m in both])
    wna = np.mean([np.mean([R[m][(s, "2080s")]["ann"] for s in ("ssp245", "ssp585")]) for m in both])
    glo = np.mean([np.mean([R[m][(s, "2080s")]["glob"] for s in ("ssp245", "ssp585")]) for m in both])
    jj = np.mean([np.mean([R[m][(s, "2080s")]["jjas"] for s in ("ssp245", "ssp585")]) for m in both])
    fac = (pil / glo53) / (wna / glo)
    L += ["", f"pilot box vs WNA, same {len(both)} models, mid scenarios, 2080s:",
          f"  annual ratio pilot box (cmip6_deltas, gridded) {pil / glo53:.3f}; Atlas WNA {wna / glo:.3f}; "
          f"factor pilot/WNA {fac:.3f}",
          f"  global warming 2080s: gridded {glo53:+.2f} K, Atlas 'world' {glo:+.2f} K",
          f"  JJAS ratio: WNA {jj / glo:.3f}; rescaled to the pilot box {fac * jj / glo:.3f} "
          f"(JJAS/annual of WNA {jj / wna:.3f} times the pilot annual ratio {pil / glo53:.3f})", ""]

    el, el_d, proc = 0.94, 0.64, 0.139
    for lab, key in (("Methods convention (mid, 2080s)", ("mid", "2080s")), ("SSP3-7.0, 2080s", ("ssp370", "2080s"))):
        mu = E[key]
        r_ann = fac * mu.ann / mu.glob
        r_jj = fac * mu.jjas / mu.glob
        L.append(f"{lab}: pilot ratio annual {r_ann:.2f}, JJAS {r_jj:.2f}; observed fire sensitivity per K global "
                 f"{el * r_ann:.2f} -> {el * r_jj:.2f}; detrended {el_d * r_ann:.2f} -> {el_d * r_jj:.2f}; "
                 f"ratio to the process models (0.139) {el * r_ann / proc:.1f} -> {el * r_jj / proc:.1f}")
    for d in DEC:
        mu = E[("mid", d)]
        L.append(f"warming of the fire season relative to the annual mean, WNA, mid scenarios, {d}: "
                 f"{mu.jjas / mu.ann:.3f} ({mu.jjas:+.2f} K against {mu.ann:+.2f} K)")
    mn, mf = E[("mid", "2030s")], E[("mid", "2080s")]
    js = {"ratio_rg": fac * mf.jjas / mf.glob, "ratio_rg_annual": pil / glo53,
          "jjas_over_annual": {"2030s": mn.jjas / mn.ann, "2080s": mf.jjas / mf.ann},
          "note": "pilot fire-season (JJAS) warming / global annual-mean warming, CMIP6 2080s, mean of SSP2-4.5 and "
                  "SSP5-8.5 (ratio_rg); JJAS / annual warming of AR6 region WNA (IPCC Atlas), used to turn the "
                  "pilot annual-mean warming of cmip6_deltas.nc into fire-season warming"}
    json.dump(js, open(os.path.join(ROOT, "out", "14_fire_season.json"), "w"), indent=1)
    L += ["", f"written out/14_fire_season.json: ratio_rg {js['ratio_rg']:.4f}, JJAS/annual 2030s "
          f"{js['jjas_over_annual']['2030s']:.4f}, 2080s {js['jjas_over_annual']['2080s']:.4f}"]
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
