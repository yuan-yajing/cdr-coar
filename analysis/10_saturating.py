"""10 - Fuel-limited, saturating temperature response of the fire hazard for the century CoaR (follow-up of 09).

The exponential responses of 09 imply 8-285 x the stand-replacing rate by 2085. A forest cannot lose canopy to fire
more often than its fuel lets fire return, so the rate is bounded. Ceilings (fraction of forest area per year):
  A  historical fuel limit: 1 / FRI_ALLFIR of LANDFIRE 2016 Remap (all fires of the historical regime, forest and
     woodland BpS, mean over the cell's forest pixels as in script 106): warming at most turns every fire the
     historical fuel regime sustained into a stand-replacing one (severity shift, no increase of fire frequency)
  B  warmer analog: the median of 1 / FRI_ALLFIR over the pilot cells whose fire-season climatology (tclim of 04b,
     ERA5 Jun-Sep 2001-2015) is within 0.5 K of the cell's climatology + dT (the warmest 5% of cells when no cell
     is that warm), and at least ceiling A: frequency may rise to that of forests that are now dT warmer, every fire
     stand-replacing. Moisture is not matched, so B is a loose bound.
Response: logistic in the rate, r(dT) = c / (1 + (c / r0 - 1) exp(-b dT)), c = max(ceiling, r0), r0 = the article's
base rate (Cox + LANDFIRE replacement floor); initial elasticity b per cell from the 09 multipliers,
b = ln(m_2085) / dT_2085 (interannual, detrended, trend-implied). Multipliers r(dT) / r0 at the 2030s and 2080s
warming of 09 (fire season, CMIP6, pilot mean) enter the article's hazard path (script 90) and the main engine model
of script 131 (K = 4000, seed 131, as 05 and 09). Other disturbance: process multipliers.
Output: out/10_saturating.txt, out/10_landfire_rates.npz
"""
import glob
import importlib.util
import os
import time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m09 = load("m09", os.path.join(HERE, "09_warming_hazard.py"))
cc, OUT, WU = m09.cc, m09.OUT, m09.WU
RESP = ("interannual", "detrended", "trend-implied")


def landfire_rates():
    """Per-cell mean of 1/FRI over forest and woodland pixels (replacement, all fires), method of script 106."""
    import rasterio
    tif = glob.glob("D:/LANDFIRE/pacific/*.tif")[0]
    att = pd.read_csv("D:/LANDFIRE/attr/LF2016_FRI.csv")
    forest = att.BPS_NAME.str.contains("Forest|Woodland", case=False, na=False)
    cl = pd.read_csv(os.path.join(cc.AN, "out", "wu", "inla_pacific_cells.csv"))
    with rasterio.open(tif) as s:
        a = s.read(1)
        T = s.transform
    rows, cols = rasterio.transform.rowcol(T, cl.lon.values, cl.lat.values)
    hr, hc = int(round((1 / 12) / abs(T.e))), int(round((1 / 12) / T.a))
    out = {}
    for col in ("FRI_REPLAC", "FRI_ALLFIR"):
        lut = dict(zip(att.VALUE, np.where(forest & (att[col] > 0), 1.0 / att[col].where(att[col] > 0, np.nan), np.nan)))
        vals = np.unique(a)
        h = np.full(a.shape, np.nan)
        for v in vals:
            f = lut.get(int(v), np.nan)
            if np.isfinite(f):
                h[a == v] = f
        z = np.full(len(cl), np.nan)
        for k, (r, c) in enumerate(zip(rows, cols)):
            blk = h[max(r - hr, 0):r + hr + 1, max(c - hc, 0):c + hc + 1]
            if np.isfinite(blk).any():
                z[k] = np.nanmean(blk)
        out[col] = np.where(np.isfinite(z), z, np.nanmedian(z))
    return out


def analog_ceiling(tclim, rall, dT):
    """Median all-fire rate of the cells whose climatology is within 0.5 K of tclim + dT (warmest 5% if none)."""
    warm = rall[tclim >= np.quantile(tclim, 0.95)]
    out = np.empty_like(rall)
    for i, t in enumerate(tclim + dT):
        k = np.abs(tclim - t) < 0.5
        out[i] = np.median(rall[k]) if k.sum() >= 10 else np.median(warm)
    return np.maximum(out, rall)


def sat(r0, b, dT, cap):
    c = np.maximum(cap, r0)
    return c / (1 + (c / r0 - 1) * np.exp(-b * dT))
def main():
    t0 = time.time()
    md, m90, m131 = cc.pilot()
    c = md.c
    lf = landfire_rates()
    rrep, rall = lf["FRI_REPLAC"], lf["FRI_ALLFIR"]
    old = np.load(os.path.join(WU, "landfire_hazard.npy"))
    ok = np.isfinite(old)
    np.savez_compressed(os.path.join(OUT, "10_landfire_rates.npz"), replac=rrep, allfire=rall)
    tclim = pd.read_csv(os.path.join(OUT, "m1_cells.csv")).sort_values("cell").tclim.values
    w = cc.pilot_warming(c)                     # fire-season warming (14_fire_season_ratio.py)
    dT = {"near": w["near"], "far": w["far"]}
    z9 = np.load(os.path.join(OUT, "09_warming_hazard.npz"))
    hz = np.load(os.path.join(WU, "cox_hazard.npz"))
    r0, ro = hz["Cox_floor_fire"], hz["Cox_clim_other"]
    fn, ff = m90.m88.multipliers(c, "fire", "ssp370")
    capA = {k: rall for k in dT}
    capB = {k: analog_ceiling(tclim, rall, v) for k, v in dT.items()}
    q = lambda v: f"median {100 * np.median(v):.2f}%, 10-90% [{100 * np.quantile(v, .1):.2f}, {100 * np.quantile(v, .9):.2f}]"
    L = [__doc__.split("\n")[0], "",
         f"check: 1/FRI_REPLAC recomputed vs out/wu/landfire_hazard.npy, max abs diff {np.nanmax(np.abs(rrep[ok] - old[ok])):.1e}",
         f"LANDFIRE historical rates per cell (%/yr): replacement {q(rrep)}; all fires {q(rall)}; "
         f"all / replacement median {np.median(rall / rrep):.1f}",
         f"article base rate r0 (Cox + replacement floor): {q(r0)}; cells with r0 >= ceiling A: {np.mean(r0 >= rall):.0%}",
         f"ceiling B (warmer analog), 2080s: {q(capB['far'])}; tclim range {tclim.min():+.1f} to {tclim.max():+.1f} K",
         f"warming (fire season, pilot): 2030s {dT['near']:.2f} K, 2080s {dT['far']:.2f} K", "",
         f"  {'response':30s} {'near med':>8s} {'far med':>8s} {'far p10':>8s} {'far p90':>8s} {'at cap 2080s':>12s}"]
    cases = [("process (article)", fn, ff, None)]
    for nm in RESP:
        m = z9[f"mult_{nm}"]
        cases.append((f"{nm}, unbounded", m[0], m[1], None))
        b = np.log(np.maximum(m[1], 1e-9)) / dT["far"]
        for lab, cap in (("A", capA), ("B", capB)):
            mn, mf = (sat(r0, b, dT[k], cap[k]) / r0 for k in ("near", "far"))
            atcap = np.mean(r0 * mf >= 0.9 * np.maximum(cap["far"], r0))
            cases.append((f"{nm}, ceiling {lab}", mn, mf, atcap))
    sm = z9["mult_space-for-time"]
    cases.append(("space-for-time, unbounded", sm[0], sm[1], None))
    for nm, mn, mf, ac in cases:
        L.append(f"  {nm:30s} {np.median(mn):8.2f} {np.median(mf):8.2f} {np.quantile(mf, .1):8.2f} {np.quantile(mf, .9):8.2f} "
                 + (f"{100 * ac:11.0f}%" if ac is not None else f"{'':12s}"))
    res = m09.engine(md, m90, m131, [(r0, ro, mn, mf) for _, mn, mf, _ in cases])
    ref = res[0][0]
    L += ["", f"  {'response':30s} {'P(rev)':>7s} {'E[L]':>7s} {'CoaR95':>7s} {'CoES95':>7s} {'CoaR vs article':>15s}"]
    for (nm, *_), (Lc, p) in zip(cases, res):
        qv = np.quantile(Lc, 0.95)
        L.append(f"  {nm:30s} {p:7.3f} {Lc.mean():7.4f} {qv:7.4f} {cc.cvar(Lc):7.4f} "
                 f"{100 * (qv / np.quantile(ref, 0.95) - 1):+14.1f}%")
    L += ["", f"run time {time.time() - t0:.0f} s"]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "10_saturating.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
