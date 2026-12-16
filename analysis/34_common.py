"""34 - Shared pieces of the checks: 34b (estimation uncertainty of the century CoaR), 34c (the drought
term of the plan's Eq. 11) and 34d (the closed forms of the plan's Eqs. 13 and 15). Nothing existing is edited.

engine_many  09's / 30b's main engine model (CDR 131: year-by-year t copula, shared climate multipliers, first event
             stand-replacing) for many cases in one pass over the same random numbers. Same generator, same draw
             order and the same event test as 30b.engine_r (E < mult * dH), so a case given to both returns the same
             losses exactly; 34b checks this. The first-event year is stored as uint8 (H = 100 < 255) and 'alive' is
             T == H, which is what lets several hundred cases share one pass in a few GB.
             exact=False tests E / mult < dH instead (one division per year instead of one product per case and
             year, which is what makes hundreds of cases affordable). The two tests can differ only where E / (mult
             dH) rounds to 1; 34b counts the realizations in which a case differs from 30b's to show how often.
inputs       the cases' common inputs for a region: cells, base rates, process multipliers, dependence, sigma,
             warming, trend, cooling of the afforestation contract -- built exactly as 30b.region_run builds them.
"""
import importlib.util
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.special import stdtr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


m30 = load("m30b", os.path.join(HERE, "30b_century_region.py"))
m09, m05, cc = m30.m09, m30.m05, m30.cc
OUT, WU = cc.OUT, m30.WU
BETA = cc.BETA
FLOOR = "LANDFIRE floor (article)"


def inputs(region):
    md, m90, m131 = cc.pilot()
    if region == "pilot":
        lat, lon, groups = md.c["lat"], md.c["lon"], md.c["state"]
        hz = np.load(os.path.join(WU, "cox_hazard.npz"))
        base = {FLOOR: hz["Cox_floor_fire"], "no floor": hz["Cox_clim_fire"]}
        base_o = hz["Cox_clim_other"]
    else:
        cl = pd.read_csv(os.path.join(OUT, f"cox_{region}_cells.csv"), float_precision="round_trip")
        lat, lon, groups = cl.lat.values, cl.lon.values, np.zeros(len(cl), int)
        h = np.load(os.path.join(OUT, "28c_cox_hazard_region.npz"))
        assert np.allclose(h[f"{region}_lat"], lat)
        base = {"no floor": h[f"{region}_fire"]}
        base_o = h[f"{region}_other"]
    (fn, ff), _ = m30.multipliers(lat, lon, groups, "fire", "ssp370")
    (on, of), _ = m30.mult_other(lat, lon, groups)
    nu, par = m30.dependence(region, m131)
    return dict(region=region, md=md, m90=m90, m131=m131, lat=lat, lon=lon, groups=groups, base=base,
                base_o=base_o, fn=fn, ff=ff, on=on, of=of, nu=nu, par=par, sig=m30.SIGMA[region],
                w=m30.warming(region, lat, lon), dl=md.dl, binf=md.binf)


def engine_many(I, cases, Kc=4000, seed=131, keep=(), sig=None, log=None, exact=True):
    """cases: list of (fire rate, other rate, fire near, fire far). Returns [(Lc, P(rev))] and {index: T} for the
    indices in `keep`. sig overrides the region's sigma (34d uses 0 to switch the shared multipliers off)."""
    t0 = time.time()
    m90, m131 = I["m90"], I["m131"]
    dl, binf, nu = I["dl"], I["binf"], I["nu"]
    H, M = len(dl), len(I["lat"])
    assert H < 255
    D = m90.m88.gc_dist(I["lat"], I["lon"])
    Lc = np.linalg.cholesky(m131.corr_matrix(D, I["par"]) + 1e-9 * np.eye(M))
    dH = []
    for rf, ro, a, b in cases:
        Hf, Ho = m90.path(rf, a, b)[0], m90.path(ro, I["on"], I["of"])[0]
        dH.append([np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0) for Hc in (Hf, Ho)])
    rng = np.random.default_rng(seed)
    mult = [np.exp(s * rng.standard_normal(Kc) - s * s / 2) for s in (I["sig"] if sig is None else sig)]
    T = [np.full((Kc, M), H, np.uint8) for _ in cases]
    for t in range(H):
        for j in (0, 1):
            Z = (Lc @ rng.standard_normal((M, Kc))).T
            E = -np.log(stdtr(nu, Z / np.sqrt(rng.chisquare(nu, Kc) / nu)[:, None]))
            mj = mult[j][:, None]
            Er = None if exact else E / mj
            for c in range(len(cases)):
                hit = (E < mj * dH[c][j][t][None, :]) if exact else (Er < dH[c][j][t][None, :])
                np.putmask(T[c], hit & (T[c] == H), t)
        if log and t % 25 == 0:
            log(f"    engine year {t} ({len(cases)} cases, {time.time() - t0:.0f} s)")
    out, kept = [], {}
    for c in range(len(cases)):
        hit = T[c] < H
        out.append((np.where(hit, dl[np.minimum(T[c], H - 1)], 0).mean(1) / binf, float(hit.mean())))
        if c in keep:
            kept[c] = T[c]
    return out, kept


def coar(x):
    return float(np.quantile(x, BETA))
