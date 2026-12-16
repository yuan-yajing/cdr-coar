"""45 - The century CoaR under SSP2-4.5 and SSP5-8.5 separately. Nothing existing is edited.

The main century runs (09 / 30b, convention lag) take the fire-season warming of the mean of SSP2-4.5 and SSP5-8.5
(cmip6_deltas.nc annual warming x 26g's season/annual ratio, both scenario means), the other-disturbance
multipliers as the geometric mean of the two (CDR 90 mult_other), sigma_other as the mean of the two, and the
ISIMIP3b SSP3-7.0 fire multipliers (process response) and sigma_fire. Here each pathway is run on its own.
Design (fixed before any result was seen):
  SSP2-4.5      warming, other-disturbance multipliers and sigma_other of SSP2-4.5; sigma_fire of SSP3-7.0 (ISIMIP3b
                has no SSP2-4.5); no process row (no ISIMIP3b fire multipliers for SSP2-4.5)
  SSP5-8.5 (a)  warming, other-disturbance multipliers and sigma_other of SSP5-8.5; sigma_fire of SSP3-7.0, so that
                (a) differs from SSP2-4.5 only by the pathway of the inputs that both have
  SSP5-8.5 (b)  as (a) with ISIMIP3b SSP5-8.5's sigma_fire, and the process row with ISIMIP3b SSP5-8.5's multipliers
  warming of a pathway = mean over the cells of its annual warming (cmip6_deltas.nc, 2030 and 2080 decades) times
                its own season/annual ratio (26g_per_model.csv: mean over models of the season warming over the mean
                over models of the annual warming, by decade); the main run's warming is the same with both
                factors averaged over the two pathways
  sigma         continental far-period values of CDR 86 (fire) and 87 (other): North America (pilot) fire 0.31 /
                0.36 (SSP3-7.0 / SSP5-8.5), other 0.43 / 0.45 (SSP2-4.5 / SSP5-8.5); Oceania (south-east
                Australia) 0.19 / 0.23, 0.24 / 0.27; Europe (Mediterranean) 0.53 / 0.64, 0.31 / 0.36
Responses: 30b's four (30a fits at their posterior means, lag) and, for the pilot, the three exponential ones under
10's ceiling A as 34b builds them; base rate: the pilot's LANDFIRE floor (the article's), the regions' Cox model
without a bound. Engine: 34_common.engine_many, exact event test, seed 131, K = 4000 -- the same random numbers
in every pass, so the differences between pathways carry no Monte Carlo noise of their own.
Checks (they can fail): (1) the per-pathway pieces reproduce the main run's warming (relative 1e-6); (2) the
sigma table reproduces 30b's SIGMA (fire = SSP3-7.0, other = mean of the two); (3) the replay at the main warming
reproduces 30b's multipliers (relative 1e-12); (4) the main pass reproduces 30b's losses exactly (process and the
four responses) and, for the pilot, 10_saturating_lag's ceiling-A CoaR95 (to its printed 4 decimals).
History of check (1), stated because its tolerance was changed after a run: it was 1e-12 and failed in run 1
at 3e-8 to 9e-8. cmip6_deltas.nc is float32 and 30b.warming averages it over the scenarios before the cells,
this script over the cells per scenario; each order lies about 2e-8 from the float64 mean (checked on south-east
Australia, 2080s), so 1e-12 is below the precision of the field. 1e-6 since run 2. The main pass uses 30b's
warming itself, so check (1) only tests that the per-pathway construction is the main run's.
Usage: python -E -P 45_pathways.py <pilot|se_australia|mediterranean>
Output: out/45_pathways_<region>.txt, .npz
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
b34 = __import__("importlib").import_module("34b_coar_uncertainty")
C, m30, cc, m10 = b34.C, b34.m30, b34.cc, b34.m10
OUT = b34.OUT
CASES, SPEC, CAPPED = b34.CASES, b34.SPEC, b34.CAPPED
CONV = "lag"
PATHS = ("ssp245", "ssp585")
SIG_FIRE = {"ssp370": {"pilot": 0.31, "se_australia": 0.19, "mediterranean": 0.53},
            "ssp585": {"pilot": 0.36, "se_australia": 0.23, "mediterranean": 0.64}}
SIG_OTHER = {"ssp245": {"pilot": 0.43, "se_australia": 0.24, "mediterranean": 0.31},
             "ssp585": {"pilot": 0.45, "se_australia": 0.27, "mediterranean": 0.36}}
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def warming_paths(region, lat, lon):
    """Annual warming at the cells and the season/annual ratio, per pathway and decade (2030s, 2080s)."""
    import xarray as xr
    x = xr.open_dataset(os.path.join(cc.AN, "out", "wu", "cmip6_deltas.nc")).dT_mean
    pts = x.sel(lat=xr.DataArray(lat), lon=xr.DataArray(lon), method="nearest")
    pm = pd.read_csv(os.path.join(OUT, "26g_per_model.csv"))
    out = {}
    for p in PATHS:
        for k, dec, yr in (("near", "2030s", 2030), ("far", "2080s", 2080)):
            an = float(pts.sel(scen=p, decade=yr).mean())
            d = pm[(pm.region == region) & (pm.dec == dec) & (pm.scen == p)]
            out[(p, k)] = dict(an=an, rs=float(d.reg_season.mean()), ra=float(d.reg_ann.mean()),
                               ga=float(d.glob_ann.mean()), n=len(d))
    return out


def dT_of(wp, p):
    return {k: wp[(p, k)]["an"] * wp[(p, k)]["rs"] / wp[(p, k)]["ra"] for k in ("near", "far")}


def dT_mid(wp):
    """The main run's construction: both factors averaged over the pathways first."""
    out = {}
    for k in ("near", "far"):
        an, rs, ra = (np.mean([wp[(p, k)][f] for p in PATHS]) for f in ("an", "rs", "ra"))
        out[k] = an * rs / ra
    return out


def ceiling_10():
    t = open(os.path.join(OUT, "10_saturating_lag.txt"), encoding="utf-8").read().split("\n")
    t = t[next(i for i, x in enumerate(t) if "CoaR vs article" in x) + 1:]      # the century table only
    out = {}
    for line in t:
        for nm in CAPPED:
            if line.startswith(f"  {nm}, ceiling A") and line.rstrip().endswith("%"):
                out[nm] = float(line.split()[-3])
    assert len(out) == 3, out
    return out


def main():
    t0 = time.time()
    region = sys.argv[1]
    assert region in ("pilot", "se_australia", "mediterranean")
    say(__doc__.split("\n")[0])
    I = C.inputs(region)
    lat, lon, groups = I["lat"], I["lon"], I["groups"]
    key = C.FLOOR if region == "pilot" else "no floor"
    rb, ro = I["base"][key], I["base_o"]
    rows, W = m30.panel(region, CONV)
    g, g0 = m30.trend_per_decade(region, CONV, lat, lon)
    z30 = np.load(os.path.join(OUT, "30b_century_region.npz"))
    cap = np.load(os.path.join(OUT, "10_landfire_rates.npz"))["allfire"] if region == "pilot" else None
    say(f"{region}: {len(lat):,} cells; base rate {key}; convention {CONV}; K = 4000, seed 131, exact event test")
    say("checks")

    wp = warming_paths(region, lat, lon)
    mid = dT_mid(wp)
    d1 = max(abs(mid[k] / I["w"][k] - 1) for k in ("near", "far"))
    ok1 = d1 < 1e-6
    say(f"  (1) main-run warming from the per-pathway pieces: max relative difference {d1:.1e} -> {'PASS' if ok1 else 'FAIL'}")
    other = {p: m30.multipliers(lat, lon, groups, "drought", p)[0] for p in PATHS}
    d2o = max(float(np.max(np.abs(np.sqrt(other["ssp245"][i] * other["ssp585"][i]) / I[("on", "of")[i]] - 1)))
              for i in (0, 1))
    s30 = m30.SIGMA[region]
    d2s = max(abs(SIG_FIRE["ssp370"][region] - s30[0]), abs(np.mean([SIG_OTHER[p][region] for p in PATHS]) - s30[1]))
    ok2 = d2o < 1e-12 and d2s < 1e-12
    say(f"  (2) sigma table vs 30b's SIGMA |difference| {d2s:.1e}; geometric mean of the pathways' other-disturbance "
        f"multipliers vs 30b's: max relative difference {d2o:.1e} -> {'PASS' if ok2 else 'FAIL'}")

    shift = {"interannual": lambda d: {"treg": d}, "detrended": lambda d: {"treg": d},
             "trend-implied": lambda d: {"treg": d, "trend": d / g}, "space-for-time": lambda d: {"tclim": d}}
    te = {sp: m30.terms_r(region, CONV, sp, "ev_fire")[0] for sp in ("mediated", "medtrend")}
    ts = {sp: m30.terms_r(region, CONV, sp, "sev_fire")[0] for sp in ("mediated", "medtrend")}
    r0 = {nm: b34.replay(te[SPEC[nm]], ts[SPEC[nm]], rows, W, lambda tau: {}) for nm in CASES}

    def mults(dT):
        out = {}
        for nm in CASES:
            out[nm] = tuple(b34.replay(te[SPEC[nm]], ts[SPEC[nm]], rows, W, lambda tau, a=shift[nm](dT[k]): a) / r0[nm]
                            for k in ("near", "far"))
        if cap is not None:
            for nm in CAPPED:
                b = np.log(np.maximum(out[nm][1], 1e-9)) / dT["far"]
                out[nm + ", ceiling A"] = tuple(m10.sat(rb, b, dT[k], cap) / rb for k in ("near", "far"))
        return out

    M = {"main": mults(I["w"])}
    d3 = max(float(np.max(np.abs(np.vstack(M["main"][nm]) / z30[f"mult|{region}|{CONV}_{nm}"] - 1))) for nm in CASES)
    ok3 = d3 < 1e-12
    say(f"  (3) replay at the main warming vs 30b's multipliers: max relative difference {d3:.1e} -> {'PASS' if ok3 else 'FAIL'}")
    for p in PATHS:
        M[p] = mults(dT_of(wp, p))
    names = list(M["main"])

    fire585 = m30.multipliers(lat, lon, groups, "fire", "ssp585")[0]
    sf370, sf585 = SIG_FIRE["ssp370"][region], SIG_FIRE["ssp585"][region]
    PASSES = [("main", I, None, [("process", (I["fn"], I["ff"]))]),
              ("SSP2-4.5", dict(I, on=other["ssp245"][0], of=other["ssp245"][1]), (sf370, SIG_OTHER["ssp245"][region]), []),
              ("SSP5-8.5 (a)", dict(I, on=other["ssp585"][0], of=other["ssp585"][1]), (sf370, SIG_OTHER["ssp585"][region]), []),
              ("SSP5-8.5 (b)", dict(I, on=other["ssp585"][0], of=other["ssp585"][1]), (sf585, SIG_OTHER["ssp585"][region]),
               [("process", tuple(fire585))])]
    src = {"main": "main", "SSP2-4.5": "ssp245", "SSP5-8.5 (a)": "ssp585", "SSP5-8.5 (b)": "ssp585"}
    L = {}
    for ps, Ip, sig, extra in PASSES:
        say(f"  engine pass {ps}: sigma {Ip['sig'] if sig is None else sig} ({time.time() - t0:.0f} s)")
        cases = [(rb, ro, *mm) for _, mm in extra] + [(rb, ro, *M[src[ps]][nm]) for nm in names]
        labs = [nm for nm, _ in extra] + names
        res, _ = C.engine_many(Ip, cases, sig=sig, exact=True, log=lambda s: print(s, flush=True))
        for nm, r in zip(labs, res):
            L[(ps, nm)] = r
    p_ok = np.array_equal(L[("main", "process")][0], z30[f"Lc|{region}|{key}|-|process"])
    nd = {nm: int(np.sum(L[("main", nm)][0] != z30[f"Lc|{region}|{key}|{CONV}|{nm}"])) for nm in CASES}
    ok4 = p_ok and not any(nd.values())
    msg = f"  (4) main pass vs 30b: process identical {p_ok}; realizations that differ " + \
          ", ".join(f"{nm} {n}" for nm, n in nd.items()) + " of 4000"
    if cap is not None:
        c10 = ceiling_10()
        dc = max(abs(C.coar(L[("main", nm + ", ceiling A")][0]) - c10[nm]) for nm in CAPPED)
        ok4 = ok4 and dc <= 5e-5
        msg += f"; ceiling A vs 10_saturating_lag max |difference| {dc:.1e} (printed to 4 decimals)"
    say(msg + f" -> {'PASS' if ok4 else 'FAIL'}")
    ok = ok1 and ok2 and ok3 and ok4

    say("")
    say("warming (K, relative to 2001-2022): global annual mean of the Atlas models | the cells' annual mean | the "
        "cells' fire season")
    for p in PATHS:
        dT = dT_of(wp, p)
        say(f"  {p}: " + "; ".join(f"{dec} {wp[(p, k)]['ga']:.2f} | {wp[(p, k)]['an']:.2f} | {dT[k]:.2f} "
                                    f"({wp[(p, k)]['n']} models)" for k, dec in (("near", "2030s"), ("far", "2080s"))))
    say(f"  main (mean of the two): 2030s {I['w']['near']:.2f}, 2080s {I['w']['far']:.2f} (fire season)")
    say("2080s cell-median fire multiplier: " + "; ".join(
        f"{nm} " + " / ".join(f"{float(np.median(M[s][nm][1])):.2f}" for s in ("ssp245", "main", "ssp585"))
        for nm in names) + "  (SSP2-4.5 / main / SSP5-8.5)")
    say(f"2080s cell-median other-disturbance multiplier: SSP2-4.5 {np.median(other['ssp245'][1]):.2f}, main "
        f"{np.median(I['of']):.2f}, SSP5-8.5 {np.median(other['ssp585'][1]):.2f}; process fire: SSP3-7.0 "
        f"{np.median(I['ff']):.2f}, SSP5-8.5 {np.median(fire585[1]):.2f}")

    rng = np.random.default_rng(1340)
    idx = rng.integers(0, 4000, (500, 4000))
    say("")
    say(f"Century CoaR95 (share of contracted cooling), uniform afforestation, 100 yr; {region}, {CONV}; change vs main "
        "in %, with its bootstrap s.e. (same resamples for both)")
    head = f"  {'response':28s} {'main':>7s}"
    for ps, *_ in PASSES[1:]:
        head += f" | {ps:>22s}"
    say(head)
    store = {}
    for nm in (["process"] + names):
        x0 = L[("main", nm)][0]
        line = f"  {nm:28s} {C.coar(x0):7.4f}"
        store[f"main|{nm}"] = x0
        for ps, *_ in PASSES[1:]:
            if (ps, nm) not in L:
                line += f" | {'--':>22s}"
                continue
            x = L[(ps, nm)][0]
            store[f"{ps}|{nm}"] = x
            d = 100 * (C.coar(x) / C.coar(x0) - 1)
            se = float(np.std([100 * (np.quantile(x[i], cc.BETA) / np.quantile(x0[i], cc.BETA) - 1) for i in idx], ddof=1))
            line += f" | {C.coar(x):7.4f} {d:+6.1f}% ({se:.1f})"
        say(line)
    say("")
    say("  P(rev) and E[L] (main / SSP2-4.5 / SSP5-8.5 (a) / SSP5-8.5 (b)):")
    for nm in (["process"] + names):
        say(f"  {nm:28s} " + "  ".join(f"{L[(ps, nm)][1]:.3f} {L[(ps, nm)][0].mean():.4f}" if (ps, nm) in L else "--"
                                       for ps, *_ in PASSES))
    say("")
    say("checks: " + ("PASS" if ok else "FAIL -- do not use"))
    say(f"run time {time.time() - t0:.0f} s")
    np.savez_compressed(os.path.join(OUT, f"45_pathways_{region}.npz"), **store)
    open(os.path.join(OUT, f"45_pathways_{region}.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
