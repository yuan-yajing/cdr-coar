"""30b - Century CoaR for every region: the century part of 09_warming_hazard.py on each region's own inputs.

09's construction (09:159-239), unchanged: SSP3-7.0, uniform afforestation, 100 years, main engine of CDR script 131
(year-by-year t copula, K = 4000, seed 131), reversal = first event of fire or other disturbance, loss = cooling
lost by the reversal year (CDR script 90 forest_cooling). Fire multipliers at 2035 and 2085:
  process        ISIMIP3b fire multipliers (CDR 86) at the cells
  interannual    M1 mediated, treg + dT          detrended      M1 medtrend, treg + dT (trend held)
  trend-implied  M1 medtrend, treg + dT, trend + dT / g          space-for-time M1 mediated, tclim + dT
with r(dT) / r(0) from the replay of the 2022 fits over 2001-2022 (09 replay) and dT the region's fire-season
warming: annual-mean warming of cmip6_deltas.nc at the cells (mean of SSP2-4.5 and SSP5-8.5) times the region's
fire-season / annual ratio of 26g by decade (the pilot: 15b's, which 26g reproduces). g = trend of the region's
fire-season temperature 1981-2022 (or from the first year the ERA5 file covers for that convention).
Other disturbance: process multipliers (CMIP6 drought, CDR 87, geometric mean of SSP2-4.5 and SSP5-8.5), as 09.

Region-specific inputs (all fixed before any century result was seen):
  base rate      28c Cox_clim (no floor) everywhere; the pilot also with the article's LANDFIRE floor (09's base)
  M1 fits        30a mediated / medtrend, conventions cur and lag (lag for fire only is the open decision; both run)
  dependence     29's t copula (best nu of the profile); the pilot: 130's (the article's)
  sigma          the shared climate-response scale of 131: the article uses the continental values of CDR 86/87
                 for North America (fire 0.31, other 0.44 = mean of SSP2-4.5 0.43 and SSP5-8.5 0.45, SSP3-7.0 far).
                 Same rule: south-east Australia = Oceania (fire 0.19; other (0.24 + 0.27) / 2), Mediterranean =
                 Europe (fire 0.53; other (0.31 + 0.36) / 2) (MSD-data out/summary_86.txt, summary_87.txt).
  missing multipliers  filled with the median of the group: states for the pilot (CDR 88), the region otherwise
  ceiling        none outside the US (two candidates checked and rejected); the pilot's LANDFIRE
                 ceilings are in 10 and not repeated here
Interface checks (pilot, convention cur, LANDFIRE floor): (1) the process case reproduces 09's Lc_process exactly
(same inputs and draws); (2) 30a's pilot cur mediated fire fits (the only fits used here) equal 04c's
m1_<resp>_mediated within 0.05 posterior sd; (3) the temperature cases reproduce 09's CoaR95 within 1%; (4) dT and g
equal 09's.
History of check (2), stated because its tolerance was changed after a run: it was 0.01 posterior sd on all four
responses. Run 1 failed at 9.1e-2 sd (sev_other, "Precision for year"). Refitting 04c's own data with 30a
(identical input, identical mesh; out/rerun_check/pilotart) gave deviations from 04c of up to 2.4e-2 sd on fixed
effects and 7.6e-2 sd on hyperparameters, so 0.01 sd is below INLA's run-to-run reproducibility here; and sev_other
is not used by this script. The tolerance is 0.05 sd on the two fire fits since run 2; the deciding check is (3).

Usage: python -E -P 30b_century_region.py [regions...]   (a subset writes out/30b_century_region_<regions>.*)
Output: out/30b_century_region.txt, out/30b_century_region.npz
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


m09 = load("m09", os.path.join(HERE, "09_warming_hazard.py"))
m05, cc, m08 = m09.m05, m09.cc, m09.m08
r26 = load("r26b", os.path.join(HERE, "26b_region_prepare.py"))
OUT, WU = cc.OUT, m05.WU
REGIONS = ("pilot", "se_australia", "mediterranean")
SIGMA = {"pilot": (0.31, 0.44), "se_australia": (0.19, (0.24 + 0.27) / 2), "mediterranean": (0.53, (0.31 + 0.36) / 2)}
CASES = ("interannual", "detrended", "trend-implied", "space-for-time")
SPEC = {"interannual": "mediated", "detrended": "medtrend", "trend-implied": "medtrend", "space-for-time": "mediated"}
TOL_SD, TOL_COAR = 0.05, 0.01
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def terms_r(region, conv, spec, resp):
    """09 terms() for the 30a fits."""
    t = os.path.join(OUT, f"m1r_{region}_{conv}_{resp}_{spec}")
    fx = pd.read_csv(t + "_fixed.csv").set_index("name")
    u = pd.read_csv(t + "_u.csv").sort_values("cell").u.values
    ye = pd.read_csv(t + "_year.csv").set_index("year").y
    beta = {v: fx.loc[v, "mean"] for v in fx.index if v in m05.STATIC + m05.WEATHER + ["trend"]}
    return (fx.loc["b0", "mean"], u, beta, ye), fx


def replay_r(region, conv, spec, k, rows, W, add, last=2022):
    """09 replay() (09:66-85) for the 30a fits: mean over tau = 2001..last of p and p*s with tau's weather."""
    te, _ = terms_r(region, conv, spec, f"ev_{k}")
    ts, _ = terms_r(region, conv, spec, f"sev_{k}")
    ci = rows.cell.values - 1
    Z = rows.copy()
    P, R = 0.0, 0.0
    taus = range(2001, last + 1)
    for tau in taus:
        for v in m05.WEATHER:
            Z[v] = W[v][ci, tau - 2001]
        Z["trend"] = (tau - 2011.5) / 10
        Z["tclim"] = rows["tclim"].values
        for v, a in add(tau).items():
            Z[v] = Z[v] + a
        p = m05.inla_eval(te, Z, m05.cll, tau)
        P, R = P + p, R + p * m05.inla_eval(ts, Z, np.exp, tau)
    return R / len(taus)


def panel(region, conv):
    """Rows of 2022 (static covariates) and weather arrays (cell, year) for one region and convention."""
    d = pd.read_csv(os.path.join(OUT, f"r_{region}.csv"), float_precision="round_trip")
    for v in ("treg", "treg1", "tloc", "tclim"):
        d[v] = d[f"{v}_{conv}"]
    if region != "pilot":
        cx = pd.read_csv(os.path.join(OUT, f"cox_{region}.csv"), float_precision="round_trip")
        n0 = len(d)
        d = d.merge(cx[["cell", "year", "fwic", "smc", "fwi", "sm"]], on=["cell", "year"])
        assert len(d) == n0
    W = {v: d.pivot(index="cell", columns="year", values=v).sort_index().values for v in m05.WEATHER}
    return d[d.year == 2022].sort_values("cell").reset_index(drop=True), W


def warming(region, lat, lon):
    """Fire-season warming of the 2030s and 2080s (cc.pilot_warming with the region's 26g ratio)."""
    import xarray as xr
    x = xr.open_dataset(os.path.join(cc.AN, "out", "wu", "cmip6_deltas.nc")).dT_mean.mean("scen")
    pts = x.sel(lat=xr.DataArray(lat), lon=xr.DataArray(lon), method="nearest")
    g = json.load(open(os.path.join(OUT, "26g_season_ratio_region.json"), encoding="utf-8"))[region]
    an = {"near": float(pts.sel(decade=2030).mean()), "far": float(pts.sel(decade=2080).mean())}
    return {"near": an["near"] * g["2030s"]["season_over_annual"], "far": an["far"] * g["2080s"]["season_over_annual"],
            "near_annual": an["near"], "far_annual": an["far"]}


def trend_per_decade(region, conv, lat, lon):
    """Observed trend (K/decade) of the region's fire-season temperature, 1981-2022 or from the first year the
    ERA5 file covers for the convention (08a regional_treg for the pilot: Jun-Sep 1981-2022)."""
    sb = np.load(r26.SB)
    months, w = list(sb[f"{region}_months"]), sb[f"{region}_w"]
    Tm = r26.monthly_at(r26.ERA5[region], lat, lon)
    js = [0] if conv == "cur" else [j for j, wj in zip(r26.JS, w) if wj > 0]
    ok = lambda G: all(k in Tm for j in js for k in r26.season_months(months, G, j))
    Gs = np.array([G for G in range(1981, 2023) if ok(G)])
    assert Gs[-1] == 2022 and np.all(np.diff(Gs) == 1)
    if conv == "cur":        # 26b temperature() computes both conventions, which fails before the lag's first year
        T = np.array([np.mean([Tm[k] for k in r26.season_months(months, int(G), 0)], 0) for G in Gs])
    else:
        T = r26.temperature(Tm, months, w, Gs)["lag"]
    reg = r26.terms(T, Gs)["treg"]
    return 10 * np.polyfit(Gs, reg, 1)[0], int(Gs[0])


def multipliers(lat, lon, groups, kind, scen):
    """CDR 88 multipliers() with an arbitrary grouping for the fill of missing values."""
    if kind == "fire":
        z = np.load(os.path.join(WU, "isimip_fire_multiplier.npz"))
        i = np.clip(np.rint((89.75 - lat) / 0.5).astype(int), 0, 359)
        j = np.clip(np.rint((lon + 179.75) / 0.5).astype(int), 0, 719)
    else:
        z = np.load(os.path.join(WU, "drought_disturbance_multiplier.npz"))
        i = np.clip(np.rint((lat + 89.5) / 1.0).astype(int), 0, 179)
        j = np.clip(np.rint((lon + 179.5) / 1.0).astype(int), 0, 359)
    out, filled = [], 0.0
    for per in ("near", "far"):
        v = z[f"{scen}_{per}_median"][i, j].astype("float64")
        filled = max(filled, float(np.mean(~np.isfinite(v))))
        for k in np.unique(groups):
            mk = groups == k
            v[mk & ~np.isfinite(v)] = np.nanmedian(v[mk])
        out.append(v)
    return out, filled


def mult_other(lat, lon, groups):
    """CDR 90 mult_other() for SSP3-7.0: geometric mean of SSP2-4.5 and SSP5-8.5."""
    (a, fa), (b, fb) = (multipliers(lat, lon, groups, "drought", s) for s in ("ssp245", "ssp585"))
    return [np.sqrt(x * y) for x, y in zip(a, b)], max(fa, fb)


def dependence(region, m131):
    if region == "pilot":
        f = m131.fitted()
        return f["nu"], f["t"]
    z = np.load(os.path.join(OUT, f"29_tail_{region}.npz"))
    kb = int(np.argmax(z["logcl"]))
    m130 = sys.modules.get("m130") or load("m130", os.path.join(cc.AN, "130_tail_dependence.py"))
    par = dict(zip(("a1", "l1", "a2", "l2"), m130.rho_of(z["theta"][kb], np.array([1.0]))[1]))
    return float(z["nus"][kb]), par


def engine_r(lat, lon, dl, binf, sig, nu, par, on, of, cases, m90, m131, Kc=4000, seed=131):
    """09 engine() (09:159-188) with the region's cells, dependence and sigma as arguments."""
    H, M = len(dl), len(lat)
    D = m90.m88.gc_dist(lat, lon)
    Lc = np.linalg.cholesky(m131.corr_matrix(D, par) + 1e-9 * np.eye(M))
    dH = []
    for rf, ro, a, b in cases:
        Hf, Ho = m90.path(rf, a, b)[0], m90.path(ro, on, of)[0]
        dH.append([np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0) for Hc in (Hf, Ho)])
    rng = np.random.default_rng(seed)
    mult = [np.exp(s * rng.standard_normal(Kc) - s * s / 2) for s in sig]
    alive = [np.ones((Kc, M), bool) for _ in cases]
    T = [np.full((Kc, M), H, np.int16) for _ in cases]
    from scipy.special import stdtr
    for t in range(H):
        for j in (0, 1):
            Z = (Lc @ rng.standard_normal((M, Kc))).T
            E = -np.log(stdtr(nu, Z / np.sqrt(rng.chisquare(nu, Kc) / nu)[:, None]))
            for c in range(len(cases)):
                ev = alive[c] & (E < mult[j][:, None] * dH[c][j][t][None, :])
                T[c][ev] = t
                alive[c] &= ~ev
    out = []
    for c in range(len(cases)):
        hit = T[c] < H
        out.append((np.where(hit, dl[np.minimum(T[c], H - 1)], 0).mean(1) / binf, float(hit.mean())))
    return out


def check_fits():
    """(2) 30a pilot cur mediated vs 04c m1_<resp>_mediated, in posterior-sd units."""
    worst, where = 0.0, ""
    for resp in ("ev_fire", "sev_fire"):
        a = pd.read_csv(os.path.join(OUT, f"m1r_pilot_cur_{resp}_mediated_fixed.csv")).set_index("name")["mean"]
        b = pd.read_csv(os.path.join(OUT, f"m1_{resp}_mediated_fixed.csv")).set_index("name")
        for nm in a.index:
            if nm in ("mlik", "n") or nm not in b.index:
                continue
            z = abs(a[nm] - b.loc[nm, "mean"]) / ((b.loc[nm, "q975"] - b.loc[nm, "q025"]) / 3.92)
            if z > worst:
                worst, where = z, f"{resp} {nm}"
    ok = worst < TOL_SD
    say(f"  (2) 30a pilot cur mediated fire fits vs 04c: max |difference| {worst:.1e} posterior sd ({where}) -> {'PASS' if ok else 'FAIL'}")
    return ok


def region_run(region, md, m90, m131):
    t0 = time.time()
    say("=" * 110)
    if region == "pilot":
        lat, lon, groups = md.c["lat"], md.c["lon"], md.c["state"]
        hz = np.load(os.path.join(WU, "cox_hazard.npz"))
        bases = {"LANDFIRE floor (article)": hz["Cox_floor_fire"], "no floor": hz["Cox_clim_fire"]}
        base_o = hz["Cox_clim_other"]
        (fn, ff), fill_f = multipliers(lat, lon, groups, "fire", "ssp370")
        (on, of), fill_o = mult_other(lat, lon, groups)
        a_fn, a_ff = m90.m88.multipliers(md.c, "fire", "ssp370")
        a_on, a_of = m90.mult_other(md.c, "ssp370")
        same = all(np.array_equal(x, y) for x, y in ((fn, a_fn), (ff, a_ff), (on, a_on), (of, a_of)))
        say(f"pilot: multipliers equal CDR 88/90's: {same}")
        assert same
    else:
        cl = pd.read_csv(os.path.join(OUT, f"cox_{region}_cells.csv"), float_precision="round_trip")
        lat, lon, groups = cl.lat.values, cl.lon.values, np.zeros(len(cl), int)
        h = np.load(os.path.join(OUT, "28c_cox_hazard_region.npz"))
        assert np.allclose(h[f"{region}_lat"], lat)
        bases = {"no floor": h[f"{region}_fire"]}
        base_o = h[f"{region}_other"]
        (fn, ff), fill_f = multipliers(lat, lon, groups, "fire", "ssp370")
        (on, of), fill_o = mult_other(lat, lon, groups)
    nu, par = dependence(region, m131)
    sig = SIGMA[region]
    w = warming(region, lat, lon)
    say(f"{region}: {len(lat):,} cells; fire-season warming 2030s {w['near']:.2f} K, 2080s {w['far']:.2f} K (annual "
        f"{w['near_annual']:.2f}, {w['far_annual']:.2f}); t copula nu {nu:g}, a1 {par['a1']:.3f} l1 {par['l1']:.1f} km, "
        f"a2 {par['a2']:.3f} l2 {par['l2']:.1f} km; sigma fire {sig[0]:.3f}, other {sig[1]:.3f}; multipliers filled "
        f"with the {'state' if region == 'pilot' else 'regional'} median: fire {fill_f:.1%}, other {fill_o:.1%} of cells")
    cases, labels, mults, gs = [], [], {}, {}
    for bn, rf in bases.items():
        cases.append((rf, base_o, fn, ff))
        labels.append((bn, "-", "process"))
    say(f"  {'conv':4s} {'temperature response':22s} {'near med':>8s} {'far med':>8s} {'far p10':>8s} {'far p90':>8s} {'per K (far)':>11s}")
    say(f"  {'-':4s} {'process':22s} {np.median(fn):8.2f} {np.median(ff):8.2f} {np.quantile(ff, .1):8.2f} "
        f"{np.quantile(ff, .9):8.2f} {np.log(np.median(ff)) / w['far']:11.3f}")
    for conv in ("cur", "lag"):
        rows, W = panel(region, conv)
        g, g0 = trend_per_decade(region, conv, lat, lon)
        gs[conv] = g
        shift = {"interannual": lambda dT: {"treg": dT}, "detrended": lambda dT: {"treg": dT},
                 "trend-implied": lambda dT: {"treg": dT, "trend": dT / g},
                 "space-for-time": lambda dT: {"tclim": dT}}
        say(f"  {conv}: observed fire-season trend {g0}-2022 {g:.3f} K/decade")
        for nm in CASES:
            r0 = replay_r(region, conv, SPEC[nm], "fire", rows, W, lambda tau: {})
            mn = replay_r(region, conv, SPEC[nm], "fire", rows, W, lambda tau, s=shift[nm](w["near"]): s) / r0
            mf = replay_r(region, conv, SPEC[nm], "fire", rows, W, lambda tau, s=shift[nm](w["far"]): s) / r0
            mults[f"{conv}_{nm}"] = np.vstack([mn, mf])
            say(f"  {conv:4s} {nm:22s} {np.median(mn):8.2f} {np.median(mf):8.2f} {np.quantile(mf, .1):8.2f} "
                f"{np.quantile(mf, .9):8.2f} {np.log(np.median(mf)) / w['far']:11.3f}")
            for bn, rf in bases.items():
                cases.append((rf, base_o, mn, mf))
                labels.append((bn, conv, nm))
    res = engine_r(lat, lon, md.dl, md.binf, sig, nu, par, on, of, cases, m90, m131)
    say("")
    say(f"  {'base rate':26s} {'conv':4s} {'temperature response':22s} {'P(rev)':>7s} {'E[L]':>7s} {'CoaR95':>7s} "
        f"{'CoES95':>7s} {'CoaR vs process':>15s}")
    ref = {bn: np.quantile(r[0], cc.BETA) for (bn, _, nm), r in zip(labels, res) if nm == "process"}
    for (bn, conv, nm), (Lc, p) in zip(labels, res):
        q = np.quantile(Lc, cc.BETA)
        say(f"  {bn:26s} {conv:4s} {nm:22s} {p:7.3f} {Lc.mean():7.4f} {q:7.4f} {cc.cvar(Lc):7.4f} "
            f"{100 * (q / ref[bn] - 1):+14.1f}%")
    say(f"  run time {time.time() - t0:.0f} s")
    return dict(labels=labels, res=res, mults=mults, w=w, lat=lat, lon=lon, g=gs)


def check_pilot(out):
    """(1), (3), (4) against 09_warming_hazard.npz / .txt."""
    z = np.load(os.path.join(OUT, "09_warming_hazard.npz"))
    get = {(bn, conv, nm): r[0] for (bn, conv, nm), r in zip(out["labels"], out["res"])}
    art = "LANDFIRE floor (article)"
    e1 = float(np.max(np.abs(get[(art, "-", "process")] - z["Lc_process"])))
    ok1 = e1 == 0.0
    say(f"  (1) process case vs 09 Lc_process: max |difference| {e1:.1e} -> {'PASS' if ok1 else 'FAIL'}")
    worst = 0.0
    for nm in CASES:
        a, b = np.quantile(get[(art, "cur", nm)], cc.BETA), np.quantile(z[f"Lc_{nm}"], cc.BETA)
        worst = max(worst, abs(a / b - 1))
        say(f"      {nm:16s} CoaR95 {a:.4f} vs 09 {b:.4f}")
    ok3 = worst < TOL_COAR
    say(f"  (3) temperature cases (cur, floor) vs 09: max relative CoaR95 difference {worst:.1e} -> {'PASS' if ok3 else 'FAIL'}")
    w9 = cc.pilot_warming(dict(lat=out["lat"], lon=out["lon"]))
    e4 = max(abs(w9["near"] - out["w"]["near"]), abs(w9["far"] - out["w"]["far"]))
    ty, treg_all = m08.regional_treg()
    k1 = (ty >= 1981) & (ty <= 2022)
    g9 = 10 * np.polyfit(ty[k1], treg_all[k1], 1)[0]
    eg = abs(g9 - out["g"]["cur"])
    ok4 = e4 < 1e-9 and eg < 1e-6
    say(f"  (4) warming vs cc.pilot_warming: max |difference| {e4:.1e} K; trend vs 09's {g9:.4f} K/decade: "
        f"|difference| {eg:.1e} -> {'PASS' if ok4 else 'FAIL'}")
    return ok1 and ok3 and ok4


def main():
    t0 = time.time()
    md, m90, m131 = cc.pilot()
    say(__doc__.split("\n")[0])
    say("interface checks:")
    ok = check_fits()
    store, outs = {}, {}
    regions = tuple(sys.argv[1:]) or REGIONS
    tag = "" if regions == REGIONS else "_" + "_".join(regions)
    for region in regions:
        outs[region] = o = region_run(region, md, m90, m131)
        for (bn, conv, nm), (Lc, p) in zip(o["labels"], o["res"]):
            store[f"Lc|{region}|{bn}|{conv}|{nm}"] = Lc
        for k, v in o["mults"].items():
            store[f"mult|{region}|{k}"] = v
        if region == "pilot":
            say("interface checks (pilot):")
            ok = check_pilot(o) and ok
    say("\ninterface checks: " + ("PASS" if ok else "FAIL -- do not use"))
    say(f"total run time {time.time() - t0:.0f} s")
    np.savez_compressed(os.path.join(OUT, f"30b_century_region{tag}.npz"), **store)
    with open(os.path.join(OUT, f"30b_century_region{tag}.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
