"""34b - Estimation uncertainty of the century CoaR (the plan's M5 asks that CoaR and CoES carry a
stated estimation uncertainty in addition to the aleatoric reversal uncertainty).

Question. The article reports the century CoaR95 of uniform afforestation for each reading of the temperature
response (61.6% process, 57.2% space-for-time, 83.1 / 90.4 / 97.1% detrended / interannual / trend-implied; 71.2-78.1%
under ceiling A), each at the posterior means of the fits. How wide is each number once the posterior of the fits
that estimate the response is carried through?
Method. S joint posterior draws of the four pilot fire fits (34a: ev_fire / sev_fire x mediated / medtrend, one
temperature convention per run) give S fire-multiplier fields per response through 09's replay (Methods equation
of m_mk); each draw is one case of 09's engine (34_common.engine_many) on the same random numbers (seed 131, K = 4000),
so the spread of CoaR95 over the draws is the estimation uncertainty with the Monte Carlo error held common.
Responses: 09's four, unbounded, and the three exponential ones under 10's ceiling A (10's sat(), all-fire cap of
out/10_landfire_rates.npz). Base rate: the article's (Cox + LANDFIRE floor); other disturbance: process multipliers;
dependence, sigma, warming, trend: the article's.
Not in the spread: the uncertainty of the base rate (Cox), of the dependence model and of sigma, and the choice among
the responses, which the article reports as a range. Only the posterior of the temperature-response fits.
Checks (they can fail): (1) the 34a refits' posterior means equal 30a's within 0.05 posterior sd (30b's INLA bound);
(2) per fixed effect, the sample mean is within 4 Monte Carlo standard errors of the posterior mean and the sample sd
within 20% of the posterior sd; (3) this script's replay at 30a's means reproduces 30b's multipliers (relative 1e-12);
(4) the reference cases reproduce 30b's losses (floor): the process case exactly (exact event test), the response
cases with the fast event test (34_common), reporting how many realizations differ.
Usage: python -E -P 34b_coar_uncertainty.py cur|lag [S]
Output: out/34b_coar_uncertainty_<conv>.txt, .npz
"""
import os
import sys
import time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


C = load("m34", os.path.join(HERE, "34_common.py"))
m30, m05, cc = C.m30, C.m05, C.cc
m10 = load("m10", os.path.join(HERE, "10_saturating.py"))
OUT, POST = C.OUT, os.path.join(C.OUT, "post")
CASES, SPEC = m30.CASES, m30.SPEC
CAPPED = ("interannual", "detrended", "trend-implied")
BATCH = 360
TOL_SD, TOL_MC, TOL_SDR = 0.05, 4.0, 0.20
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def samples(conv, spec, resp, S):
    t = os.path.join(POST, f"m1p_pilot_{conv}_{resp}_{spec}")
    F = pd.read_csv(t + "_sfixed.csv").iloc[:S]
    Y = pd.read_csv(t + "_syear.csv").iloc[:S]
    U = pd.read_csv(t + "_su.csv").iloc[:S]
    U = U[sorted(U.columns, key=int)].values
    yrs = [int(c) for c in Y.columns]
    keep = [v for v in F.columns if v in m05.STATIC + m05.WEATHER + ["trend"]]
    return [(float(F.b0.iloc[s]), U[s], {v: float(F[v].iloc[s]) for v in keep}, pd.Series(Y.iloc[s].values, index=yrs))
            for s in range(len(F))], F


def replay(te, ts, rows, W, add):
    """09 replay() / 30b replay_r() with the terms passed in (30b reads them from the fit files)."""
    ci = rows.cell.values - 1
    Z = rows.copy()
    R = 0.0
    taus = range(2001, 2023)
    for tau in taus:
        for v in m05.WEATHER:
            Z[v] = W[v][ci, tau - 2001]
        Z["trend"] = (tau - 2011.5) / 10
        Z["tclim"] = rows["tclim"].values
        for v, a in add(tau).items():
            Z[v] = Z[v] + a
        p = m05.inla_eval(te, Z, m05.cll, tau)
        R = R + p * m05.inla_eval(ts, Z, np.exp, tau)
    return R / len(taus)


def checks_fits(conv, S):
    ok1, ok2, w1, w2 = True, True, (0.0, ""), (0.0, "")
    for spec in ("mediated", "medtrend"):
        for resp in ("ev_fire", "sev_fire"):
            a = pd.read_csv(os.path.join(POST, f"m1p_pilot_{conv}_{resp}_{spec}_fixed.csv")).set_index("name")
            b = pd.read_csv(os.path.join(OUT, f"m1r_pilot_{conv}_{resp}_{spec}_fixed.csv")).set_index("name")
            _, F = samples(conv, spec, resp, S)
            for v in F.columns:
                z = abs(a.loc[v, "mean"] - b.loc[v, "mean"]) / b.loc[v, "sd"]
                if z > w1[0]:
                    w1 = (z, f"{spec} {resp} {v}")
                mc = abs(F[v].mean() - a.loc[v, "mean"]) / (a.loc[v, "sd"] / np.sqrt(len(F)))
                sr = abs(F[v].std(ddof=1) / a.loc[v, "sd"] - 1)
                if mc > TOL_MC or sr > TOL_SDR:
                    ok2 = False
                w2 = max(w2, (max(mc / TOL_MC, sr / TOL_SDR), f"{spec} {resp} {v}: mean {mc:.1f} MC se, sd ratio {1 + sr:.2f}"))
            ok1 &= w1[0] <= TOL_SD
    say(f"  (1) 34a refits vs 30a, posterior means: max {w1[0]:.3f} posterior sd ({w1[1]}) -> {'PASS' if ok1 else 'FAIL'}")
    say(f"  (2) samples vs posterior: worst {w2[1]} -> {'PASS' if ok2 else 'FAIL'}")
    return ok1 and ok2


def q(x, a):
    return float(np.quantile(x, a))


def main():
    t0 = time.time()
    conv = sys.argv[1]
    S = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    assert conv in ("cur", "lag")
    say(__doc__.split("\n")[0])
    say(f"convention {conv}; S = {S} posterior draws; K = 4000, seed 131 (09's engine)")
    I = C.inputs("pilot")
    lat, lon = I["lat"], I["lon"]
    rows, W = m30.panel("pilot", conv)
    g, g0 = m30.trend_per_decade("pilot", conv, lat, lon)
    w = I["w"]
    dT = {"near": w["near"], "far": w["far"]}
    shift = {"interannual": lambda d: {"treg": d}, "detrended": lambda d: {"treg": d},
             "trend-implied": lambda d: {"treg": d, "trend": d / g}, "space-for-time": lambda d: {"tclim": d}}
    rb, ro = I["base"][C.FLOOR], I["base_o"]
    cap = np.load(os.path.join(OUT, "10_landfire_rates.npz"))["allfire"]
    z30 = np.load(os.path.join(OUT, "30b_century_region.npz"))
    say(f"warming 2030s {dT['near']:.2f} K, 2080s {dT['far']:.2f} K; observed fire-season trend {g0}-2022 {g:.4f} K/decade")
    say("checks")
    ok = checks_fits(conv, S)

    def mults(te, ts):
        out = {}
        for nm in CASES:
            e, s_ = te[SPEC[nm]], ts[SPEC[nm]]
            r0 = replay(e, s_, rows, W, lambda tau: {})
            out[nm] = tuple(replay(e, s_, rows, W, lambda tau, a=shift[nm](dT[k]): a) / r0 for k in ("near", "far"))
        for nm in CAPPED:
            b = np.log(np.maximum(out[nm][1], 1e-9)) / dT["far"]
            out[nm + ", ceiling A"] = tuple(m10.sat(rb, b, dT[k], cap) / rb for k in ("near", "far"))
        return out

    # reference: 30a's posterior means (the fits behind 30b's pilot numbers)
    ref_t = {(sp, r): m30.terms_r("pilot", conv, sp, r)[0] for sp in ("mediated", "medtrend") for r in ("ev_fire", "sev_fire")}
    ref = mults({sp: ref_t[(sp, "ev_fire")] for sp in ("mediated", "medtrend")},
                {sp: ref_t[(sp, "sev_fire")] for sp in ("mediated", "medtrend")})
    d3 = max(float(np.max(np.abs(np.vstack(ref[nm]) / z30[f"mult|pilot|{conv}_{nm}"] - 1))) for nm in CASES)
    ok3 = d3 < 1e-12
    say(f"  (3) replay at 30a's means vs 30b's multipliers: max relative difference {d3:.1e} -> {'PASS' if ok3 else 'FAIL'}")
    names = list(CASES) + [nm + ", ceiling A" for nm in CAPPED]

    # posterior draws
    sm = {(sp, r): samples(conv, sp, r, S)[0] for sp in ("mediated", "medtrend") for r in ("ev_fire", "sev_fire")}
    S = min(len(v) for v in sm.values())
    t1 = time.time()
    M = []
    for s in range(S):
        M.append(mults({sp: sm[(sp, "ev_fire")][s] for sp in ("mediated", "medtrend")},
                       {sp: sm[(sp, "sev_fire")][s] for sp in ("mediated", "medtrend")}))
        if s % 50 == 0:
            print(f"  multipliers of draw {s} ({time.time() - t1:.0f} s)", flush=True)

    # engine: reference cases first (process + the 7 responses), then the draws, in batches on the same draws
    cases = [(rb, ro, I["fn"], I["ff"])] + [(rb, ro, *ref[nm]) for nm in names]
    labels = [("ref", "process")] + [("ref", nm) for nm in names]
    for s in range(S):
        cases += [(rb, ro, *M[s][nm]) for nm in names]
        labels += [(s, nm) for nm in names]
    res = []
    for b0 in range(0, len(cases), BATCH):
        say(f"  engine batch {b0 // BATCH + 1} of {-(-len(cases) // BATCH)} ({time.time() - t0:.0f} s)")
        exact = b0 == 0
        part = cases[b0:b0 + BATCH]
        if exact:                              # the process case with the exact event test, for check (4)
            r_ex, _ = C.engine_many(I, part[:1], exact=True)
            r_fast, _ = C.engine_many(I, part, exact=False, log=lambda s: print(s, flush=True))
            res += r_ex + r_fast[1:]
        else:
            res += C.engine_many(I, part, exact=False, log=lambda s: print(s, flush=True))[0]
    L = {lab: r for lab, r in zip(labels, res)}
    p_ok = np.array_equal(L[("ref", "process")][0], z30[f"Lc|pilot|{C.FLOOR}|-|process"])
    nd = {nm: int(np.sum(L[("ref", nm)][0] != z30[f"Lc|pilot|{C.FLOOR}|{conv}|{nm}"])) for nm in CASES}
    dq = max(abs(C.coar(L[("ref", nm)][0]) / C.coar(z30[f"Lc|pilot|{C.FLOOR}|{conv}|{nm}"]) - 1) for nm in CASES)
    ok4 = p_ok and dq < 1e-6
    say(f"  (4) reference vs 30b: process identical {p_ok}; response cases, realizations that differ "
        + ", ".join(f"{nm} {n}" for nm, n in nd.items()) + f" of 4000; max relative CoaR95 difference {dq:.1e} -> "
        + ("PASS" if ok4 else "FAIL"))
    ok = ok and ok3 and ok4

    # Monte Carlo error of the reference CoaR95 (bootstrap of the realizations), for scale
    rng = np.random.default_rng(1340)
    idx = rng.integers(0, 4000, (500, 4000))
    say("")
    say(f"Century CoaR95 (share of contracted cooling), uniform afforestation, SSP3-7.0, LANDFIRE floor; {conv}")
    say(f"  {'response':28s} {'posterior mean fits':>19s} {'MC se':>6s} | {'over the posterior draws':>24s}: "
        f"{'median':>7s} {'5%':>7s} {'95%':>7s} {'2.5%':>7s} {'97.5%':>7s} | 2080s multiplier (cell median) 5-95%")
    store = {}
    for nm in ["process"] + names:
        x0 = L[("ref", nm)][0]
        se = float(np.std([np.quantile(x0[i], cc.BETA) for i in idx], ddof=1))
        if nm == "process":
            say(f"  {nm:28s} {C.coar(x0):19.4f} {se:6.4f} |")
            continue
        v = np.array([C.coar(L[(s, nm)][0]) for s in range(S)])
        el = np.array([L[(s, nm)][0].mean() for s in range(S)])
        ce = np.array([float(cc.cvar(L[(s, nm)][0])) for s in range(S)])
        mf = np.array([np.median(M[s][nm][1]) for s in range(S)])
        store[nm] = dict(coar=v, el=el, coes=ce, mfar=mf, ref=C.coar(x0), se=se)
        say(f"  {nm:28s} {C.coar(x0):19.4f} {se:6.4f} | {'':24s}  {q(v, .5):7.4f} {q(v, .05):7.4f} {q(v, .95):7.4f} "
            f"{q(v, .025):7.4f} {q(v, .975):7.4f} | {q(mf, .05):.2f}-{q(mf, .95):.2f} (ref {np.median(ref[nm][1]):.2f})")
    say("")
    say("  expected loss E[L] and CoES95 over the draws (median, 5-95%):")
    for nm in names:
        r = store[nm]
        say(f"  {nm:28s} E[L] {q(r['el'], .5):.4f} [{q(r['el'], .05):.4f}, {q(r['el'], .95):.4f}]   "
            f"CoES95 {q(r['coes'], .5):.4f} [{q(r['coes'], .05):.4f}, {q(r['coes'], .95):.4f}]")
    lo = min(q(store[nm]["coar"], .05) for nm in CAPPED)
    hi = max(q(store[nm]["coar"], .95) for nm in CAPPED)
    loA = min(q(store[nm + ", ceiling A"]["coar"], .05) for nm in CAPPED)
    hiA = max(q(store[nm + ", ceiling A"]["coar"], .95) for nm in CAPPED)
    say("")
    say(f"  union of the 5-95% intervals of the three exponential responses: unbounded {lo:.3f}-{hi:.3f}, "
        f"ceiling A {loA:.3f}-{hiA:.3f}")
    say("")
    say("checks: " + ("PASS" if ok else "FAIL -- do not use"))
    say(f"run time {time.time() - t0:.0f} s")
    np.savez_compressed(os.path.join(OUT, f"34b_coar_uncertainty_{conv}.npz"),
                        **{f"{nm}|{k}": np.asarray(v) for nm, r in store.items() for k, v in r.items()})
    open(os.path.join(OUT, f"34b_coar_uncertainty_{conv}.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
