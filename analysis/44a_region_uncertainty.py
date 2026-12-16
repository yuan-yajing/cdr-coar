"""44a - Estimation uncertainty of the century CoaR in south-east Australia and the Mediterranean: 34b's method (plan M5) on the two other fire regions, convention lag (the article's). Nothing existing is edited.

Method (34b's). S = 200 joint posterior draws of the region's four fire fits (34a_posterior_samples.R, unchanged,
run for the region: ev_fire / sev_fire x mediated / medtrend, lag, seed 134) give S fire-multiplier fields per
response through the replay of 34b (= 30b's replay_r); each draw is one case of the century engine
(34_common.engine_many, seed 131, K = 4000) on the same random numbers, so the spread of CoaR95 over the draws is
the estimation uncertainty with the Monte Carlo error held common. Responses: 30b's four, without a bound (the
regions have no fire-regime bound); base rates: the region's Cox model (28c); other disturbance: process
multipliers; dependence, sigma and warming: 30b's.
Not in the spread: the base rate (Cox), the dependence model, sigma, and the choice among the responses.
Checks (they can fail). The checks on the draws are those that 34b2 found to be the right ones after 34b's
all-parameter checks failed on the pilot (an off draw set of the severity intercept, which cancels from every
multiplier); they are fixed here before the regions' draws were made:
  (a) cancellation: severity b0, fwic, smc, the field u and a common shift of the year effects leave the four
      responses' multipliers unchanged (relative 1e-12)
  (b) on the parameters that reach the multipliers (every frequency fixed effect; severity tclim, treg, tloc,
      trend): 34a's posterior means within 0.05 posterior sd of 30a's, sample means within 4 MC se of 34a's posterior
      means, sample sd within 20% of the posterior sd
  (c) year effects (severity relative to their mean over the years): sample means within 4 MC se
  (3) the replay at 30a's means reproduces 30b's multipliers (relative 1e-12)
  (4) the reference cases reproduce 30b's losses: the process case exactly (exact event test), the response cases
      with the fast event test (34_common), counting the realizations that differ
  34b's all-parameter version of (b) is reported as well, not used as a check.
Usage: python -E -P 44a_region_uncertainty.py <region> [S]
Output: out/44a_region_uncertainty_<region>.txt, .npz
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
b34 = __import__("importlib").import_module("34b_coar_uncertainty")
C, m30, cc = b34.C, b34.m30, b34.cc
OUT, POST = b34.OUT, b34.POST
CASES, SPEC = b34.CASES, b34.SPEC
CONV, NOFLOOR, BATCH = "lag", "no floor", b34.BATCH
CANCEL = ("b0", "fwic", "smc")
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def tag(region, resp, spec):
    return os.path.join(POST, f"m1p_{region}_{CONV}_{resp}_{spec}")


def samples(region, spec, resp, S):
    """34b.samples() for a region."""
    t = tag(region, resp, spec)
    F = pd.read_csv(t + "_sfixed.csv").iloc[:S]
    Y = pd.read_csv(t + "_syear.csv").iloc[:S]
    U = pd.read_csv(t + "_su.csv").iloc[:S]
    U = U[sorted(U.columns, key=int)].values
    yrs = [int(c) for c in Y.columns]
    keep = [v for v in F.columns if v in b34.m05.STATIC + b34.m05.WEATHER + ["trend"]]
    return [(float(F.b0.iloc[s]), U[s], {v: float(F[v].iloc[s]) for v in keep}, pd.Series(Y.iloc[s].values, index=yrs))
            for s in range(len(F))], F


def check_draws(region, I, rows, W, g, S):
    """Checks (a)-(c) (34b2's) and 34b's all-parameter version of (b), reported only."""
    w = I["w"]
    rng = np.random.default_rng(1341)
    shift = {"interannual": {"treg": 1}, "detrended": {"treg": 1}, "trend-implied": {"treg": 1, "trend": 1 / g},
             "space-for-time": {"tclim": 1}}
    dmax = 0.0
    for spec in ("mediated", "medtrend"):
        te = m30.terms_r(region, CONV, spec, "ev_fire")[0]
        b0, u, beta, ye = m30.terms_r(region, CONV, spec, "sev_fire")[0]
        beta2 = {v: beta[v] + (0.1 if v in CANCEL else 0.0) for v in beta}
        ts2 = (b0 + 0.1, u + 0.1 * rng.standard_normal(len(u)), beta2, ye + 0.1)
        for nm in [c for c in CASES if SPEC[c] == spec]:
            for k in ("near", "far"):
                a = {v: f * w[k] for v, f in shift[nm].items()}
                m1 = b34.replay(te, (b0, u, beta, ye), rows, W, lambda t, a=a: a) / \
                    b34.replay(te, (b0, u, beta, ye), rows, W, lambda t: {})
                m2 = b34.replay(te, ts2, rows, W, lambda t, a=a: a) / b34.replay(te, ts2, rows, W, lambda t: {})
                dmax = max(dmax, float(np.max(np.abs(m2 / m1 - 1))))
    ok_a = dmax < 1e-12
    say(f"  (a) severity b0, fwic, smc, u, common year shift -> multipliers, max relative change {dmax:.1e} -> "
        f"{'PASS' if ok_a else 'FAIL'}")
    ok_b, ok_c = True, True
    w1, w2, w3, a1, a2 = (0.0, ""), (0.0, ""), (0.0, ""), (0.0, ""), (0.0, "")
    for spec in ("mediated", "medtrend"):
        for resp in ("ev_fire", "sev_fire"):
            t = tag(region, resp, spec)
            a = pd.read_csv(t + "_fixed.csv").set_index("name")
            b = pd.read_csv(os.path.join(OUT, f"m1r_{region}_{CONV}_{resp}_{spec}_fixed.csv")).set_index("name")
            F = samples(region, spec, resp, S)[1]
            sev = resp.startswith("sev")
            for v in F.columns:
                z1 = abs(a.loc[v, "mean"] - b.loc[v, "mean"]) / b.loc[v, "sd"]
                mc = abs(F[v].mean() - a.loc[v, "mean"]) / (a.loc[v, "sd"] / np.sqrt(len(F)))
                sr = abs(F[v].std(ddof=1) / a.loc[v, "sd"] - 1)
                lab = f"{spec} {resp} {v}"
                a1 = max(a1, (z1, lab))
                a2 = max(a2, (max(mc / b34.TOL_MC, sr / b34.TOL_SDR), f"{lab}: {mc:.1f} MC se, sd ratio {1 + sr:.2f}"))
                if sev and v in CANCEL:
                    continue
                w1 = max(w1, (z1, lab))
                w2 = max(w2, (max(mc / b34.TOL_MC, sr / b34.TOL_SDR), f"{lab}: {mc:.1f} MC se, sd ratio {1 + sr:.2f}"))
                ok_b &= z1 <= b34.TOL_SD and mc <= b34.TOL_MC and sr <= b34.TOL_SDR
            Yd = pd.read_csv(t + "_syear.csv").iloc[:S]
            yrs = sorted(int(c) for c in Yd.columns)
            Y = Yd[[str(c) for c in yrs]].values
            y0 = pd.read_csv(t + "_year.csv").set_index("year").y.loc[yrs].values
            if sev:
                Y, y0 = Y - Y.mean(1, keepdims=True), y0 - y0.mean()
            z = np.abs(Y.mean(0) - y0) / (Y.std(0, ddof=1) / np.sqrt(len(Y)))
            j = int(np.argmax(z))
            w3 = max(w3, (float(z[j]), f"{spec} {resp} year {yrs[j]}: {z[j]:.1f} MC se"))
            ok_c &= bool(np.all(z <= b34.TOL_MC))
    say(f"  (b) parameters that reach the multipliers: 34a vs 30a worst {w1[1]} {w1[0]:.3f} posterior sd; draws worst "
        f"{w2[1]} -> {'PASS' if ok_b else 'FAIL'}")
    say(f"  (c) year effects: worst {w3[1]} -> {'PASS' if ok_c else 'FAIL'}")
    say(f"  reported (34b's all-parameter version): 34a vs 30a worst {a1[1]} {a1[0]:.3f} posterior sd; draws worst {a2[1]}")
    return ok_a and ok_b and ok_c


def main():
    t0 = time.time()
    region = sys.argv[1]
    S = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    assert region in ("se_australia", "mediterranean")
    say(__doc__.split("\n")[0])
    say(f"{region}; convention {CONV}; S = {S} posterior draws; K = 4000, seed 131 (30b's engine)")
    I = C.inputs(region)
    lat, lon = I["lat"], I["lon"]
    rows, W = m30.panel(region, CONV)
    g, g0 = m30.trend_per_decade(region, CONV, lat, lon)
    w = I["w"]
    dT = {"near": w["near"], "far": w["far"]}
    shift = {"interannual": lambda d: {"treg": d}, "detrended": lambda d: {"treg": d},
             "trend-implied": lambda d: {"treg": d, "trend": d / g}, "space-for-time": lambda d: {"tclim": d}}
    rb, ro = I["base"][NOFLOOR], I["base_o"]
    z30 = np.load(os.path.join(OUT, "30b_century_region.npz"))
    say(f"warming 2030s {dT['near']:.2f} K, 2080s {dT['far']:.2f} K; observed fire-season trend {g0}-2022 {g:.4f} K/decade")
    say("checks")
    ok = check_draws(region, I, rows, W, g, S)

    def mults(te, ts):
        out = {}
        for nm in CASES:
            e, s_ = te[SPEC[nm]], ts[SPEC[nm]]
            r0 = b34.replay(e, s_, rows, W, lambda tau: {})
            out[nm] = tuple(b34.replay(e, s_, rows, W, lambda tau, a=shift[nm](dT[k]): a) / r0 for k in ("near", "far"))
        return out

    ref_t = {(sp, r): m30.terms_r(region, CONV, sp, r)[0] for sp in ("mediated", "medtrend") for r in ("ev_fire", "sev_fire")}
    ref = mults({sp: ref_t[(sp, "ev_fire")] for sp in ("mediated", "medtrend")},
                {sp: ref_t[(sp, "sev_fire")] for sp in ("mediated", "medtrend")})
    d3 = max(float(np.max(np.abs(np.vstack(ref[nm]) / z30[f"mult|{region}|{CONV}_{nm}"] - 1))) for nm in CASES)
    ok3 = d3 < 1e-12
    say(f"  (3) replay at 30a's means vs 30b's multipliers: max relative difference {d3:.1e} -> {'PASS' if ok3 else 'FAIL'}")
    names = list(CASES)
    sm = {(sp, r): samples(region, sp, r, S)[0] for sp in ("mediated", "medtrend") for r in ("ev_fire", "sev_fire")}
    S = min(len(v) for v in sm.values())
    t1 = time.time()
    M = []
    for s in range(S):
        M.append(mults({sp: sm[(sp, "ev_fire")][s] for sp in ("mediated", "medtrend")},
                       {sp: sm[(sp, "sev_fire")][s] for sp in ("mediated", "medtrend")}))
        if s % 50 == 0:
            print(f"  multipliers of draw {s} ({time.time() - t1:.0f} s)", flush=True)
    cases = [(rb, ro, I["fn"], I["ff"])] + [(rb, ro, *ref[nm]) for nm in names]
    labels = [("ref", "process")] + [("ref", nm) for nm in names]
    for s in range(S):
        cases += [(rb, ro, *M[s][nm]) for nm in names]
        labels += [(s, nm) for nm in names]
    res = []
    for b0 in range(0, len(cases), BATCH):
        say(f"  engine batch {b0 // BATCH + 1} of {-(-len(cases) // BATCH)} ({time.time() - t0:.0f} s)")
        part = cases[b0:b0 + BATCH]
        if b0 == 0:
            r_ex, _ = C.engine_many(I, part[:1], exact=True)
            r_fast, _ = C.engine_many(I, part, exact=False, log=lambda s: print(s, flush=True))
            res += r_ex + r_fast[1:]
        else:
            res += C.engine_many(I, part, exact=False, log=lambda s: print(s, flush=True))[0]
    L = {lab: r for lab, r in zip(labels, res)}
    p_ok = np.array_equal(L[("ref", "process")][0], z30[f"Lc|{region}|{NOFLOOR}|-|process"])
    nd = {nm: int(np.sum(L[("ref", nm)][0] != z30[f"Lc|{region}|{NOFLOOR}|{CONV}|{nm}"])) for nm in CASES}
    dq = max(abs(C.coar(L[("ref", nm)][0]) / C.coar(z30[f"Lc|{region}|{NOFLOOR}|{CONV}|{nm}"]) - 1) for nm in CASES)
    ok4 = p_ok and dq < 1e-6
    say(f"  (4) reference vs 30b: process identical {p_ok}; response cases, realizations that differ "
        + ", ".join(f"{nm} {n}" for nm, n in nd.items()) + f" of 4000; max relative CoaR95 difference {dq:.1e} -> "
        + ("PASS" if ok4 else "FAIL"))
    ok = ok and ok3 and ok4
    rng = np.random.default_rng(1340)
    idx = rng.integers(0, 4000, (500, 4000))
    say("")
    say(f"Century CoaR95 (share of contracted cooling), uniform afforestation, SSP3-7.0, no bound; {region}, {CONV}")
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
        q = b34.q
        say(f"  {nm:28s} {C.coar(x0):19.4f} {se:6.4f} | {'':24s}  {q(v, .5):7.4f} {q(v, .05):7.4f} {q(v, .95):7.4f} "
            f"{q(v, .025):7.4f} {q(v, .975):7.4f} | {q(mf, .05):.2f}-{q(mf, .95):.2f} (ref {np.median(ref[nm][1]):.2f})")
    say("")
    say("  expected loss E[L] and CoES95 over the draws (median, 5-95%):")
    for nm in names:
        r = store[nm]
        q = b34.q
        say(f"  {nm:28s} E[L] {q(r['el'], .5):.4f} [{q(r['el'], .05):.4f}, {q(r['el'], .95):.4f}]   "
            f"CoES95 {q(r['coes'], .5):.4f} [{q(r['coes'], .05):.4f}, {q(r['coes'], .95):.4f}]")
    say("")
    say("checks: " + ("PASS" if ok else "FAIL -- do not use"))
    say(f"run time {time.time() - t0:.0f} s")
    np.savez_compressed(os.path.join(OUT, f"44a_region_uncertainty_{region}.npz"),
                        **{f"{nm}|{k}": np.asarray(v) for nm, r in store.items() for k, v in r.items()})
    open(os.path.join(OUT, f"44a_region_uncertainty_{region}.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
