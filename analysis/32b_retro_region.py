"""32b - Retrospective buffer test for every region: the design of 09's part A (and 08a, CDR script 111) on each
region's own record, both temperature conventions.

Test years Y = 2011-2022; each year predicted from fits through Y-1 (32a rolling refits); uniform portfolio over the
region's cells; annual regional loss = mean over cells of fire + other loss (% of canopy); K = 10,000 draws; the
region's t copula (29; the pilot: 130/131), not refitted each year (as the article).
Methods (09:88-139, unchanged except where noted):
  lognormal          of the regional series before Y; proportional 1.18 x mean (08a)
  cox binary t       the article's Cox model (28b), plug-in rate, binary loss, t copula, NO floor (the regional
                     counterpart of the article's model; the article's own 08a variant uses the LANDFIRE floor and a
                     Gaussian copula and exists for the pilot only)
  m1 <conv>          M1 mediated, replay of the training years, near-term ISIMIP ramp, marked (partial) losses
  common <conv>      m1 with each replay year moved to Y's climate by the regional fire-season trend fitted 1981..Y-1
  trend <conv>       M1 medtrend, year trend extrapolated to Y, treg replayed unshifted
No post hoc holdout outside the pilot: GFC 2023-2025 at the fire/other split exists only for the pilot's four tiles
(CDR script 141); the pilot's holdout results are in 09.
Interface check (pilot, cur): with the article's draws (seed 909, the article's copula) the 95% buffers of m1, common
and trend by year reproduce 09's (out/09_warming_hazard.npz Q_*_marked_t, first 12 years) within 1%.

Usage: python -E -P 32b_retro_region.py [regions...]
Output: out/32b_retro_region.txt, out/32b_retro_region.npz
"""
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import stdtr
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


m30 = load("m30b", os.path.join(HERE, "30b_century_region.py"))
m09, m08, m05, cc = m30.m09, m30.m08, m30.m05, m30.cc
r28 = load("r28a", os.path.join(HERE, "28a_cox_region_prepare.py"))
OUT = cc.OUT
REGIONS = ("pilot", "se_australia", "mediterranean")
TEST = list(range(2011, 2023))
K, BETA, ALPHAS = 10000, 0.95, m08.ALPHAS
TOL_Q = 0.01
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def terms_any(path, resp):
    fx = pd.read_csv(path + "_fixed.csv").set_index("name")
    u = pd.read_csv(path + "_u.csv").sort_values("cell").u.values
    ye = pd.read_csv(path + "_year.csv").set_index("year").y if os.path.exists(path + "_year.csv") else pd.Series(dtype=float)
    beta = {v: fx.loc[v, "mean"] for v in fx.index if v in m05.STATIC + m05.WEATHER + ["trend"]}
    shape = fx.loc["Precision-parameter for the Gamma observations", "mean"] if resp.startswith("sev") else np.nan
    return (fx.loc["b0", "mean"], u, beta, ye), float(shape)


def m1_path(region, conv, spec, resp, last):
    return os.path.join(OUT, f"m1r_{region}_{conv}_{resp}_{spec}" + ("" if last == 2022 else f"_{last}"))


def cox_path(region, resp, last):
    return os.path.join(OUT, f"coxr_{region}_{resp}_{last}_60_clim")


def hz_cox(region, rows, last):
    """Plug-in rate (08a hazards 'cox_paper'): anomalies 0, year effect averaged."""
    out = {}
    for k in ("fire", "other"):
        te, _ = terms_any(cox_path(region, f"ev_{k}", last), f"ev_{k}")
        ts, shape = terms_any(cox_path(region, f"sev_{k}", last), f"sev_{k}")
        Z = rows.copy()
        for v in m05.WEATHER:
            Z[v] = 0.0
        p = m05.inla_eval(te, Z, m05.cll, "avg")
        r = p * m05.inla_eval(ts, Z, np.exp, "avg")
        out[k] = dict(p=p, s=r / p, r=r, shape=shape)
    return out


def hz_m1(region, conv, spec, rows, W, last, add):
    """09 replay() for both mechanisms with the 32a fits."""
    out = {}
    ci = rows.cell.values - 1
    for k in ("fire", "other"):
        te, _ = terms_any(m1_path(region, conv, spec, f"ev_{k}", last), f"ev_{k}")
        ts, shape = terms_any(m1_path(region, conv, spec, f"sev_{k}", last), f"sev_{k}")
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
        p, r = P / len(taus), R / len(taus)
        out[k] = dict(p=p, s=r / p, r=r, shape=shape)
    return out


def regional_temperature(region, conv, lat, lon):
    """Years and the regional fire-season anomaly series (30b trend_per_decade's construction)."""
    sb = np.load(m30.r26.SB)
    months, w = list(sb[f"{region}_months"]), sb[f"{region}_w"]
    Tm = m30.r26.monthly_at(m30.r26.ERA5[region], lat, lon)
    js = [0] if conv == "cur" else [j for j, wj in zip(m30.r26.JS, w) if wj > 0]
    ok = lambda G: all(k in Tm for j in js for k in m30.r26.season_months(months, G, j))
    Gs = np.array([G for G in range(1981, 2023) if ok(G)])
    if conv == "cur":
        T = np.array([np.mean([Tm[k] for k in m30.r26.season_months(months, int(G), 0)], 0) for G in Gs])
    else:
        T = m30.r26.temperature(Tm, months, w, Gs)["lag"]
    return Gs, m30.r26.terms(T, Gs)["treg"]


def region_test(region, md, m90, m131):
    t0 = time.time()
    lat0, lon0, F, O, _ = r28.cells(region)
    if region == "pilot":
        lat, lon, groups = md.c["lat"], md.c["lon"], md.c["state"]
        assert np.allclose(lat, lat0) and np.allclose(lon, lon0)
    else:
        lat, lon, groups = lat0, lon0, np.zeros(len(lat0), int)
    M = len(lat)
    reg = {Y: 100 * float((F + O)[Y - 2001].mean()) for Y in range(2001, 2023)}
    nu, par = m30.dependence(region, m131)
    D = m90.m88.gc_dist(lat, lon)
    Lt = np.linalg.cholesky(m131.corr_matrix(D, par) + 1e-9 * np.eye(M))
    (fn, _), _ = m30.multipliers(lat, lon, groups, "fire", "ssp370")
    panels = {c: m30.panel(region, c) for c in ("cur", "lag")}
    temps = {c: regional_temperature(region, c, lat, lon) for c in ("cur", "lag")}
    names = ["lognormal", "cox binary t"] + [f"{m} {c}" for c in ("cur", "lag") for m in ("m1", "common", "trend")] \
        + ["proportional 1.18"]
    res = {n: dict(Q=[], P=[], C=[]) for n in names}
    means = []
    rng = np.random.default_rng(909)
    for Y in TEST:
        last = Y - 1
        y = reg[Y]
        mf = 1 + (fn - 1) * max(Y + 0.5 - 2011, 0) / (2035 - 2011)
        tdraw = lambda: stdtr(nu, (Lt @ rng.standard_normal((M, K))).T / np.sqrt(rng.chisquare(nu, K) / nu)[:, None])
        Uf, Uo = tdraw(), tdraw()
        HZ = {"cox binary t": (hz_cox(region, panels["cur"][0], last), "bin", mf)}
        for c in ("cur", "lag"):
            rows, W = panels[c]
            Gs, tr = temps[c]
            k1 = (Gs >= 1981) & (Gs <= Y - 1)
            g = np.polyfit(Gs[k1], tr[k1], 1)[0]
            HZ[f"m1 {c}"] = (hz_m1(region, c, "mediated", rows, W, last, lambda tau: {}), "marked", mf)
            HZ[f"common {c}"] = (hz_m1(region, c, "mediated", rows, W, last,
                                       lambda tau, g=g: {"treg": g * (Y - tau), "treg1": g * (Y - tau)}), "marked", 1.0)
            HZ[f"trend {c}"] = (hz_m1(region, c, "medtrend", rows, W, last, lambda tau: {"trend": (Y - tau) / 10}),
                                "marked", 1.0)
        mrow = []
        for n, (hz, sem, ramp) in HZ.items():
            mrow.append(100 * float(np.mean(hz["fire"]["r"] * ramp + hz["other"]["r"])))
            x = m08.regional_draws(hz, sem, None, Uf, Uo, None, ramp)
            res[n]["Q"].append([np.quantile(x, BETA)] + [np.quantile(x, a) for a in ALPHAS])
            res[n]["P"].append(float(np.mean(x <= y)))
            res[n]["C"].append(m08.crps(x, y))
        means.append(mrow)
        h = np.log([reg[t] for t in range(2001, Y)])
        mu, sd = h.mean(), h.std(ddof=1)
        res["lognormal"]["Q"].append([np.exp(mu + sd * norm.ppf(a)) for a in (BETA,) + ALPHAS])
        res["lognormal"]["P"].append(float(norm.cdf((np.log(y) - mu) / sd)))
        res["lognormal"]["C"].append(m08.crps(np.exp(mu + sd * rng.standard_normal(K)), y))
        pr = 1.18 * np.exp(h).mean()
        res["proportional 1.18"]["Q"].append([pr] * (1 + len(ALPHAS)))
        res["proportional 1.18"]["P"].append(float(y <= pr))
        res["proportional 1.18"]["C"].append(abs(pr - y))
        print(region, Y, f"loss {y:.2f}", {k: round(v["Q"][-1][0], 2) for k, v in res.items()},
              f"{time.time() - t0:.0f} s", flush=True)
    ys = np.array([reg[Y] for Y in TEST])
    say("=" * 110)
    say(f"{region}: {M:,} cells; regional annual loss (% of canopy) 2001-2010 mean "
        f"{np.mean([reg[t] for t in range(2001, 2011)]):.2f}, test 2011-2022 mean {ys.mean():.2f}, max {ys.max():.2f} "
        f"({TEST[int(np.argmax(ys))]}); t copula nu {nu:g}")
    hz_names = [n for n in names if n not in ("lognormal", "proportional 1.18")]
    say("  predicted mean regional loss by year (m1 with the near-term ISIMIP ramp; common, trend without):")
    say("  year  observed " + " ".join(f"{n:>12s}" for n in hz_names))
    for k, Y in enumerate(TEST):
        say(f"  {Y}  {ys[k]:8.2f} " + " ".join(f"{v:12.2f}" for v in means[k]))
    say("")
    say(f"  {'method':22s} {'cover':>7s} {'QS':>7s} {'skill':>7s} {'Q/loss':>6s} {'CRPS':>7s} {'skill':>7s} | "
        "exceedances at alpha = " + ", ".join(f"{a:.3f}" for a in ALPHAS) + " (expected, P(>= observed)) | PIT")
    q95 = np.asarray(res["lognormal"]["Q"])[:, 0]
    bq = np.mean(((ys < q95).astype(float) - BETA) * (q95 - ys))
    bc = np.mean(res["lognormal"]["C"])
    for n in names:
        r = res[n]
        m08.summary(n, ys, np.asarray(r["Q"]), np.asarray(r["P"]), np.asarray(r["C"]), bq, bc, LOG)
        print(LOG[-1], flush=True)
    say(f"  run time {time.time() - t0:.0f} s")
    return res, ys


def check_pilot(res):
    z = np.load(os.path.join(OUT, "09_warming_hazard.npz"))
    worst = 0.0
    for m in ("m1", "common", "trend"):
        a = np.asarray(res[f"{m} cur"]["Q"])[:, 0]
        b = z[f"Q_{m}_marked_t"][:len(TEST), 0]
        worst = max(worst, float(np.max(np.abs(a / b - 1))))
    ok = worst < TOL_Q
    say(f"interface check (pilot cur vs 09 part A, 95% buffers by year): max relative difference {worst:.1e} -> "
        f"{'PASS' if ok else 'FAIL'}")
    return ok


def main():
    t0 = time.time()
    md, m90, m131 = cc.pilot()
    say(__doc__.split("\n")[0])
    regions = tuple(sys.argv[1:]) or REGIONS
    ok, store = True, {}
    for region in regions:
        res, ys = region_test(region, md, m90, m131)
        store[f"{region}|loss"] = ys
        for n, r in res.items():
            for k in ("Q", "P", "C"):
                store[f"{region}|{n}|{k}"] = np.asarray(r[k])
        if region == "pilot":
            ok = check_pilot(res) and ok
    if "pilot" in regions:
        say("\ninterface check: " + ("PASS" if ok else "FAIL -- do not use"))
    else:
        say("\ninterface check: not run (it needs the pilot in the run)")
    say(f"total run time {time.time() - t0:.0f} s")
    tag = "" if regions == REGIONS else "_" + "_".join(regions)
    np.savez_compressed(os.path.join(OUT, f"32b_retro_region{tag}.npz"), **store)
    with open(os.path.join(OUT, f"32b_retro_region{tag}.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
