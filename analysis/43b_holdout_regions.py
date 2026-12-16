"""43b - Retrospective buffer test of south-east Australia and the Mediterranean with the 2023-2025 post hoc holdout
that 32b leaves out: 33b's design for the pilot, run on the two other fire regions.

The design is 32b's region_test, unchanged except for the three points by which 33b extends it for the pilot:
  years      2011-2022 (test) and 2023-2025 (post hoc holdout), in one loop with one generator (seed 909), so the
             draws of 2011-2022 are 32b's
  fits       through min(Y - 1, 2022): the rolling refits end with 2022 (32a); 2023-2025 use the fits through 2022
  losses     2001-2022 the record of the fits (26b's cells, GFC v1.10, 32b's series); 2023-2025 the v1.13 record of
             43a at the same cells (rule fixed in 43a before its data were read)
The history of the lognormal and of the proportional rule for 2024 and 2025 includes the observed holdout years, as
in 33b. The regional temperature series of 32b ends with 2022, so the warming trend of 'common' is fitted on
1981-2022 for all three holdout years, as in 33b. The near-term ISIMIP ramp of m1 continues to 2035 as in 32b.
Methods: lognormal, cox binary t, m1 / common / trend x cur / lag, proportional 1.18 (32b's).
Checks (they can fail): (1) 43a's checks passed and its cells are 26b's cells in the same order; (2) the regional
losses 2011-2022 equal 32b's stored series exactly; (3) the 2011-2022 buffers (all four levels), PIT values and CRPS
of every method equal 32b's run of the region exactly (same fits, same series, same draws).
Usage: python -E -P 43b_holdout_regions.py [se_australia] [mediterranean]
Output: out/43b_holdout_<region>.txt, .npz
"""
import importlib.util
import os
import sys
import time

import numpy as np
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


m32 = load("m32b", os.path.join(HERE, "32b_retro_region.py"))
m30, m08, cc, r28 = m32.m30, m32.m08, m32.cc, m32.r28
OUT, K, BETA, ALPHAS = m32.OUT, m32.K, m32.BETA, m32.ALPHAS
TEST, HOLD = m32.TEST, [2023, 2024, 2025]
YEARS = TEST + HOLD
REGIONS = ("se_australia", "mediterranean")
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def record(region):
    """Regional annual loss (% of canopy) 2001-2025 and check (1)."""
    lat, lon, F, O, _ = r28.cells(region)
    z = np.load(os.path.join(OUT, f"43a_holdout_{region}.npz"))
    with open(os.path.join(OUT, "43a_holdout_gfc.txt"), encoding="utf-8") as fh:
        passed = fh.read().rstrip().split("\n")[-2].strip() == "checks: PASS"
    same = np.array_equal(z["lat"], lat) and np.array_equal(z["lon"], lon)
    assert list(z["years"]) == list(range(2001, 2026))
    reg = {Y: 100 * float((F + O)[Y - 2001].mean()) for Y in range(2001, 2023)}
    reg.update({Y: 100 * float((z["fire"] + z["other"])[Y - 2001].mean()) for Y in HOLD})
    return lat, lon, reg, passed and same


def run(region, md, m90, m131):
    t0 = time.time()
    lat, lon, reg, ok1 = record(region)
    groups = np.zeros(len(lat), int)
    M = len(lat)
    nu, par = m30.dependence(region, m131)
    D = m90.m88.gc_dist(lat, lon)
    Lt = np.linalg.cholesky(m131.corr_matrix(D, par) + 1e-9 * np.eye(M))
    (fn, _), _ = m30.multipliers(lat, lon, groups, "fire", "ssp370")
    panels = {c: m30.panel(region, c) for c in ("cur", "lag")}
    temps = {c: m32.regional_temperature(region, c, lat, lon) for c in ("cur", "lag")}
    names = ["lognormal", "cox binary t"] + [f"{m} {c}" for c in ("cur", "lag") for m in ("m1", "common", "trend")] \
        + ["proportional 1.18"]
    res = {n: dict(Q=[], P=[], C=[]) for n in names}
    means = []
    rng = np.random.default_rng(909)
    for Y in YEARS:
        last = min(Y - 1, 2022)
        y = reg[Y]
        mf = 1 + (fn - 1) * max(Y + 0.5 - 2011, 0) / (2035 - 2011)
        tdraw = lambda: stdtr(nu, (Lt @ rng.standard_normal((M, K))).T / np.sqrt(rng.chisquare(nu, K) / nu)[:, None])
        Uf, Uo = tdraw(), tdraw()
        HZ = {"cox binary t": (m32.hz_cox(region, panels["cur"][0], last), "bin", mf)}
        for c in ("cur", "lag"):
            rows, W = panels[c]
            Gs, tr = temps[c]
            k1 = (Gs >= 1981) & (Gs <= Y - 1)
            g = np.polyfit(Gs[k1], tr[k1], 1)[0]
            HZ[f"m1 {c}"] = (m32.hz_m1(region, c, "mediated", rows, W, last, lambda tau: {}), "marked", mf)
            HZ[f"common {c}"] = (m32.hz_m1(region, c, "mediated", rows, W, last,
                                           lambda tau, g=g, Y=Y: {"treg": g * (Y - tau), "treg1": g * (Y - tau)}),
                                 "marked", 1.0)
            HZ[f"trend {c}"] = (m32.hz_m1(region, c, "medtrend", rows, W, last,
                                          lambda tau, Y=Y: {"trend": (Y - tau) / 10}), "marked", 1.0)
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
    return res, np.array([reg[Y] for Y in YEARS]), means, names, ok1, nu, M, t0


def report(region, res, ys, means, names, ok1, nu, M, t0):
    nT = len(TEST)
    say("=" * 110)
    say(f"{region}: {M:,} cells; t copula nu {nu:g}; regional annual loss (% of canopy) test 2011-2022 mean "
        f"{ys[:nT].mean():.2f}, max {ys[:nT].max():.2f}; holdout 2023-2025 " + ", ".join(f"{v:.2f}" for v in ys[nT:]))
    say(f"check (1): 43a's checks passed and its cells are 26b's in the same order -> {'PASS' if ok1 else 'FAIL'}")
    z = np.load(os.path.join(OUT, f"32b_retro_region_{region}.npz"))
    ok2 = np.array_equal(ys[:nT], z[f"{region}|loss"])
    say(f"check (2): regional losses 2011-2022 vs 32b's series: identical {ok2} -> {'PASS' if ok2 else 'FAIL'}")
    d3 = max(float(np.max(np.abs(np.asarray(res[n][k])[:nT] - z[f"{region}|{n}|{k}"]))) for n in names
             for k in ("Q", "P", "C"))
    ok3 = d3 == 0.0
    say(f"check (3): 2011-2022 buffers, PIT and CRPS of every method vs 32b's run: max absolute difference {d3:.1e} "
        f"(must be 0) -> {'PASS' if ok3 else 'FAIL'}")
    hz_names = [n for n in names if n not in ("lognormal", "proportional 1.18")]
    say("")
    say("  predicted mean regional loss by year (m1 with the near-term ISIMIP ramp; common, trend without):")
    say("  year  observed " + " ".join(f"{n:>12s}" for n in hz_names))
    for k, Y in enumerate(YEARS):
        say(f"  {Y}  {ys[k]:8.2f} " + " ".join(f"{v:12.2f}" for v in means[k]))
    say("")
    say("  95% buffers in the holdout years (% of canopy): " + "; ".join(
        f"{Y} " + ", ".join(f"{n} {res[n]['Q'][nT + k][0]:.2f}" for n in names) for k, Y in enumerate(HOLD)))
    hdr = (f"  {'method':22s} {'cover':>7s} {'QS':>7s} {'skill':>7s} {'Q/loss':>6s} {'CRPS':>7s} {'skill':>7s} | "
           "exceedances at alpha = " + ", ".join(f"{a:.3f}" for a in ALPHAS) + " (expected, P(>= observed)) | PIT")
    for lab, sl in (("test 2011-2022", slice(0, nT)), ("post hoc holdout 2023-2025", slice(nT, None)),
                    ("all 15 years", slice(None))):
        say("")
        say(f"  {lab}; skill against the lognormal")
        say(hdr)
        q95 = np.asarray(res["lognormal"]["Q"])[sl, 0]
        bq = np.mean(((ys[sl] < q95).astype(float) - BETA) * (q95 - ys[sl]))
        bc = np.mean(np.asarray(res["lognormal"]["C"])[sl])
        for n in names:
            r = res[n]
            m08.summary(n, ys[sl], np.asarray(r["Q"])[sl], np.asarray(r["P"])[sl], np.asarray(r["C"])[sl], bq, bc, LOG)
            print(LOG[-1], flush=True)
    ok = ok1 and ok2 and ok3
    say("")
    say("checks: " + ("PASS" if ok else "FAIL -- do not use"))
    say(f"run time {time.time() - t0:.0f} s")
    return ok


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    regions = tuple(sys.argv[1:]) or REGIONS
    md, m90, m131 = cc.pilot()
    for region in regions:
        LOG.clear()
        say(__doc__.split("\n")[0])
        res, ys, means, names, ok1, nu, M, t0 = run(region, md, m90, m131)
        report(region, res, ys, means, names, ok1, nu, M, t0)
        np.savez_compressed(os.path.join(OUT, f"43b_holdout_{region}.npz"), years=np.array(YEARS), loss=ys,
                            **{f"{n}|{k}": np.asarray(r[k]) for n, r in res.items() for k in ("Q", "P", "C")})
        with open(os.path.join(OUT, f"43b_holdout_{region}.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
