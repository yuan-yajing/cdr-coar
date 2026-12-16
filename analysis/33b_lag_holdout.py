"""33b - Retrospective buffer test of the pilot under both temperature conventions, with the 2023-2025 post hoc
holdout that 32b leaves out (lag trial of the article's chain, 33_lag_chain.py).

The design is 32b's region_test for the pilot, unchanged except for three points that 09's part A also has:
  years      2011-2022 (test) and 2023-2025 (post hoc holdout), in one loop with one generator (seed 909), so the
             draws of every year are 09's
  fits       through min(Y - 1, 2022): the rolling refits end with 2022 (32a), as in 09
  losses     the regional series of 08a's panel (the locked holdout record, 2001-2025)
Methods: lognormal, cox binary t, m1 / common / trend x cur / lag, proportional 1.18 (32b's).
Checks (they can fail): (1) the panel's regional losses 2001-2022 equal 32b's (r28 cells) within 1e-6 relative; (2) the 2011-2022 95%
buffers of the hazard models (cox, m1, common, trend) equal 32b's pilot run exactly (same fits, same draws), those of
the lognormal and the proportional rule, which are computed from the loss series of check (1), within 1e-6; (3) the 2023-2025 95%
buffers of m1 / common / trend cur reproduce 09's Q_*_marked_t within 1% (32b's tolerance).
History of check (1), stated because its tolerance was changed after a run: it was 1e-9 absolute. Run 1 failed at
1.7e-8 (percent of canopy). Checked after the run: 08a's holdout record is float32, the r28 cells are float64
(rebuilt from CDR 113); per cell they differ by at most 1.5e-7 relative, 1.3 float32 spacings, and casting the
r28 cells to float32 does not make them identical (why the stored rounding differs was not traced). The
difference is at the float32 storage precision, and 1e-9 is below it. The tolerance is 1e-6 relative (about 8 float32
spacings) since run 2. Run 1 also read 32b's npz under the wrong name
(the pilot run is out/32b_retro_region_pilot.npz).
History of check (2): it was 1e-9 relative on every method. Run 2 failed at 2.4e-9; by method the hazard models
differ by exactly 0 and only the lognormal (2.4e-9) and the proportional rule (1.5e-9) differ, because they are
built from the regional loss series, which differs from 32b's at float32 precision (check 1). Since run 3 the
hazard models must be identical and the two series-based rules are held to check (1)'s 1e-6.
Usage: python -E -P 33b_lag_holdout.py
Output: out/33b_lag_holdout.txt, .npz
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
m30, m08, m05, cc, r28 = m32.m30, m32.m08, m32.m05, m32.cc, m32.r28
OUT, K, BETA, ALPHAS = m32.OUT, m32.K, m32.BETA, m32.ALPHAS
TEST, HOLD = m32.TEST, list(m08.HOLD)
YEARS = TEST + HOLD
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def run():
    t0 = time.time()
    md, m90, m131 = cc.pilot()
    region = "pilot"
    lat0, lon0, F, O, _ = r28.cells(region)
    lat, lon, groups = md.c["lat"], md.c["lon"], md.c["state"]
    assert np.allclose(lat, lat0) and np.allclose(lon, lon0)
    M = len(lat)
    _, reg, _, _, _ = m08.panel()
    reg32 = {Y: 100 * float((F + O)[Y - 2001].mean()) for Y in range(2001, 2023)}
    dev = max(abs(reg[Y] / reg32[Y] - 1) for Y in reg32)
    ok1 = dev < 1e-6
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
        print(Y, f"loss {y:.2f}", {k: round(v["Q"][-1][0], 2) for k, v in res.items()}, f"{time.time() - t0:.0f} s",
              flush=True)
    return res, np.array([reg[Y] for Y in YEARS]), means, names, (ok1, dev), t0


def main():
    res, ys, means, names, (ok1, dev), t0 = run()
    say(__doc__.split("\n")[0])
    say("")
    say(f"check (1): regional losses 2001-2022 of 08a's panel vs 32b's cells: max relative difference {dev:.1e} -> "
        f"{'PASS' if ok1 else 'FAIL'}")
    z32 = np.load(os.path.join(OUT, "32b_retro_region_pilot.npz"))
    nT = len(TEST)
    rel = lambda n: float(np.max(np.abs(np.asarray(res[n]["Q"])[:nT] / z32[f"pilot|{n}|Q"] - 1)))
    series = ("lognormal", "proportional 1.18")
    d2m = max(rel(n) for n in names if n not in series)
    d2s = max(rel(n) for n in series)
    ok2 = d2m == 0.0 and d2s < 1e-6
    say(f"check (2): 2011-2022 buffers (all four levels) vs 32b's pilot run: hazard models max relative difference "
        f"{d2m:.1e} (must be 0), lognormal and proportional {d2s:.1e} (< 1e-6) -> {'PASS' if ok2 else 'FAIL'}")
    z9 = np.load(os.path.join(OUT, "09_warming_hazard.npz"))
    d3 = max(float(np.max(np.abs(np.asarray(res[f"{m} cur"]["Q"])[nT:, 0] / z9[f"Q_{m}_marked_t"][nT:, 0] - 1)))
             for m in ("m1", "common", "trend"))
    ok3 = d3 < m32.TOL_Q
    say(f"check (3): 2023-2025 95% buffers of m1 / common / trend cur vs 09's: max relative difference {d3:.1e} -> "
        f"{'PASS' if ok3 else 'FAIL'}")
    hz_names = [n for n in names if n not in ("lognormal", "proportional 1.18")]
    say("")
    say("  predicted mean regional loss by year (m1 with the near-term ISIMIP ramp; common, trend without):")
    say("  year  observed " + " ".join(f"{n:>12s}" for n in hz_names))
    for k, Y in enumerate(YEARS):
        say(f"  {Y}  {ys[k]:8.2f} " + " ".join(f"{v:12.2f}" for v in means[k]))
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
    np.savez_compressed(os.path.join(OUT, "33b_lag_holdout.npz"), years=np.array(YEARS), loss=ys,
                        **{f"{n}|{k}": np.asarray(r[k]) for n, r in res.items() for k in ("Q", "P", "C")})
    with open(os.path.join(OUT, "33b_lag_holdout.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
