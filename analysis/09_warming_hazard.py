"""09 - Time-varying temperature in the fire hazard (RP(7) M1 and Sec. 8): retrospective buffer test and the century
CoaR when the hazard follows the warming through an estimated temperature response instead of the process-model
multipliers of the article.

Hazard specifications (INLA, cloglog frequency x gamma severity, as M1; ex ante = replay over the training years)
  m1          04c 'mediated' (fwic, smc, fwi, sm, tclim, treg, tloc [, treg1]); replay of the training years as they were
  common      m1 with each replay year moved to the forecast year's climate: treg (treg1) + g (Y - tau), g = linear
              trend of the regional fire-season temperature fitted on 1981..Y-1 (one response to temperature for
              interannual anomalies and for the trend; = 'm1+warming' of 08a)
  trend       09_fit.R 'medtrend' (m1 + linear year trend per decade), the year trend extrapolated to Y and treg
              replayed unshifted: with the trend in the model, treg measures the detrended response and the trend
              term carries the whole trend (warming and other causes); shifting treg as well would count it twice
Retrospective test: as 08a (2011-2022 refitted each year, post hoc holdout 2023-2025; uniform pilot portfolio,
partial losses with severity tied to the latent depth, t copula of script 131; references: the article's framework
and the lognormal of the regional series).
Century CoaR (SSP3-7.0, uniform afforestation, 100 yr, main engine model of script 131, K = 4000, seed 131 as 05):
the article's base rates (Cox + LANDFIRE floor) with the fire multipliers at 2035 and 2085 replaced by
r_i(dT) / r_i(0), r_i(dT) = mean_tau p_i,tau(dT) s_i,tau(dT) from the 2022 fits, dT = pilot-mean warming of
cmip6_deltas.nc (annual mean, mean of SSP2-4.5 and SSP5-8.5, decades 2030 and 2080, baseline 2001-2022); the fire
season warms more than the annual mean, so these multipliers are low-side for a given elasticity.
  process        ISIMIP multipliers (the article)
  interannual    m1: treg + dT
  detrended      medtrend: treg + dT, year trend held at 2011.5 (temperature response net of the trend)
  trend-implied  medtrend: treg + dT and the year trend advanced by dT / g (all of the observed trend read as warming)
  space-for-time m1: tclim + dT (cell climatology contrast; the long-run response across climates)
Other disturbance keeps the process multipliers (its observed temperature response is negative, 04d).
Output: out/09_warming_hazard.txt, .npz
"""
import importlib.util
import os
import time
import numpy as np
import pandas as pd
from scipy.special import stdtr, ndtr
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m08 = load("m08", os.path.join(HERE, "08a_retro_buffer.py"))
m05, cc = m08.m05, m08.cc
OUT, WU = cc.OUT, m05.WU
K, BETA = 10000, 0.95
SPEC = {"m1": "mediated", "common": "mediated", "trend": "medtrend"}
RETRO = ("m1", "common", "trend")                 # m1 with the article's near-term ramp; common, trend without
CENTURY = ("interannual", "detrended", "trend-implied", "space-for-time")


def terms(spec, resp, last):
    t = os.path.join(OUT, f"m1_{resp}_{spec}" + ("" if last == 2022 else f"_{last}"))
    fx = pd.read_csv(t + "_fixed.csv").set_index("name")
    u = pd.read_csv(t + "_u.csv").sort_values("cell").u.values
    ye = pd.read_csv(t + "_year.csv").set_index("year").y
    beta = {v: fx.loc[v, "mean"] for v in fx.index if v in m05.STATIC + m05.WEATHER + ["trend"]}
    shape = fx.loc["Precision-parameter for the Gamma observations", "mean"] if resp.startswith("sev") else np.nan
    return (fx.loc["b0", "mean"], u, beta, ye), float(shape), fx


def replay(spec, k, last, rows, W, add):
    """p, s, r per cell: mean over the training years tau of the prediction with tau's weather and year effect,
    covariates shifted by add(tau) (dict variable -> value)."""
    te, _, _ = terms(spec, f"ev_{k}", last)
    ts, shape, _ = terms(spec, f"sev_{k}", last)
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
    p, r = P / len(taus), R / len(taus)
    return dict(p=p, s=r / p, r=r, shape=shape)


def retro_hazard(name, rows, Y, last, W, g):
    sp = SPEC[name]
    if name == "m1":
        add = lambda tau: {}
    elif name == "common":
        add = lambda tau: {"treg": g * (Y - tau), "treg1": g * (Y - tau)}
    else:                                             # medtrend: year trend extrapolated to Y, treg as observed
        add = lambda tau: {"trend": (Y - tau) / 10}
    return {k: replay(sp, k, last, rows, W, add) for k in ("fire", "other")}
def retro(d, reg, md, m90, m131, W, ty, treg_all, L):
    c, M = md.c, md.M
    D = m90.m88.gc_dist(c["lat"], c["lon"])
    f = m131.fitted()
    nu = f["nu"]
    Lt = np.linalg.cholesky(m131.corr_matrix(D, f["t"]) + 1e-9 * np.eye(M))
    fn, _ = m90.m88.multipliers(c, "fire", "ssp370")
    rng = np.random.default_rng(909)
    years = m08.TEST + m08.HOLD
    names = ["lognormal", "article (08a)"] + [f"{n} marked t" for n in RETRO]
    res = {n: dict(Q=[], P=[], C=[]) for n in names}
    a08 = np.load(os.path.join(OUT, "08a_retro_buffer.npz"))
    q08, p08 = a08["Q_paper_bin_floor_gauss"], a08["PIT_paper_bin_floor_gauss"]
    means = []
    for iy, Y in enumerate(years):
        last = min(Y - 1, 2022)
        y = reg[Y]
        rows = d[d.year == Y].sort_values("cell")
        k1 = (ty >= 1981) & (ty <= Y - 1)
        g = np.polyfit(ty[k1], treg_all[k1], 1)[0]
        mf = 1 + (fn - 1) * max(Y + 0.5 - 2011, 0) / (2035 - 2011)
        tdraw = lambda: stdtr(nu, (Lt @ rng.standard_normal((M, K))).T / np.sqrt(rng.chisquare(nu, K) / nu)[:, None])
        Uf, Uo = tdraw(), tdraw()
        mrow = []
        for n in RETRO:
            hz = retro_hazard(n, rows, Y, last, W, g)
            ramp = mf if n == "m1" else 1.0
            mrow.append(100 * float(np.mean(hz["fire"]["r"] * ramp + hz["other"]["r"])))
            x = m08.regional_draws(hz, "marked", None, Uf, Uo, None, ramp)
            r = res[f"{n} marked t"]
            r["Q"].append([np.quantile(x, BETA)] + [np.quantile(x, a) for a in m08.ALPHAS])
            r["P"].append(float(np.mean(x <= y)))
            r["C"].append(m08.crps(x, y))
        means.append(mrow)
        h = np.log([reg[t] for t in range(2001, Y)])
        mu, sd = h.mean(), h.std(ddof=1)
        res["lognormal"]["Q"].append([np.exp(mu + sd * norm.ppf(a)) for a in (BETA,) + m08.ALPHAS])
        res["lognormal"]["P"].append(float(norm.cdf((np.log(y) - mu) / sd)))
        res["lognormal"]["C"].append(m08.crps(np.exp(mu + sd * rng.standard_normal(K)), y))
        res["article (08a)"]["Q"].append(list(q08[iy]))
        res["article (08a)"]["P"].append(float(p08[iy]))
        res["article (08a)"]["C"].append(np.nan)
        print(Y, f"loss {y:.2f}", [round(v, 2) for v in mrow], {k: round(v["Q"][-1][0], 2) for k, v in res.items()}, flush=True)
    ys = np.array([reg[Y] for Y in years])
    nT = len(m08.TEST)
    L += ["A  Retrospective buffer test (uniform pilot portfolio, % of canopy; partial losses, t copula)", "",
          "  predicted mean regional loss by year (m1 with the article's near-term ramp; common and trend without):",
          "  year  observed      m1  common   trend"]
    for k, Y in enumerate(years):
        L.append(f"  {Y}  {ys[k]:8.2f}  {means[k][0]:6.2f}  {means[k][1]:6.2f}  {means[k][2]:6.2f}")
    hdr = (f"  {'method':22s} {'cover':>7s} {'QS':>7s} {'skill':>7s} {'Q/loss':>6s} {'CRPS':>7s} {'skill':>7s} | "
           "exceedances at alpha = " + ", ".join(f"{a:.3f}" for a in m08.ALPHAS) + " (expected, P(>= observed)) | PIT")
    for lab, sl in (("test 2011-2022", slice(0, nT)), ("post hoc holdout 2023-2025", slice(nT, None)),
                    ("all 15 years", slice(None))):
        L += ["", f"  {lab}; skill against the lognormal (article = binary, Gaussian, LANDFIRE floor; its CRPS not stored)", hdr]
        q95 = np.asarray(res["lognormal"]["Q"])[sl, 0]
        bq = np.mean(((ys[sl] < q95).astype(float) - BETA) * (q95 - ys[sl]))
        bc = np.mean(np.asarray(res["lognormal"]["C"])[sl])
        for n in names:
            r = res[n]
            m08.summary(n, ys[sl], np.asarray(r["Q"])[sl], np.asarray(r["P"])[sl], np.asarray(r["C"])[sl], bq, bc, L)
    return res
def engine(md, m90, m131, cases, Kc=4000, seed=131):
    """Main engine model of script 131 (as 05_xgb_benchmark.engine) with case-specific fire multipliers.
    cases: list of (fire rate, other rate, fire near, fire far); other disturbance with the process multipliers."""
    H, M = md.Hf.shape[0], md.M
    D = m90.m88.gc_dist(md.c["lat"], md.c["lon"])
    f = m131.fitted()
    nu = f["nu"]
    Lc = np.linalg.cholesky(m131.corr_matrix(D, f["t"]) + 1e-9 * np.eye(M))
    on, of = m90.mult_other(md.c, "ssp370")
    dH = []
    for rf, ro, a, b in cases:
        Hf, Ho = m90.path(rf, a, b)[0], m90.path(ro, on, of)[0]
        dH.append([np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0) for Hc in (Hf, Ho)])
    rng = np.random.default_rng(seed)
    mult = [np.exp(s * rng.standard_normal(Kc) - s * s / 2) for s in (md.sig_f, md.sig_o)]
    alive = [np.ones((Kc, M), bool) for _ in cases]
    T = [np.full((Kc, M), H, np.int16) for _ in cases]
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
        out.append((np.where(hit, md.dl[np.minimum(T[c], H - 1)], 0).mean(1) / md.binf, float(hit.mean())))
    return out


def century(d, md, m90, m131, W, ty, treg_all, L):
    import xarray as xr
    c = md.c
    w = cc.pilot_warming(c)                     # fire-season warming (14_fire_season_ratio.py)
    dTn, dTf = w["near"], w["far"]
    k1 = (ty >= 1981) & (ty <= 2022)
    gdec = 10 * np.polyfit(ty[k1], treg_all[k1], 1)[0]
    rows = d[d.year == 2022].sort_values("cell")
    spec = {"interannual": "mediated", "detrended": "medtrend", "trend-implied": "medtrend", "space-for-time": "mediated"}
    shift = {"interannual": lambda dT: {"treg": dT}, "detrended": lambda dT: {"treg": dT},
             "trend-implied": lambda dT: {"treg": dT, "trend": dT / gdec},
             "space-for-time": lambda dT: {"tclim": dT}}
    L += ["", "B  Century CoaR with the temperature response of the hazard model (SSP3-7.0, 100 yr, K = 4000)", "",
          f"  pilot-mean fire-season warming (CMIP6 annual x June-September/annual at the pilot points, vs 2001-2022): 2030s "
          f"{dTn:.2f} K, 2080s {dTf:.2f} K (annual {w['near_annual']:.2f}, {w['far_annual']:.2f}); observed "
          f"fire-season trend 1981-2022 {gdec:.2f} K/decade", "  fire coefficients of the 2022 fits (posterior mean [95%]):"]
    for sp in ("mediated", "medtrend"):
        for resp in ("ev_fire", "sev_fire"):
            fx = terms(sp, resp, 2022)[2]
            L.append(f"    {sp:9s} {resp:9s} " + "  ".join(
                f"{v} {fx.loc[v, 'mean']:+.3f} [{fx.loc[v, 'q025']:+.2f}, {fx.loc[v, 'q975']:+.2f}]"
                for v in ("treg", "tclim", "trend") if v in fx.index))
    hz = np.load(os.path.join(WU, "cox_hazard.npz"))
    base_f, base_o = hz["Cox_floor_fire"], hz["Cox_clim_other"]
    fn, ff = m90.m88.multipliers(c, "fire", "ssp370")
    cases, labels = [(base_f, base_o, fn, ff)], ["process (article)"]
    L += ["", f"  {'temperature response':22s} {'near med':>8s} {'far med':>8s} {'far p10':>8s} {'far p90':>8s} "
          f"{'per K (far)':>11s}"]
    L.append(f"  {'process (article)':22s} {np.median(fn):8.2f} {np.median(ff):8.2f} {np.quantile(ff, .1):8.2f} "
             f"{np.quantile(ff, .9):8.2f} {np.log(np.median(ff)) / dTf:11.3f}")
    mults = {}
    for nm in CENTURY:
        r0 = replay(spec[nm], "fire", 2022, rows, W, lambda tau: {})["r"]
        mn = replay(spec[nm], "fire", 2022, rows, W, lambda tau, s=shift[nm](dTn): s)["r"] / r0
        mfar = replay(spec[nm], "fire", 2022, rows, W, lambda tau, s=shift[nm](dTf): s)["r"] / r0
        mults[nm] = (mn, mfar)
        cases.append((base_f, base_o, mn, mfar))
        labels.append(nm)
        L.append(f"  {nm:22s} {np.median(mn):8.2f} {np.median(mfar):8.2f} {np.quantile(mfar, .1):8.2f} "
                 f"{np.quantile(mfar, .9):8.2f} {np.log(np.median(mfar)) / dTf:11.3f}")
        print(nm, np.median(mn), np.median(mfar), flush=True)
    res = engine(md, m90, m131, cases)
    ref = res[0][0]
    L += ["", f"  {'temperature response':22s} {'P(rev)':>7s} {'E[L]':>7s} {'CoaR95':>7s} {'CoES95':>7s} {'CoaR vs article':>15s}"]
    for lab, (Lc, p) in zip(labels, res):
        q = np.quantile(Lc, BETA)
        L.append(f"  {lab:22s} {p:7.3f} {Lc.mean():7.4f} {q:7.4f} {cc.cvar(Lc):7.4f} "
                 f"{100 * (q / np.quantile(ref, BETA) - 1):+14.1f}%")
    return mults, res, labels


def main():
    t0 = time.time()
    d, reg, md, m90, m131 = m08.panel()
    W = {v: pd.read_csv(os.path.join(OUT, "m1_pacific.csv")).pivot(index="cell", columns="year", values=v)
         .sort_index().values for v in m05.WEATHER}
    ty, treg_all = m08.regional_treg()
    L = [__doc__.split("\n")[0], ""]
    res = retro(d, reg, md, m90, m131, W, ty, treg_all, L)
    mults, cres, labels = century(d, md, m90, m131, W, ty, treg_all, L)
    L += ["", f"run time {time.time() - t0:.0f} s"]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "09_warming_hazard.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.savez_compressed(os.path.join(OUT, "09_warming_hazard.npz"),
                        **{f"Q_{k.replace(' ', '_')}": np.asarray(v["Q"]) for k, v in res.items()},
                        **{f"mult_{k}": np.vstack(v) for k, v in mults.items()},
                        **{f"Lc_{lab.split(' ')[0]}": r[0] for lab, r in zip(labels, cres)})


if __name__ == "__main__":
    main()
