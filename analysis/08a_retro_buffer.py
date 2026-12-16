"""08a - RP(7) Sec. 8, retrospective buffer test of the pilot (1,803 cells, uniform portfolio, annual loss as % of
the canopy), with the hazard models and the loss semantics of RP(7).
Design of script 111 of the CDR article (test years 2011-2022, each year Y predicted from records before Y, INLA
refitted with last training year Y-1; beta = 0.95), extended by
  hazards      cox_paper (article, plug-in rate), cox_m1 (+ temperature terms; replay over the training years),
               cox_hist (+ disturbance history: the observed losses up to Y-1 enter the forecast of Y; replay)
  dependence   t copula of script 131 (nu, two-scale correlation); the Gaussian annual correlation of script 111 is
               kept for the cox_paper reproduction
  semantics    binary: a cell is lost entirely with probability r = p s (the article; optional LANDFIRE floor)
               marked: fire event with probability p, partial loss ~ gamma(mean s, shape = INLA gamma precision),
                       severity quantile tied to the depth of the latent variable (event if U < p, severity at
                       quantile 1 - U/p: the copula also carries the severity dependence); 'indep' = independent
                       severity quantiles (sensitivity). Other disturbance (1% of the loss) stays binary.
  fire rate x near-term multiplier of script 111 (linear from 1 in 2011 to the 2035 multiplier)
Benchmarks (regional series only): lognormal 95% quantile of the series before Y, proportional = 1.18 x mean.
Scores: coverage at 0.95, quantile score QS and skill against the lognormal, buffer / loss, CRPS, the PIT of each
observed year; the coverage test of RP(7): exceedances at alpha = 1 - c_b/c_u (c_b/c_u 0.054, 0.10, 0.162) against
the nominal count. Annual losses of a uniform-age portfolio map to cooling by one factor per year, so the coverage
results are the same in cooling and in mass units.
Post hoc extension (not pre-registered): 2023-2025 from the locked holdout record of script 141 (fits through 2022,
history from the holdout record), next to the registered results of the article.
Output: out/08a_retro_buffer.txt, .npz
"""
import importlib.util
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.special import stdtr, gammaincinv, ndtr
from scipy.stats import norm, binom

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coar_core as cc


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m05 = load("m05", os.path.join(HERE, "05_xgb_benchmark.py"))
OUT, WU = cc.OUT, m05.WU
K, BETA = 10000, 0.95
ALPHAS = (1 - 10 / 185, 0.90, 1 - 30 / 185)
ANNUAL = dict(a1=0.740, l1=11.6, a2=0.260, l2=385.0)          # script 111 (Gaussian)
TEST = list(range(2011, 2023))
HOLD = [2023, 2024, 2025]
ZH = ["z" + h for h in m05.HIST]
VARIANTS = [  # name, hazard model, semantics, dependence, LANDFIRE floor
    ("paper bin floor gauss", "cox_paper", "bin", "gauss", True),     # = script 111, framework with floor
    ("paper bin floor t", "cox_paper", "bin", "t", True),
    ("paper bin t", "cox_paper", "bin", "t", False),
    ("paper marked t", "cox_paper", "marked", "t", False),
    ("m1 marked t", "cox_m1", "marked", "t", False),
    ("hist bin floor t", "cox_hist", "bin", "t", True),
    ("hist marked t", "cox_hist", "marked", "t", False),
    ("hist marked-indep t", "cox_hist", "indep", "t", False),
    ("m1 marked gauss", "cox_m1", "marked", "gauss", False),
    ("m1+warming marked t", "cox_m1w", "marked", "t", False),
    ("m1+warming marked gauss", "cox_m1w", "marked", "gauss", False),
]
NC = os.path.join(cc.ROOT, "data", "era5_t2m_pacific_1981_2022.nc")


def regional_treg():
    """Fire-season (Jun-Sep) regional temperature anomaly 1981-2022 as in 04b (treg of m1_pacific.csv)."""
    import xarray as xr
    cl = pd.read_csv(os.path.join(cc.AN, "out", "wu", "inla_pacific_cells.csv"))
    ds = xr.open_dataset(NC)
    tn = "valid_time" if "valid_time" in ds.dims else "time"
    t = ds["t2m"]
    js = t.where(t[tn].dt.month.isin([6, 7, 8, 9])).groupby(t[tn].dt.year).mean(tn)
    T = js.sel(latitude=xr.DataArray(cl.lat.values, dims="cell"), longitude=xr.DataArray(cl.lon.values, dims="cell"),
               method="nearest").values
    yrs = js.year.values
    reg = (T - T[(yrs >= 2001) & (yrs <= 2015)].mean(0)[None]).mean(1)
    reg = reg - reg[(yrs >= 2001) & (yrs <= 2022)].mean()
    return yrs, reg


def terms(model, resp, last):
    """INLA posterior means: (b0, field per cell, fixed effects, year effects), gamma shape for severity fits."""
    if model == "cox_paper":
        t = os.path.join(WU, f"cox_{resp}_{last}_60_clim")
    else:
        sp = "mediated" if model == "cox_m1" else "hist"
        t = os.path.join(OUT, f"m1_{resp}_{sp}" + ("" if last == 2022 else f"_{last}"))
    fx = pd.read_csv(t + "_fixed.csv").set_index("name")
    u = pd.read_csv(t + "_u.csv").sort_values("cell").u.values
    ye = pd.read_csv(t + "_year.csv").set_index("year").y if os.path.exists(t + "_year.csv") else pd.Series(dtype=float)
    beta = {v: fx.loc[v, "mean"] for v in fx.index if v in m05.STATIC + m05.WEATHER + ZH}
    shape = fx.loc["Precision-parameter for the Gamma observations", "mean"] if resp.startswith("sev") else np.nan
    return (fx.loc["b0", "mean"], u, beta, ye), float(shape)


def panel():
    """Cell-year panel 2001-2025: losses of the locked holdout record (identical to the article's for 2001-2022),
    static covariates, disturbance history as in 05 (losses > 1e-4 of the canopy, z = log10(1 + 1e4 h))."""
    md, m90, m131 = cc.pilot()
    c = md.c
    z = np.load(os.path.join(cc.AN, "out", "holdout", "obs", "pacific_fire_other_16km_holdout.npz"))
    i = np.rint((z["lat"][0] - c["lat"]) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((c["lon"] - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    yrs = z["years"]
    F, O = np.nan_to_num(z["fire"][:, i, j]).astype(float), np.nan_to_num(z["other"][:, i, j]).astype(float)
    M = c["M"]
    d = pd.DataFrame({"cell": np.tile(np.arange(1, M + 1), len(yrs)), "year": np.repeat(yrs, M),
                      "loss_fire": np.where(F > 1e-4, F, 0).ravel(), "loss_other": np.where(O > 1e-4, O, 0).ravel()})
    d = d.sort_values(["cell", "year"]).reset_index(drop=True)
    st = pd.read_csv(os.path.join(OUT, "m1_pacific.csv")).groupby("cell")[m05.STATIC].first()
    for v in m05.STATIC:
        d[v] = st.loc[d.cell, v].values
    for k in ("fire", "other"):
        g = d.groupby("cell")[f"loss_{k}"]
        d[f"h1_{k}"] = g.shift(1).fillna(0.0)
        d[f"h3_{k}"] = g.transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum()).fillna(0.0)
        d[f"hc_{k}"] = g.transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
    for h in m05.HIST:
        d["z" + h] = np.log10(1 + 1e4 * d[h])
    for v in m05.WEATHER:
        d[v] = 0.0
    regional = 100 * (F + O).mean(1)
    return d, dict(zip(yrs, regional)), md, m90, m131


def hazards(model, d, Y, last, W, slope=0.0):
    """Ex-ante p, s (mean severity given an event) and r = E[p s] per cell for year Y, fits through 'last'.
    cox_m1w: cox_m1 with each replay year tau moved to the climate of Y, treg (and treg1) + slope (Y - tau), slope =
    linear trend of the regional fire-season temperature fitted on 1981..Y-1 (anomalies of tau kept)."""
    out = {}
    rows = d[d.year == Y].sort_values("cell")
    shift = model == "cox_m1w"
    model = "cox_m1" if shift else model
    for k in ("fire", "other"):
        te, _ = terms(model, f"ev_{k}", last)
        ts, shape = terms(model, f"sev_{k}", last)
        if model == "cox_paper":                       # plug-in (article)
            p = m05.inla_eval(te, rows, m05.cll, "avg")
            r = p * m05.inla_eval(ts, rows, np.exp, "avg")
        else:                                          # replay over the training years
            Z = rows.copy()
            ci = rows.cell.values - 1
            P, R = 0.0, 0.0
            yy = range(2001, last + 1)
            for tau in yy:
                for v in m05.WEATHER:
                    Z[v] = W[v][ci, tau - 2001] + (slope * (Y - tau) if (shift and v in ("treg", "treg1")) else 0.0)
                pt = m05.inla_eval(te, Z, m05.cll, tau)
                P, R = P + pt, R + pt * m05.inla_eval(ts, Z, np.exp, tau)
            p, r = P / len(yy), R / len(yy)
        out[k] = dict(p=p, s=r / p, r=r, shape=shape)
    return out
def regional_draws(hz, sem, floor, Uf, Uo, Vf, mf):
    """Regional annual loss (% of canopy) for K realisations. Uf, Uo: copula uniforms (K, M) of fire and other;
    Vf: independent uniforms for the 'indep' severity."""
    f, o = hz["fire"], hz["other"]
    lo = (Uo < np.clip(o["r"], 0, 1)[None]).astype(float)
    if sem == "bin":
        rf = f["r"] * mf
        if floor is not None:
            rf = np.maximum(f["r"], floor) * mf
        lf = (Uf < np.clip(rf, 0, 1)[None]).astype(float)
    else:
        p = np.clip(f["p"] * mf, 1e-12, 1)[None]
        ev = Uf < p
        q = np.where(ev, 1 - Uf / p, 0.5) if sem == "marked" else Vf
        a = f["shape"]
        sev = gammaincinv(a, np.clip(q, 1e-12, 1 - 1e-12)) * (f["s"] / a)[None]
        lf = np.where(ev, np.minimum(sev, 1.0), 0.0)
    return 100 * np.minimum(lf + lo, 1.0).mean(1)


def crps(x, y):
    x = np.sort(x)
    n = len(x)
    return float(np.mean(np.abs(x - y)) - np.sum((2 * np.arange(1, n + 1) - n - 1) * x) / n ** 2)


def summary(name, ys, Q, P, C, base_qs, base_crps, L):
    ys, Q, P, C = map(np.asarray, (ys, Q, P, C))
    q95 = Q[:, 0]
    qs = np.mean(((ys < q95).astype(float) - BETA) * (q95 - ys))
    exc = [int((ys > Q[:, 1 + i]).sum()) for i in range(len(ALPHAS))]
    L.append(f"  {name:22s} {int((ys <= q95).sum()):3d}/{len(ys):<3d} {qs:7.3f} {1 - qs / base_qs:+7.2f} "
             f"{q95.mean() / ys.mean():6.2f} {C.mean():7.3f} {1 - C.mean() / base_crps:+7.2f} | "
             + " ".join(f"{e:2d} ({n * len(ys):.1f}, {binom.sf(e - 1, len(ys), n):.2f})"
                        for e, n in zip(exc, [1 - a for a in ALPHAS]))
             + " | PIT " + " ".join(f"{p:.2f}" for p in P))
    return qs, C.mean()


def main():
    t0 = time.time()
    d, reg, md, m90, m131 = panel()
    c, M = md.c, md.M
    W = {v: pd.read_csv(os.path.join(OUT, "m1_pacific.csv")).pivot(index="cell", columns="year", values=v)
         .sort_index().values for v in m05.WEATHER}
    D = m90.m88.gc_dist(c["lat"], c["lon"])
    f = m131.fitted()
    nu = f["nu"]
    Lt = np.linalg.cholesky(m131.corr_matrix(D, f["t"]) + 1e-9 * np.eye(M))
    Cg = ANNUAL["a1"] * np.exp(-D / ANNUAL["l1"]) + ANNUAL["a2"] * np.exp(-D / ANNUAL["l2"])
    np.fill_diagonal(Cg, 1.0)
    w, V = np.linalg.eigh(Cg)
    Lg = V * np.sqrt(np.clip(w, 1e-10, None))
    floor = np.load(os.path.join(WU, "landfire_hazard.npy")).astype(float)
    floor = np.where(np.isfinite(floor), floor, np.nanmedian(floor))
    fn, _ = m90.m88.multipliers(c, "fire", "ssp370")
    rng = np.random.default_rng(808)
    years = TEST + HOLD
    res = {v[0]: dict(Q=[], P=[], C=[]) for v in VARIANTS}
    res.update({"lognormal": dict(Q=[], P=[], C=[]), "proportional 1.18": dict(Q=[], P=[], C=[])})
    means, slopes = [], []
    ty, treg_all = regional_treg()
    chk = np.abs(treg_all[(ty >= 2001) & (ty <= 2022)] - W["treg"][0]).max()
    for Y in years:
        last = min(Y - 1, 2022)
        y = reg[Y]
        mf = 1 + (fn - 1) * max(Y + 0.5 - 2011, 0) / (2035 - 2011)
        tdraw = lambda: stdtr(nu, (Lt @ rng.standard_normal((M, K))).T / np.sqrt(rng.chisquare(nu, K) / nu)[:, None])
        Uf, Uo, Vf = tdraw(), tdraw(), rng.random((K, M))
        Gf, Go = ndtr((Lg @ rng.standard_normal((M, K))).T), ndtr((Lg @ rng.standard_normal((M, K))).T)
        k1 = (ty >= 1981) & (ty <= Y - 1)
        slope = np.polyfit(ty[k1], treg_all[k1], 1)[0]
        slopes.append(slope)
        HZ = {m: hazards(m, d, Y, last, W, slope) for m in ("cox_paper", "cox_m1", "cox_hist", "cox_m1w")}
        means.append([100 * float(np.mean(HZ[m]["fire"]["r"] * mf + HZ[m]["other"]["r"])) for m in HZ])
        for name, model, sem, dep, fl in VARIANTS:
            a, b = (Uf, Uo) if dep == "t" else (Gf, Go)
            x = regional_draws(HZ[model], sem, floor if fl else None, a, b, Vf, mf)
            res[name]["Q"].append([np.quantile(x, BETA)] + [np.quantile(x, al) for al in ALPHAS])
            res[name]["P"].append(float(np.mean(x <= y)))
            res[name]["C"].append(crps(x, y))
        h = np.log([reg[t] for t in range(2001, Y)])
        mu, sd = h.mean(), h.std(ddof=1)
        xl = np.exp(mu + sd * rng.standard_normal(K))
        res["lognormal"]["Q"].append([np.exp(mu + sd * norm.ppf(a)) for a in (BETA,) + ALPHAS])
        res["lognormal"]["P"].append(float(norm.cdf((np.log(y) - mu) / sd)))
        res["lognormal"]["C"].append(crps(xl, y))
        pr = 1.18 * np.exp(h).mean()
        res["proportional 1.18"]["Q"].append([pr] * (1 + len(ALPHAS)))
        res["proportional 1.18"]["P"].append(float(y <= pr))
        res["proportional 1.18"]["C"].append(abs(pr - y))
        print(Y, f"loss {y:.2f}", {k: round(v["Q"][-1][0], 2) for k, v in res.items()}, f"{time.time() - t0:.0f} s", flush=True)
    ys = np.array([reg[Y] for Y in years])
    nT = len(TEST)
    L = [__doc__.split("\n")[0], "",
         f"pilot regional annual loss (% of canopy): 2001-2010 mean {np.mean([reg[t] for t in range(2001, 2011)]):.2f}; "
         f"test 2011-2022 mean {ys[:nT].mean():.2f}, max {ys[:nT].max():.2f}; holdout 2023-2025 "
         + ", ".join(f"{v:.2f}" for v in ys[nT:]),
         f"K = {K}; t copula nu = {nu:.1f} (script 131); Gaussian annual correlation of script 111 for 'gauss'",
         f"check: regional fire-season anomaly recomputed from ERA5 vs treg of m1_pacific.csv, max diff {chk:.1e} K",
         "", "Predicted mean regional loss (% of canopy) by year, ex ante (incl. near-term fire multiplier); m1+warming: "
         "replay years moved to the year's climate by the regional warming trend (fitted 1981..Y-1, K/decade):",
         "  year  observed  cox_paper  cox_m1  cox_hist  m1+warming  trend"]
    for k, Y in enumerate(years):
        L.append(f"  {Y}  {ys[k]:8.2f}  {means[k][0]:9.2f}  {means[k][1]:6.2f}  {means[k][2]:8.2f}  {means[k][3]:10.2f}"
                 f"  {10 * slopes[k]:+5.2f}")
    hdr = (f"  {'method':22s} {'cover':>7s} {'QS':>7s} {'skill':>7s} {'Q/loss':>6s} {'CRPS':>7s} {'skill':>7s} | "
           "exceedances at alpha = " + ", ".join(f"{a:.3f}" for a in ALPHAS) + " (expected, P(>= observed)) | PIT by year")
    for lab, sl in (("Test 2011-2022 (each year from records before it; INLA refitted)", slice(0, nT)),
                    ("Post hoc holdout 2023-2025 (fits through 2022, history from the holdout record)", slice(nT, None)),
                    ("All 15 years", slice(None))):
        L += ["", lab + "; skill against the lognormal of the regional series", hdr]
        bq = None
        for name in ["lognormal"] + [v[0] for v in VARIANTS] + ["proportional 1.18"]:
            r = res[name]
            if bq is None:
                q95 = np.asarray(r["Q"])[sl, 0]
                bq = np.mean(((ys[sl] < q95).astype(float) - BETA) * (q95 - ys[sl]))
                bc = np.mean(np.asarray(r["C"])[sl])
            summary(name, ys[sl], np.asarray(r["Q"])[sl], np.asarray(r["P"])[sl], np.asarray(r["C"])[sl], bq, bc, L)
    L += ["", "95% buffers by year (% of canopy):", "  year  loss  " + " ".join(f"{n[:14]:>14s}" for n in res)]
    for k, Y in enumerate(years):
        L.append(f"  {Y}  {ys[k]:4.2f}  " + " ".join(f"{res[n]['Q'][k][0]:14.2f}" for n in res))
    L += ["", "Reading", "  cover = years with loss <= 95% buffer; QS = quantile score at 0.95; CRPS of the predictive "
          "distribution (for the proportional reserve the absolute error)",
          "  exceedances: years with loss above the alpha quantile; P = binomial probability of at least that many if "
          "the model is right (independent years)",
          "  the dependence parameters (t copula of script 131, Gaussian of script 111) are estimated from 2001-2022 and "
          "not refitted each year", f"run time {time.time() - t0:.0f} s"]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "08a_retro_buffer.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.savez_compressed(os.path.join(OUT, "08a_retro_buffer.npz"), years=np.array(years), loss=ys,
                        **{f"Q_{k.replace(' ', '_')}": np.asarray(v["Q"]) for k, v in res.items()},
                        **{f"PIT_{k.replace(' ', '_')}": np.asarray(v["P"]) for k, v in res.items()})


if __name__ == "__main__":
    main()
