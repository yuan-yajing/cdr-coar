"""05 - M1 benchmark: gradient-boosted hazard (XGBoost) against the parametric proportional-hazards model.

Two-part annual hazard of each mechanism (fire, other natural disturbance) on the 1,803 pilot cells:
    frequency  p_it = P(loss > 0.01% of canopy) = 1 - exp(-exp(eta_it))   discrete-time proportional hazards
    severity   s_it = E[loss fraction | event]                             gamma, log link
    expected annual loss rate r_it = p_it s_it (the pilot hazard of the CDR article)
Models
    cox_paper  INLA, covariates fwic, smc, fwi, sm + SPDE field + iid year (105_cox_fit.R 'clim', the CDR article)
    cox_m1     INLA, + tclim, treg, tloc (+ treg1 for other) (04c 'mediated')
    xgb_same   XGBoost with the covariates of cox_m1 plus x, y (km) in place of the SPDE field
    xgb_rich   xgb_same plus the local disturbance history (previous-year loss, previous 3-year sum and cumulative
               loss since 2001 of both mechanisms)
XGBoost frequency uses a custom cloglog (grouped-Cox) objective, the Cox-type loss for annual intervals; severity
uses reg:gamma. Hyperparameters by a time split inside the training period (fit to last-4, validate the last 4
years, early stopping); refit on the whole training period with 1.15 x the chosen number of rounds.
Out of sample: fit 2001-2015, test 2016-2022. Three prediction modes for a test cell-year:
    conditional  observed weather covariates of the test year (INLA: year effect averaged over the fitted years)
    plug-in      weather anomalies (fwi, sm, treg, treg1, tloc) set to 0, INLA year effect averaged (105_cox_pilot.py,
                 the convention of the article)
    replay       average over the training years tau of the prediction with the cell's weather of year tau (INLA:
                 with the year effect of tau); r = mean_tau p_tau s_tau. For a nonlinear model this is the climatological
                 expectation; the plug-in rate of a tree model at zero anomalies has a Jensen gap.
Scores: AUC (= concordance for binary outcomes), Brier skill against the training-period climatology, log loss;
expected loss: Spearman across cells of the 2016-2022 mean, ratio of predicted to observed total, MSE skill against
each cell's training-mean loss.
Effect on CoaR: each model refitted on 2001-2022; per-cell rate = mean over 2001-2022 of the in-sample conditional
prediction (replay with tau = t: weather, history and INLA year effect of the same year); cox_paper also with the
plug-in rate of the article (check against out/wu/cox_hazard.npz). Fire with and without the LANDFIRE floor. All
cases run jointly through the main engine model of script 131 (t copula, independent years, shared multipliers,
SSP3-7.0 path) on common random numbers (K = 4000, seed 131); bootstrap SE of the CoaR differences.
Output: out/05_xgb_benchmark.txt, .npz
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
from scipy.special import stdtr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coar_core as cc

OUT = cc.OUT
WU = os.path.join(cc.AN, "out", "wu")
WEATHER = ["fwi", "sm", "treg", "treg1", "tloc"]
STATIC = ["fwic", "smc", "tclim"]
HIST = ["h1_fire", "h3_fire", "hc_fire", "h1_other", "h3_other", "hc_other"]
cll = lambda x: 1 - np.exp(-np.exp(np.clip(x, -30, 5)))


def data():
    d = pd.read_csv(os.path.join(OUT, "m1_pacific.csv")).sort_values(["cell", "year"]).reset_index(drop=True)
    cl = pd.read_csv(os.path.join(OUT, "m1_cells.csv")).set_index("cell")
    d["x_km"] = cl.loc[d.cell, "x_km"].values
    d["y_km"] = cl.loc[d.cell, "y_km"].values
    for k in ("fire", "other"):
        d[f"loss_{k}"] = d[f"sev_{k}"].fillna(0.0)
        g = d.groupby("cell")[f"loss_{k}"]
        d[f"h1_{k}"] = g.shift(1).fillna(0.0)
        d[f"h3_{k}"] = g.transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum()).fillna(0.0)
        d[f"hc_{k}"] = g.transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
    return d


def feats(mech, rich):
    f = STATIC + ["fwi", "sm", "treg", "tloc"] + (["treg1"] if mech == "other" else []) + ["x_km", "y_km"]
    return f + (HIST if rich else [])


# ------------------------------------------------------------------------------------- XGBoost, cloglog
def cll_obj(pred, dtrain):
    y = dtrain.get_label()
    mu = np.exp(np.clip(pred, -30, 5))
    em1 = np.expm1(mu)
    grad = -(y * mu / em1) + (1 - y) * mu
    hess = y * mu * (mu * (em1 + 1) - em1) / em1 ** 2 + (1 - y) * mu
    return grad, np.maximum(hess, 1e-12)


def cll_metric(pred, dm):
    y = dm.get_label()
    p = np.clip(cll(pred), 1e-12, 1 - 1e-12)
    return "cll_nll", float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


GRID = [dict(max_depth=d, min_child_weight=w) for d in (3, 5) for w in (5, 20)]
BASE = dict(eta=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, seed=0, nthread=8, tree_method="hist")


def tune_fit(X, y, years, last, kind):
    """Choose depth/min_child_weight and rounds on (<= last-4 | last-3..last), refit on <= last."""
    fit_m, val_m = years <= last - 4, (years > last - 4) & (years <= last)
    best = None
    for g in GRID:
        if kind == "freq":
            m0 = np.log(-np.log(1 - y[fit_m].mean()))
            dt = xgb.DMatrix(X[fit_m], label=y[fit_m], base_margin=np.full(fit_m.sum(), m0))
            dv = xgb.DMatrix(X[val_m], label=y[val_m], base_margin=np.full(val_m.sum(), m0))
            p = dict(BASE, **g, disable_default_eval_metric=1)
            b = xgb.train(p, dt, 3000, evals=[(dv, "val")], obj=cll_obj, custom_metric=cll_metric,
                          early_stopping_rounds=150, verbose_eval=False)
        else:
            dt = xgb.DMatrix(X[fit_m], label=y[fit_m])
            dv = xgb.DMatrix(X[val_m], label=y[val_m])
            p = dict(BASE, **g, objective="reg:gamma", eval_metric="gamma-nloglik")
            b = xgb.train(p, dt, 3000, evals=[(dv, "val")], early_stopping_rounds=150, verbose_eval=False)
        if best is None or b.best_score < best[0]:
            best = (b.best_score, g, b.best_iteration + 1)
    _, g, nr = best
    tr = years <= last
    nr = int(nr * 1.15)
    if kind == "freq":
        m0 = np.log(-np.log(1 - y[tr].mean()))
        b = xgb.train(dict(BASE, **g, disable_default_eval_metric=1),
                      xgb.DMatrix(X[tr], label=y[tr], base_margin=np.full(tr.sum(), m0)), nr, obj=cll_obj)
        pred = lambda Z: cll(b.predict(xgb.DMatrix(Z, base_margin=np.full(len(Z), m0)), output_margin=True))
    else:
        b = xgb.train(dict(BASE, **g, objective="reg:gamma"), xgb.DMatrix(X[tr], label=y[tr]), nr)
        pred = lambda Z: b.predict(xgb.DMatrix(Z))
    return pred, dict(g, rounds=nr)


# ------------------------------------------------------------------------------------------ INLA models
def inla_terms(model, resp, last):
    """Posterior means of an INLA fit: intercept, SPDE field per cell, fixed effects, year effects (Series)."""
    if model == "cox_paper":
        t = os.path.join(WU, f"cox_{resp}_{last}_60_clim")
    else:
        t = os.path.join(OUT, f"m1_{resp}_mediated" + ("" if last == 2022 else f"_{last}"))
    fx = pd.read_csv(t + "_fixed.csv").set_index("name")
    u = pd.read_csv(t + "_u.csv").sort_values("cell").u.values
    ye = pd.read_csv(t + "_year.csv").set_index("year").y if os.path.exists(t + "_year.csv") else pd.Series(dtype=float)
    beta = {v: fx.loc[v, "mean"] for v in fx.index if v in STATIC + WEATHER}
    return fx.loc["b0", "mean"], u, beta, ye


def inla_eval(terms, Z, link, yeff):
    """yeff: 'avg' (average of the link over the fitted year effects), 'own' (effect of each row's year) or a year."""
    b0, u, beta, ye = terms
    lin = b0 + u[Z.cell.values - 1] + sum(beta[v] * Z[v].values for v in beta)
    if len(ye) == 0:
        return link(lin)
    if yeff == "avg":
        return np.mean([link(lin + y) for y in ye.values], 0)
    if yeff == "own":
        return link(lin + ye.reindex(Z.year.values).values)
    return link(lin + ye[yeff])


# -------------------------------------------------------------------------------------------- scoring
def scores(y, p, clim):
    b = np.mean((p - y) ** 2)
    bc = np.mean((clim - y) ** 2)
    pc = np.clip(p, 1e-9, 1 - 1e-9)
    return dict(auc=roc_auc_score(y, p), bss=1 - b / bc, ll=-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))


def loss_scores(d_te, r, base_cell):
    obs = d_te.groupby("cell")["obs"].mean()
    pr = pd.Series(r, index=d_te.index).groupby(d_te.cell).mean()
    mse = np.mean((r - d_te.obs.values) ** 2)
    mse0 = np.mean((base_cell[d_te.cell.values - 1] - d_te.obs.values) ** 2)
    return dict(rho=spearmanr(pr.values, obs.values)[0], ratio=r.sum() / d_te.obs.sum(), mss=1 - mse / mse0)


MODELS = ("cox_paper", "cox_m1", "xgb_same", "xgb_rich")


MODES = (("conditional", "cond_avg"), ("plug-in", "plugin"), ("replay", "replay"))


def fit_models(d, last):
    """Load the INLA fits / tune and fit the XGBoost models on years <= last."""
    F, info = {}, {}
    yv = d.year.values
    for mech in ("fire", "other"):
        for model in MODELS:
            if model.startswith("cox"):
                F[(mech, model)] = ("inla", inla_terms(model, f"ev_{mech}", last), inla_terms(model, f"sev_{mech}", last))
                continue
            f = feats(mech, model == "xgb_rich")
            X = d[f].values
            pf, gi = tune_fit(X, d[f"ev_{mech}"].values.astype(float), yv, last, "freq")
            ev = d[f"ev_{mech}"].values == 1
            ps, gs = tune_fit(X[ev], d[f"sev_{mech}"].values[ev], yv[ev], last, "sev")
            F[(mech, model)] = ("xgb", f, pf, ps)
            info[(mech, model)] = (gi, gs)
            print(f"fitted {mech} {model} (last {last}): {gi} {gs}", flush=True)
    return F, info


def eval_ps(m, Z, yeff):
    if m[0] == "inla":
        return inla_eval(m[1], Z, cll, yeff), inla_eval(m[2], Z, np.exp, yeff)
    _, f, pf, ps = m
    X = Z[f].values
    return pf(X), ps(X)


def predict(m, dt, mode, W=None, years=None):
    """Event probability p and expected loss rate r for the rows dt; modes in the docstring (cond_own = in sample)."""
    if mode in ("cond_avg", "cond_own"):
        p, s = eval_ps(m, dt, mode[5:])
        return p, p * s
    if mode == "plugin":
        Z = dt.copy()
        Z[WEATHER] = 0.0
        p, s = eval_ps(m, Z, "avg")
        return p, p * s
    P, R = np.zeros(len(dt)), np.zeros(len(dt))
    Z = dt.copy()
    ci = dt.cell.values - 1
    for tau in years:
        for v in WEATHER:
            Z[v] = W[v][ci, tau - 2001]
        p, s = eval_ps(m, Z, tau)
        P += p
        R += p * s
    return P / len(years), R / len(years)


def engine(rates, K=4000, seed=131):
    """Main engine model of script 131 for several (fire, other) rate vectors on common random numbers.
    Returns the cooling-loss shares Lc (cases x K) and the reversed fraction of cells by year 100, plus check lines."""
    md, m90, m131 = cc.pilot()
    H, M = md.Hf.shape[0], md.M
    D = m90.m88.gc_dist(md.c["lat"], md.c["lon"])
    f = m131.fitted()
    nu, par = f["nu"], f["t"]
    Lc = np.linalg.cholesky(m131.corr_matrix(D, par) + 1e-9 * np.eye(M))
    fn, ff = m90.m88.multipliers(md.c, "fire", "ssp370")
    on, of = m90.mult_other(md.c, "ssp370")
    hz = np.load("out/wu/cox_hazard.npz")
    chk = [f"check: SSP3-7.0 path of the article rates vs the pilot model of script 90: fire max|dH| "
           f"{np.abs(m90.path(hz['Cox_floor_fire'], fn, ff)[0] - md.Hf).max():.2e}, other "
           f"{np.abs(m90.path(hz['Cox_clim_other'], on, of)[0] - md.Ho).max():.2e}"]
    dH = []
    for rf, ro in rates:
        Hf, Ho = m90.path(rf, fn, ff)[0], m90.path(ro, on, of)[0]
        dH.append({j: np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0) for j, Hc in (("f", Hf), ("o", Ho))})
    rng = np.random.default_rng(seed)
    mult = {j: np.exp(s * rng.standard_normal(K) - s * s / 2) for j, s in (("f", md.sig_f), ("o", md.sig_o))}
    nC = len(rates)
    alive = [np.ones((K, M), bool) for _ in range(nC)]
    T = [np.full((K, M), H, np.int16) for _ in range(nC)]
    t0 = time.time()
    for t in range(H):
        for j in ("f", "o"):
            Z = (Lc @ rng.standard_normal((M, K))).T
            E = -np.log(stdtr(nu, Z / np.sqrt(rng.chisquare(nu, K) / nu)[:, None]))   # event: U > exp(-q)
            for c in range(nC):
                ev = alive[c] & (E < mult[j][:, None] * dH[c][j][t][None, :])
                T[c][ev] = t
                alive[c] &= ~ev
        if t % 20 == 0:
            print(f"engine year {t}: {time.time() - t0:.0f} s", flush=True)
    out = []
    for c in range(nC):
        hit = T[c] < H
        out.append((np.where(hit, md.dl[np.minimum(T[c], H - 1)], 0).mean(1) / md.binf, float(hit.mean())))
    return out, chk


def boot_rel(a, b, n=400, seed=0):
    """Bootstrap SE (in %) of CoaR95(a)/CoaR95(b) - 1 over the common realisations."""
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(a), (n, len(a)))
    return float(100 * np.std(np.quantile(a[i], .95, axis=1) / np.quantile(b[i], .95, axis=1)))


def main():
    t0 = time.time()
    d = data()
    te = d.year.values >= 2016
    tr = ~te
    L = [__doc__.split("\n")[0], "", f"cell-years {len(d)}; training 2001-2015 ({tr.sum()}), test 2016-2022 ({te.sum()})", ""]
    W = {v: d.pivot(index="cell", columns="year", values=v).sort_index().values for v in WEATHER}
    F15, hp = fit_models(d, 2015)
    for (mech, model), (gi, gs) in hp.items():
        L.append(f"  tuned {mech:5s} {model:8s} frequency {gi}, severity {gs}")
    L.append("")
    dt = d[te]
    for mech in ("fire", "other"):
        y = dt[f"ev_{mech}"].values
        clim = d.loc[tr, f"ev_{mech}"].mean()
        dte = dt[["cell"]].copy()
        dte["obs"] = dt[f"loss_{mech}"].values
        base = d[tr].groupby("cell")[f"loss_{mech}"].mean().reindex(range(1, 1804)).values
        L.append(f"{mech}: test event frequency {y.mean():.3f} (training {clim:.3f}); test mean loss "
                 f"{dte.obs.mean():.2e} (training {d.loc[tr, f'loss_{mech}'].mean():.2e})")
        L.append(f"  {'model':9s} {'mode':11s} {'AUC':>6s} {'BSS':>7s} {'logloss':>8s} | {'rho cells':>9s} "
                 f"{'pred/obs':>8s} {'MSE skill':>9s}")
        cal = []
        ob = dte.groupby("cell").obs.mean().sort_index().values
        for model in MODELS:
            for lab, mode in MODES:
                p, r = predict(F15[(mech, model)], dt, mode, W, range(2001, 2016))
                sc = scores(y, p, clim)
                ls = loss_scores(dte, r, base)
                L.append(f"  {model:9s} {lab:11s} {sc['auc']:6.3f} {sc['bss']:+7.3f} "
                         f"{sc['ll']:8.4f} | {ls['rho']:9.3f} {ls['ratio']:8.2f} {ls['mss']:+9.3f}")
                if mode == "replay":
                    pr = pd.Series(r, index=dt.index).groupby(dt.cell).mean().sort_index().values
                    q = np.minimum((np.argsort(np.argsort(pr)) * 5) // len(pr), 4)
                    tot = ob.sum() / pr.sum()
                    cal.append(f"  {model:9s} " + " ".join(f"{ob[q == k].sum() / pr[q == k].sum() / tot:6.2f}"
                                                          for k in range(5))
                               + f"   lowest quintile: predicted {pr[q == 0].mean():.1e}, observed {ob[q == 0].mean():.1e}, "
                                 f"cells without loss {np.mean(ob[q == 0] == 0):.0%}")
        L += ["  calibration by quintile of the predicted cell rate (replay), observed/predicted relative to the "
              "pilot total (1 = calibrated):", f"  {'model':9s} " + " ".join(f"{'Q' + str(k + 1):>6s}" for k in range(5))]
        L += cal + [""]
    print("\n".join(L), flush=True)

    F22, _ = fit_models(d, 2022)
    cellmean = lambda r: pd.Series(r, index=d.index).groupby(d.cell).mean().sort_index().values
    obs = {k: d.groupby("cell")[f"loss_{k}"].mean().sort_index().values for k in ("fire", "other")}
    R = {("cox_paper", "plug-in"): tuple(cellmean(predict(F22[(k, "cox_paper")], d, "plugin")[1]) for k in ("fire", "other"))}
    for model in MODELS:
        R[(model, "replay")] = tuple(cellmean(predict(F22[(k, model)], d, "cond_own")[1]) for k in ("fire", "other"))
    hz = np.load(os.path.join(WU, "cox_hazard.npz"))
    floor = np.load(os.path.join(WU, "landfire_hazard.npy")).astype(float)
    nfl = int(np.isnan(floor).sum())
    floor = np.where(np.isnan(floor), np.nanmedian(floor), floor)       # as tools_cox_floor.py (10 cells)
    rp = R[("cox_paper", "plug-in")]
    L += [f"check: plug-in cox_paper rates vs out/wu/cox_hazard.npz, max rel diff fire "
          f"{np.max(np.abs(rp[0] / hz['Cox_clim_fire'] - 1)):.2e}, other {np.max(np.abs(rp[1] / hz['Cox_clim_other'] - 1)):.2e}; "
          f"max|max(Cox, LANDFIRE) - Cox_floor_fire| {np.max(np.abs(np.maximum(hz['Cox_clim_fire'], floor) - hz['Cox_floor_fire'])):.2e} "
          f"({nfl} cells without LANDFIRE rate set to the median)",
          "", "Per-cell annual expected loss rate, fitted on 2001-2022 (pilot mean; Spearman with the observed 2001-2022 cell mean):",
          f"  observed    fire {obs['fire'].mean():.2e}, other {obs['other'].mean():.2e}"]
    for (model, conv), (rf, ro) in R.items():
        L.append(f"  {model:9s} {conv:8s} fire {rf.mean():.2e} (rho {spearmanr(rf, obs['fire'])[0]:.3f}), "
                 f"other {ro.mean():.2e} (rho {spearmanr(ro, obs['other'])[0]:.3f}); fire below the LANDFIRE floor in "
                 f"{np.mean(rf < floor):.0%} of cells")
    keys = [(m, c, fl) for fl in (True, False) for (m, c) in R]
    res, chk = engine([(np.maximum(R[(m, c)][0], floor) if fl else R[(m, c)][0], R[(m, c)][1]) for m, c, fl in keys])
    L += chk
    L += ["", "Effect on the pilot (uniform afforestation, SSP3-7.0, 100 yr, K = 4000 common random numbers):",
          f"  {'model':9s} {'rates':8s} {'floor':5s} {'P(rev)':>7s} {'E[L]':>7s} {'CoaR95':>7s} {'CoES95':>7s} "
          f"{'vs article (SE)':>16s} {'vs cox_paper replay (SE)':>25s}"]
    ix = {k: i for i, k in enumerate(keys)}
    for fl in (True, False):
        art, rep = res[ix[("cox_paper", "plug-in", True)]][0], res[ix[("cox_paper", "replay", fl)]][0]
        for m, c in R:
            Lc, p100 = res[ix[(m, c, fl)]]
            q = np.quantile(Lc, .95)
            L.append(f"  {m:9s} {c:8s} {str(fl):5s} {p100:7.3f} {Lc.mean():7.4f} {q:7.4f} {cc.cvar(Lc):7.4f} "
                     f"{100 * (q / np.quantile(art, .95) - 1):+8.1f}% ({boot_rel(Lc, art):.1f}) "
                     f"{100 * (q / np.quantile(rep, .95) - 1):+15.1f}% ({boot_rel(Lc, rep):.1f})")
    L += ["", f"run time {time.time() - t0:.0f} s"]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "05_xgb_benchmark.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.savez_compressed(os.path.join(OUT, "05_xgb_benchmark.npz"),
                        **{f"rate_{m}_{c}_{k}": R[(m, c)][i] for (m, c) in R for i, k in enumerate(("fire", "other"))},
                        **{f"Lc_{m}_{c}_{fl}": res[ix[(m, c, fl)]][0] for m, c, fl in keys})


if __name__ == "__main__":
    main()
