"""05c - Fair comparison: parametric Cox with disturbance history (cox_hist) against xgb_rich, and the direction of
the history effect.
cox_hist  INLA model of 05b (cox_m1 'mediated' + history z = log10(1 + 1e4 h): h1, h3, hc of fire and other)
histcell  cox_hist + cell iid effect (frailty); comparing the history coefficients of cox_hist and histcell separates
          'burned cells are fire-prone cells' (coefficient absorbed by the cell effect) from dependence over time
          within a cell (coefficient remains: > 0 persistence, < 0 depletion of fuel or canopy). The lag of an outcome
          with a random cell effect and no initial-condition model is biased (towards persistence, usually), so
          the histcell coefficients are a diagnostic, not an estimate.
Out of sample (fit 2001-2015, test 2016-2022) and the CoaR engine as in 05_xgb_benchmark.py; cox_paper and xgb_rich
results are taken from that run (same data, same engine seed, so the engine random numbers are common).
Output: out/05c_cox_history.txt
"""
import importlib.util
import os
import time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("m05", os.path.join(HERE, "05_xgb_benchmark.py"))
m05 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m05)
cc, OUT, WU = m05.cc, m05.OUT, m05.WU
ZH = ["z" + h for h in m05.HIST]


def terms(resp, sp, last):
    t = os.path.join(OUT, f"m1_{resp}_{sp}" + ("" if last == 2022 else f"_{last}"))
    fx = pd.read_csv(t + "_fixed.csv").set_index("name")
    u = pd.read_csv(t + "_u.csv").sort_values("cell").u.values
    ye = pd.read_csv(t + "_year.csv").set_index("year").y
    beta = {v: fx.loc[v, "mean"] for v in fx.index if v in m05.STATIC + m05.WEATHER + ZH}
    return (fx.loc["b0", "mean"], u, beta, ye), fx


def main():
    t0 = time.time()
    d = m05.data()
    for h in m05.HIST:
        d["z" + h] = np.log10(1 + 1e4 * d[h])
    te = d.year.values >= 2016
    tr = ~te
    dt = d[te]
    W = {v: d.pivot(index="cell", columns="year", values=v).sort_index().values for v in m05.WEATHER}
    L = [__doc__.split("\n")[0], ""]

    # history coefficients
    L += ["History coefficients (posterior mean [95% interval]; per unit of z = log10(1 + 1e4 h), 2001-2022 fits):",
          f"  {'response':10s} {'term':10s} {'cox_hist':>24s} {'+ cell frailty':>24s}"]
    for resp in ("ev_fire", "sev_fire", "ev_other", "sev_other"):
        _, fa = terms(resp, "hist", 2022)
        _, fb = terms(resp, "histcell", 2022)
        for v in ZH:
            s = lambda f: f"{f.loc[v, 'mean']:+.3f} [{f.loc[v, 'q025']:+.3f}, {f.loc[v, 'q975']:+.3f}]"
            L.append(f"  {resp:10s} {v:10s} {s(fa):>24s} {s(fb):>24s}")
        pv = lambda f, k: f.loc[k, "mean"] ** -0.5 if k in f.index else np.nan
        L.append(f"  {resp:10s} sd: year {pv(fa, 'Precision for year'):.2f} -> {pv(fb, 'Precision for year'):.2f}, "
                 f"cell frailty {pv(fb, 'Precision for cell'):.2f}; SPDE sd {fa.loc['Stdev for u', 'mean']:.2f} -> "
                 f"{fb.loc['Stdev for u', 'mean']:.2f}; mlik {fa.loc['mlik', 'mean']:.0f} -> {fb.loc['mlik', 'mean']:.0f}")
    L.append("")

    # out of sample
    F15 = {k: ("inla", terms(f"ev_{k}", "hist", 2015)[0], terms(f"sev_{k}", "hist", 2015)[0]) for k in ("fire", "other")}
    for mech in ("fire", "other"):
        y = dt[f"ev_{mech}"].values
        clim = d.loc[tr, f"ev_{mech}"].mean()
        dte = dt[["cell"]].copy()
        dte["obs"] = dt[f"loss_{mech}"].values
        base = d[tr].groupby("cell")[f"loss_{mech}"].mean().reindex(range(1, 1804)).values
        ob = dte.groupby("cell").obs.mean().sort_index().values
        L += [f"{mech}, out of sample 2016-2022, cox_hist:",
              f"  {'mode':11s} {'AUC':>6s} {'BSS':>7s} {'logloss':>8s} | {'rho cells':>9s} {'pred/obs':>8s} {'MSE skill':>9s}"]
        for lab, mode in m05.MODES:
            p, r = m05.predict(F15[mech], dt, mode, W, range(2001, 2016))
            sc, ls = m05.scores(y, p, clim), m05.loss_scores(dte, r, base)
            L.append(f"  {lab:11s} {sc['auc']:6.3f} {sc['bss']:+7.3f} {sc['ll']:8.4f} | {ls['rho']:9.3f} "
                     f"{ls['ratio']:8.2f} {ls['mss']:+9.3f}")
            if mode == "replay":
                pr = pd.Series(r, index=dt.index).groupby(dt.cell).mean().sort_index().values
                q = np.minimum((np.argsort(np.argsort(pr)) * 5) // len(pr), 4)
                tot = ob.sum() / pr.sum()
                cal = " ".join(f"{ob[q == k].sum() / pr[q == k].sum() / tot:.2f}" for k in range(5))
        L += [f"  calibration by quintile of the predicted cell rate (replay, Q1..Q5, 1 = calibrated): {cal}", ""]

    # CoaR engine
    z = np.load(os.path.join(OUT, "05_xgb_benchmark.npz"))
    R = {("cox_paper", "plug-in"): (z["rate_cox_paper_plug-in_fire"], z["rate_cox_paper_plug-in_other"]),
         ("cox_paper", "replay"): (z["rate_cox_paper_replay_fire"], z["rate_cox_paper_replay_other"]),
         ("xgb_rich", "replay"): (z["rate_xgb_rich_replay_fire"], z["rate_xgb_rich_replay_other"])}
    cellmean = lambda r: pd.Series(r, index=d.index).groupby(d.cell).mean().sort_index().values
    F22 = {k: ("inla", terms(f"ev_{k}", "hist", 2022)[0], terms(f"sev_{k}", "hist", 2022)[0]) for k in ("fire", "other")}
    R[("cox_hist", "replay")] = tuple(cellmean(m05.predict(F22[k], d, "cond_own")[1]) for k in ("fire", "other"))
    floor = np.load(os.path.join(WU, "landfire_hazard.npy")).astype(float)
    floor = np.where(np.isnan(floor), np.nanmedian(floor), floor)
    obs = {k: d.groupby("cell")[f"loss_{k}"].mean().sort_index().values for k in ("fire", "other")}
    from scipy.stats import spearmanr
    L.append("Per-cell rates, fitted on 2001-2022 (pilot mean; Spearman with the observed cell mean; share of cells "
             "below the LANDFIRE floor):")
    for (m, c), (rf, ro) in R.items():
        L.append(f"  {m:9s} {c:8s} fire {rf.mean():.2e} (rho {spearmanr(rf, obs['fire'])[0]:.3f}, below floor "
                 f"{np.mean(rf < floor):.0%}), other {ro.mean():.2e} (rho {spearmanr(ro, obs['other'])[0]:.3f})")
    keys = [(m, c, fl) for fl in (True, False) for (m, c) in R]
    res, chk = m05.engine([(np.maximum(R[(m, c)][0], floor) if fl else R[(m, c)][0], R[(m, c)][1]) for m, c, fl in keys])
    ix = {k: i for i, k in enumerate(keys)}
    old = {k: z[f"Lc_{k[0]}_{k[1]}_{k[2]}"] for k in keys if f"Lc_{k[0]}_{k[1]}_{k[2]}" in z}
    same = max(np.abs(res[ix[k]][0] - v).max() for k, v in old.items())
    L += chk + [f"check: engine losses of the cases shared with 05 identical (max abs diff {same:.1e})", "",
                "Effect on the pilot (uniform afforestation, SSP3-7.0, 100 yr, K = 4000 common random numbers):",
                f"  {'model':9s} {'rates':8s} {'floor':5s} {'P(rev)':>7s} {'E[L]':>7s} {'CoaR95':>7s} {'CoES95':>7s} "
                f"{'vs article (SE)':>16s} {'vs cox_paper replay (SE)':>25s}"]
    for fl in (True, False):
        art, rep = res[ix[("cox_paper", "plug-in", True)]][0], res[ix[("cox_paper", "replay", fl)]][0]
        for m, c in R:
            Lc, p100 = res[ix[(m, c, fl)]]
            q = np.quantile(Lc, .95)
            L.append(f"  {m:9s} {c:8s} {str(fl):5s} {p100:7.3f} {Lc.mean():7.4f} {q:7.4f} {cc.cvar(Lc):7.4f} "
                     f"{100 * (q / np.quantile(art, .95) - 1):+8.1f}% ({m05.boot_rel(Lc, art):.1f}) "
                     f"{100 * (q / np.quantile(rep, .95) - 1):+15.1f}% ({m05.boot_rel(Lc, rep):.1f})")
    L += ["", f"run time {time.time() - t0:.0f} s"]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "05c_cox_history.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
