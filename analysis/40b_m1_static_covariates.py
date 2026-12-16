"""40b - The gradient-boosted hazard of the estimator comparison (05 under the lag convention, 36) with the two M1
covariates of the plan it lacked: stand age and topographic wetness (40a: GFAD v1.1 mean stand age of the 0.5 deg
cell, mean TWI from ETOPO 2022 at 30 arc-seconds). 05_xgb_benchmark.py is loaded and patched by 36 (lag
substitutions for fire); its functions (data, tuning, prediction modes, scores, engine) are used unchanged.
Models (both mechanisms, two-part hazard, cloglog frequency and gamma severity as 05):
  xgb_rich          05's xgb_rich (weather, climate, temperature terms, coordinates, disturbance history)
  +age              xgb_rich + age_mean
  +twi              xgb_rich + twi_mean
  +age+twi          xgb_rich + age_mean + twi_mean
Out of sample: fit 2001-2015, test 2016-2022, the three prediction modes of 05 (conditional, plug-in, replay), with a
cell-block bootstrap (resampling cells, 400 replicates, seed 4002) of the change in log loss and in the MSE skill of
the expected loss against xgb_rich. Effect on CoaR: refit on 2001-2022, per-cell rate = mean in-sample conditional
prediction (05's convention), fire with and without the LANDFIRE floor, through 05's engine (script 131's main model,
K = 4000, seed 131, common random numbers).
GFAD describes 2000-2010 and so postdates part of the training period; for the test years 2016-2022 it is ex ante.
Checks (they can fail): (1) the xgb_rich rows (tuning, scores in the three modes, both mechanisms) equal those of
36's run, out/05_xgb_benchmark_lag.txt, line by line; (2) the engine losses of xgb_rich replay, with and without
the floor, equal 36's out/05_xgb_benchmark_lag.npz exactly; (3) every cell has a TWI and at most 14 cells (those
without a GFAD forest fraction, 40a) lack a stand age.
Usage: python -E -P 40b_m1_static_covariates.py   (after 36 and 40a)
Output: out/40b_m1_static_covariates.txt, .npz
"""
import importlib.util
import os
import sys
import time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = r"D:\download\CoaR\out"
COV = ["age_mean", "twi_mean"]
VARIANTS = {"xgb_rich": [], "+age": ["age_mean"], "+twi": ["twi_mean"], "+age+twi": COV}
NB, SEED = 400, 4002
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m36 = load("m36", os.path.join(HERE, "36_estimators_lag.py"))
m05 = m36.patch05(load("m05", os.path.join(HERE, "05_xgb_benchmark.py")))


def data():
    d = m05.data()
    s = pd.read_csv(os.path.join(OUT, "m1_static_covariates.csv")).set_index("cell")
    for v in COV:
        d[v] = s.loc[d.cell, v].values
    ok3 = bool(s.twi_mean.notna().all() and s.age_mean.isna().sum() <= 14 and len(s) == d.cell.nunique())
    return d, ok3


def fit(d, last):
    """05's fit_models for the xgb_rich variants (same features + the covariates, same tuning)."""
    F, info = {}, {}
    yv = d.year.values
    for mech in ("fire", "other"):
        for name, extra in VARIANTS.items():
            f = m05.feats(mech, True) + extra
            X = d[f].values
            pf, gi = m05.tune_fit(X, d[f"ev_{mech}"].values.astype(float), yv, last, "freq")
            ev = d[f"ev_{mech}"].values == 1
            ps, gs = m05.tune_fit(X[ev], d[f"sev_{mech}"].values[ev], yv[ev], last, "sev")
            F[(mech, name)] = ("xgb", f, pf, ps)
            info[(mech, name)] = (gi, gs)
            print(f"fitted {mech} {name} (last {last}): {gi} {gs}", flush=True)
    return F, info


def boot_cells(cells, ll, se, se0, n, rng):
    """Cell-block bootstrap of log loss and MSE skill: per-cell sums, resampled cells (rows of the weight matrix)."""
    uc, inv = np.unique(cells, return_inverse=True)
    agg = lambda x: np.bincount(inv, weights=x, minlength=len(uc))
    s_ll = {k: agg(v) for k, v in ll.items()}
    s_se = {k: agg(v) for k, v in se.items()}
    s0, cnt = agg(se0), agg(np.ones(len(cells)))
    W = np.stack([np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc)) for _ in range(n)]).astype(float)
    N = W @ cnt
    out = {}
    for k in ll:
        out[k] = dict(ll=(W @ s_ll[k]) / N, mss=1 - (W @ s_se[k]) / (W @ s0))
    return out


def ref_lines():
    """36's lag run: the tuned and score lines of xgb_rich, by section."""
    sec, got = None, {}
    for x in open(os.path.join(OUT, "05_xgb_benchmark_lag.txt"), encoding="utf-8").read().split("\n"):
        if x.startswith(("fire:", "other:")):
            sec = x.split(":")[0]
        if x.startswith("Per-cell") or x.startswith("check:"):
            sec = None
        w = x.split()
        if len(w) > 2 and w[0] == "tuned" and w[2] == "xgb_rich":
            got[("tuned", w[1])] = x
        elif sec and w and w[0] == "xgb_rich" and w[1] in ("conditional", "plug-in", "replay"):
            got[(sec, w[1])] = x
    return got


def main():
    t0 = time.time()
    os.chdir(r"C:\Users\DELL\Desktop\MSD-data\analysis")            # 05's engine reads out/wu/ relative to it
    d, ok3 = data()
    te = d.year.values >= 2016
    tr = ~te
    say(__doc__.split("\n")[0])
    say("")
    s = d.groupby("cell")[COV].first()
    say(f"covariates: age_mean {s.age_mean.min():.1f}-{s.age_mean.max():.1f} yr ({int(s.age_mean.isna().sum())} cells "
        f"missing), twi_mean {s.twi_mean.min():.2f}-{s.twi_mean.max():.2f}")
    W = {v: d.pivot(index="cell", columns="year", values=v).sort_index().values for v in m05.WEATHER}
    F15, hp = fit(d, 2015)
    ref, mine = ref_lines(), {}
    for (mech, name), (gi, gs) in hp.items():
        x = f"  tuned {mech:5s} {name:8s} frequency {gi}, severity {gs}"
        say(x)
        if name == "xgb_rich":
            mine[("tuned", mech)] = x
    dt = d[te]
    rng = np.random.default_rng(SEED)
    boots = {}
    for mech in ("fire", "other"):
        y = dt[f"ev_{mech}"].values
        clim = d.loc[tr, f"ev_{mech}"].mean()
        dte = dt[["cell"]].copy()
        dte["obs"] = dt[f"loss_{mech}"].values
        base = d[tr].groupby("cell")[f"loss_{mech}"].mean().reindex(range(1, 1804)).values
        say("")
        say(f"{mech}: test 2016-2022, models fitted 2001-2015")
        say(f"  {'model':9s} {'mode':11s} {'AUC':>6s} {'BSS':>7s} {'logloss':>8s} | {'rho cells':>9s} "
            f"{'pred/obs':>8s} {'MSE skill':>9s}")
        for lab, mode in m05.MODES:
            ll, se = {}, {}
            for name in VARIANTS:
                p, r = m05.predict(F15[(mech, name)], dt, mode, W, range(2001, 2016))
                sc = m05.scores(y, p, clim)
                ls = m05.loss_scores(dte, r, base)
                x = (f"  {name:9s} {lab:11s} {sc['auc']:6.3f} {sc['bss']:+7.3f} "
                     f"{sc['ll']:8.4f} | {ls['rho']:9.3f} {ls['ratio']:8.2f} {ls['mss']:+9.3f}")
                say(x)
                if name == "xgb_rich":
                    mine[(mech, lab)] = x
                pc = np.clip(p, 1e-9, 1 - 1e-9)
                ll[name] = -(y * np.log(pc) + (1 - y) * np.log(1 - pc))
                se[name] = (r - dte.obs.values) ** 2
            se0 = (base[dte.cell.values - 1] - dte.obs.values) ** 2
            b = boot_cells(dte.cell.values, ll, se, se0, NB, rng)
            boots[(mech, mode)] = b
            say(f"    change against xgb_rich, cell-block bootstrap 90% ({NB}): " + "; ".join(
                f"{k} logloss {np.quantile(b[k]['ll'] - b['xgb_rich']['ll'], .05):+.4f} to "
                f"{np.quantile(b[k]['ll'] - b['xgb_rich']['ll'], .95):+.4f}, MSE skill "
                f"{np.quantile(b[k]['mss'] - b['xgb_rich']['mss'], .05):+.3f} to "
                f"{np.quantile(b[k]['mss'] - b['xgb_rich']['mss'], .95):+.3f}" for k in VARIANTS if k != "xgb_rich"))
    bad1 = [k for k in mine if ref.get(k) != mine[k]]
    ok1 = len(mine) == 8 and not bad1
    F22, _ = fit(d, 2022)
    cellmean = lambda r: pd.Series(r, index=d.index).groupby(d.cell).mean().sort_index().values
    R = {n: tuple(cellmean(m05.predict(F22[(k, n)], d, "cond_own")[1]) for k in ("fire", "other")) for n in VARIANTS}
    floor = np.load(os.path.join(m05.WU, "landfire_hazard.npy")).astype(float)
    floor = np.where(np.isnan(floor), np.nanmedian(floor), floor)
    keys = [(n, fl) for fl in (True, False) for n in VARIANTS]
    res, chk = m05.engine([(np.maximum(R[n][0], floor) if fl else R[n][0], R[n][1]) for n, fl in keys])
    ix = {k: i for i, k in enumerate(keys)}
    z = np.load(os.path.join(OUT, "05_xgb_benchmark_lag.npz"))
    ok2 = all(np.array_equal(res[ix[("xgb_rich", fl)]][0], z[f"Lc_xgb_rich_replay_{fl}"]) for fl in (True, False)) \
        and all(np.array_equal(R["xgb_rich"][i], z[f"rate_xgb_rich_replay_{k}"]) for i, k in enumerate(("fire", "other")))
    from scipy.stats import spearmanr
    say("")
    say("Per-cell annual expected loss rate, fitted on 2001-2022 (pilot mean; Spearman with xgb_rich's rates):")
    for n in VARIANTS:
        say(f"  {n:9s} fire {R[n][0].mean():.2e} (rho {spearmanr(R[n][0], R['xgb_rich'][0])[0]:.3f}), other "
            f"{R[n][1].mean():.2e} (rho {spearmanr(R[n][1], R['xgb_rich'][1])[0]:.3f})")
    say("")
    say("Effect on the pilot (uniform afforestation, SSP3-7.0, 100 yr, K = 4000 common random numbers):")
    say(f"  {'model':9s} {'floor':5s} {'P(rev)':>7s} {'E[L]':>7s} {'CoaR95':>7s} {'CoES95':>7s} {'vs xgb_rich (SE)':>17s}")
    for fl in (True, False):
        ref_l = res[ix[("xgb_rich", fl)]][0]
        for n in VARIANTS:
            Lc, p100 = res[ix[(n, fl)]]
            q = np.quantile(Lc, .95)
            say(f"  {n:9s} {str(fl):5s} {p100:7.3f} {Lc.mean():7.4f} {q:7.4f} {m05.cc.cvar(Lc):7.4f} "
                f"{100 * (q / np.quantile(ref_l, .95) - 1):+9.1f}% ({m05.boot_rel(Lc, ref_l):.1f})")
    say("")
    say(f"check (1) xgb_rich tuning and scores equal 36's lag run, {len(mine)} lines: {'PASS' if ok1 else 'FAIL'}"
        + (f" (differ: {bad1})" if bad1 else ""))
    say(f"check (2) xgb_rich engine losses and rates equal 36's npz: {'PASS' if ok2 else 'FAIL'}")
    say(f"check (3) covariates complete (TWI every cell, at most 14 cells without age): {'PASS' if ok3 else 'FAIL'}")
    ok = ok1 and ok2 and ok3
    say("all checks PASS" if ok else "CHECKS FAILED")
    say(f"run time {time.time() - t0:.0f} s")
    open(os.path.join(OUT, "40b_m1_static_covariates.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
    np.savez_compressed(os.path.join(OUT, "40b_m1_static_covariates.npz"),
                        **{f"rate_{n}_{k}": R[n][i] for n in VARIANTS for i, k in enumerate(("fire", "other"))},
                        **{f"Lc_{n}_{fl}": res[ix[(n, fl)]][0] for n, fl in keys})
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
