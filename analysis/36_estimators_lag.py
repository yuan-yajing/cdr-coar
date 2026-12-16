"""36 - The estimator comparison (05, 05b, 05c: out-of-sample skill, calibration, century tail by estimator,
history coefficients) under the fire-temperature convention lag, the article's convention since 2026-12-14.
Nothing existing is edited: 05_xgb_benchmark.py and 05c_cox_history.py are loaded and run unchanged
with these substitutions, all for fire only (other disturbance stays cur, as in the lag chain 33):
  data      fire's tclim, treg, tloc are the booking-weighted (25b) columns of out/r_pilot.csv (26b), added as
            tclim_L, treg_L, tloc_L next to the cur columns; the XGBoost models of fire use them in place of the cur
            columns, and the weather anomalies set to 0 (plug-in) or replayed include them
  cox_m1    fire: 30a's pilot lag 'mediated' fits (m1r_pilot_lag_<resp>_mediated[_2015]), the fits of the lag chain
  cox_hist  fire: 36_cox_hist_fit_lag.R (05b_cox_hist_fit.R with the lag columns; same mesh, priors, history terms)
  writes    every output gets '_lag' (33_lag_chain.redirect); 05c reads 05's lag npz
Checks: (1) prepare: the cur columns of r_pilot.csv equal m1_pacific.csv's (same cells, years, fwi, sm, losses,
treg, tloc, tclim); (2) 05: the rows that do not involve fire temperature (all of cox_paper; other disturbance of
every model) equal the cur run's out/05_xgb_benchmark.txt line by line; (3) 05c: its own check that the engine
losses of the cases shared with 05 are identical (against the lag npz).
Run 1 (2026-12-14) failed check (2): 10 lines of the XGBoost models of other disturbance differed. Cause: 05's
feats() reads the module's STATIC at run time, so the extended STATIC (with tclim_L) added tclim_L to every model's
features (other's, and a second copy for fire); unpatched 05 reproduces the cur tuning (746 rounds, run twice).
Fixed by dropping the _L names from 05's list before the fire substitution; 05 and 05c rerun.
Usage: python -E -P 36_estimators_lag.py prepare | 05 | 05c   (between prepare and 05c: the six R fits of fire,
       Rscript 36_cox_hist_fit_lag.R <ev_fire|sev_fire> <hist|histcell> [2015])
Output: out/m1_pacific_hist_lag.csv; out/05_xgb_benchmark_lag.{txt,npz}; out/05c_cox_history_lag.txt; m1lag_* fits
"""
import importlib.util
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = r"D:\download\CoaR\out"
LAGV = {"tclim": "tclim_L", "treg": "treg_L", "tloc": "tloc_L"}
RT = dict(float_precision="round_trip")


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def lag_columns(d):
    """Add tclim_L, treg_L, tloc_L (fire, booking-weighted) to a frame with cell, year; check (1)."""
    r = pd.read_csv(os.path.join(OUT, "r_pilot.csv"), **RT)
    keep = ["cell", "year", "fwi", "sm", "ev_fire", "ev_other", "sev_fire", "sev_other", "fwic", "smc", "treg",
            "treg1", "tloc", "tclim"]
    m = d[["cell", "year"]].merge(r[keep + [v + "_lag" for v in LAGV]], on=["cell", "year"], how="left",
                                  validate="1:1", suffixes=("", "_r"))
    assert len(m) == len(d) and m[[v + "_lag" for v in LAGV]].notna().all().all()
    for v in keep[2:]:
        if v in d:
            a, b = d[v].values, m[v].values
            same = np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])
            assert same, f"check (1): {v} differs between m1_pacific and r_pilot"
    for v, w in LAGV.items():
        d[w] = m[v + "_lag"].values
    return d


M33 = load("m33", os.path.join(HERE, "33_lag_chain.py"))
READS = {"05_xgb_benchmark.npz": "05_xgb_benchmark_lag.npz"}


def patch05(m05):
    """Apply the lag substitutions to a loaded 05 module (05c loads its own copy of 05)."""
    M33.redirect(m05, READS)
    base_data, base_feats, base_terms = m05.data, m05.feats, m05.inla_terms
    W0, S0 = list(m05.WEATHER), list(m05.STATIC)
    m05.WEATHER = W0 + ["treg_L", "tloc_L"]
    m05.STATIC = S0 + ["tclim_L"]

    def data():
        return lag_columns(base_data())

    def feats(mech, rich):
        f = [v for v in base_feats(mech, rich) if not v.endswith("_L")]   # 05's feats reads STATIC at run time
        return [LAGV.get(v, v) for v in f] if mech == "fire" else f

    def inla_terms(model, resp, last):
        if not (model == "cox_m1" and resp.endswith("_fire")):
            return base_terms(model, resp, last)
        t = os.path.join(OUT, f"m1r_pilot_lag_{resp}_mediated" + ("" if last == 2022 else f"_{last}"))
        fx = pd.read_csv(t + "_fixed.csv").set_index("name")
        u = pd.read_csv(t + "_u.csv").sort_values("cell").u.values
        ye = pd.read_csv(t + "_year.csv").set_index("year").y
        beta = {LAGV.get(v, v): fx.loc[v, "mean"] for v in fx.index if v in S0 + W0}
        return fx.loc["b0", "mean"], u, beta, ye

    m05.data, m05.feats, m05.inla_terms = data, feats, inla_terms
    m05.__doc__ = m05.__doc__.replace("33_lag_chain.py]", "36_estimators_lag.py]")
    return m05


def patch05c(m5c):
    patch05(m5c.m05)
    M33.redirect(m5c, READS)
    base_terms = m5c.terms
    S0 = [v for v in m5c.m05.STATIC if not v.endswith("_L")]
    W0 = [v for v in m5c.m05.WEATHER if not v.endswith("_L")]

    def terms(resp, sp, last):
        if not resp.endswith("_fire"):
            return base_terms(resp, sp, last)
        t = os.path.join(OUT, f"m1lag_{resp}_{sp}" + ("" if last == 2022 else f"_{last}"))
        fx = pd.read_csv(t + "_fixed.csv").set_index("name")
        u = pd.read_csv(t + "_u.csv").sort_values("cell").u.values
        ye = pd.read_csv(t + "_year.csv").set_index("year").y
        beta = {LAGV.get(v, v): fx.loc[v, "mean"] for v in fx.index if v in S0 + W0 + m5c.ZH}
        return (fx.loc["b0", "mean"], u, beta, ye), fx

    m5c.terms = terms
    m5c.__doc__ = m5c.__doc__.replace("33_lag_chain.py]", "36_estimators_lag.py]")
    return m5c


def prepare():
    d = pd.read_csv(os.path.join(OUT, "m1_pacific_hist.csv"), **RT)
    d = lag_columns(d)
    p = os.path.join(OUT, "m1_pacific_hist_lag.csv")
    assert not os.path.exists(p), f"{p} exists"
    d.to_csv(p, index=False, float_format="%.17g")
    for v, w in LAGV.items():
        print(f"  {v}: cur sd {d[v].std():.3f}, lag sd {d[w].std():.3f}, correlation {np.corrcoef(d[v], d[w])[0, 1]:.3f}")
    print("check (1) the cur columns of r_pilot.csv equal m1_pacific's: PASS; written", p)


def compare05():
    """Check (2): lines without fire temperature equal the cur run's."""
    a = set(open(os.path.join(OUT, "05_xgb_benchmark.txt"), encoding="utf-8").read().split("\n"))
    b = open(os.path.join(OUT, "05_xgb_benchmark_lag.txt"), encoding="utf-8").read().split("\n")
    sec, bad, n = None, [], 0
    for x in b:
        if x.startswith(("fire:", "other:", "check:", "Per-cell")):
            sec = x.split(":")[0].split()[0]
        w = x.split()
        if not w or w[0] in ("model", "Q1"):
            continue
        # cox_paper everywhere; every row of the other-disturbance block; the tuning of other
        if w[0] == "cox_paper" or sec == "other" or (w[0] == "tuned" and w[1] == "other"):
            n += 1
            if x not in a:
                bad.append(x)
    return n, bad


def main(mode):
    os.chdir(r"C:\Users\DELL\Desktop\MSD-data\analysis")            # 05's engine reads out/wu/ relative to it
    if mode == "prepare":
        return prepare()
    if mode == "05":
        m05 = patch05(load("m05", os.path.join(HERE, "05_xgb_benchmark.py")))
        m05.main()
        n, bad = compare05()
        print(f"check (2) lines without fire temperature equal the cur run's: {n} compared, {len(bad)} differ -> "
              f"{'PASS' if not bad and n > 0 else 'FAIL'}")
        for x in bad[:20]:
            print("   differs:", x)
        return 0 if (not bad and n > 0) else 1
    if mode == "05c":
        m5c = patch05c(load("m05c", os.path.join(HERE, "05c_cox_history.py")))
        m5c.main()
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else ""))
