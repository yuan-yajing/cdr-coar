"""34c - The drought term of the plan's Eq. (11) for the pilot. Nothing existing is edited.

Eq. (11) puts a standardized drought index D next to temperature in the hazard. The article's century CoaR (09) moves
temperature only: its 'mediated' fits carry the fire-weather and soil-moisture anomalies fwi, sm (frequency part) and
the replay keeps them at their 2001-2022 values. Everything below runs on 09's inputs (LANDFIRE floor base rates,
SSP3-7.0, 30b's pilot warming, main engine of CDR 131 through 34_common.engine_many, K = 4000, seed 131).
 A  the drought path the replay leaves out, conventions cur and lag
    A1 'total' fits (26c: temperature terms only) as a century response next to 'mediated' (30a)
    A2 slope of the yearly pilot mean of fwi, sm and D on treg (22 years, OLS, HC1 se): raw series for the
       interannual response; with a linear year term (= detrended series) for the detrended response, whose fit
       has the trend
    A3 century CoaR95 with fwi + b_fwi dT and sm + b_sm dT added to treg + dT in the replay
 B  Eq. (11) with the plan's index, convention cur
    fit 'eq11' (34c_m1_eq11.R): temperature terms + fwic + smc + D in frequency and severity, D = SPEI-12 of September
    (34c_prepare.py); cases: treg + dT alone; with D + dD (CMIP6 multi-model mean, baseline-adjusted); with the
    unadjusted dD; with D + b_D dT (D's observed co-movement with treg in place of CMIP6)
Per-K response = log(median far multiplier) / far warming (30b's column).
Interface checks: (1) the replays of 'mediated' and 'medtrend' reproduce 30b's pilot multipliers exactly (30b's replay
plus a D column, which those fits do not use); (2) the process case and the cur/lag interannual and detrended cases
reproduce 30b's Lc exactly; (3) the eq11 fits use as many cell-years as the mediated fits.
Output: out/34c_drought.txt, out/34c_drought.npz
"""
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
c34 = __import__("importlib").import_module("34_common")
m30, m05, OUT = c34.m30, c34.m05, c34.OUT
VARS = m05.WEATHER + ["spei"]
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def terms(conv, spec, resp):
    t = os.path.join(OUT, f"m1r_pilot_{conv}_{resp}_{spec}")
    fx = pd.read_csv(t + "_fixed.csv").set_index("name")
    u = pd.read_csv(t + "_u.csv").sort_values("cell").u.values
    ye = pd.read_csv(t + "_year.csv").set_index("year").y
    beta = {v: fx.loc[v, "mean"] for v in fx.index if v in m05.STATIC + VARS + ["trend"]}
    return (fx.loc["b0", "mean"], u, beta, ye), fx


def replay(conv, spec, rows, W, add):
    """30b.replay_r for the pilot with D among the weather columns; add = constant shifts {column: value}."""
    te, ts = terms(conv, spec, "ev_fire")[0], terms(conv, spec, "sev_fire")[0]
    ci = rows.cell.values - 1
    Z = rows.copy()
    P, R = 0.0, 0.0
    for tau in range(2001, 2023):
        for v in VARS:
            Z[v] = W[v][ci, tau - 2001]
        Z["trend"] = (tau - 2011.5) / 10
        Z["tclim"] = rows["tclim"].values
        for v, a in add.items():
            Z[v] = Z[v] + a
        p = m05.inla_eval(te, Z, m05.cll, tau)
        P, R = P + p, R + p * m05.inla_eval(ts, Z, np.exp, tau)
    return R / 22


def ols(y, x, trend):
    """Slope of y on x (with a linear year term if trend), HC1 se."""
    n = len(y)
    X = np.column_stack([np.ones(n), x] + ([np.arange(n) - (n - 1) / 2] if trend else []))
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    V = XtXi @ (X.T * e ** 2) @ X @ XtXi * n / (n - X.shape[1])
    return b[1], np.sqrt(V[1, 1])


def main():
    t0 = time.time()
    I = c34.inputs("pilot")
    w = I["w"]
    say(__doc__.split("\n")[0])
    say(f"pilot fire-season warming 2035 {w['near']:.3f} K, 2085 {w['far']:.3f} K")
    sp = pd.read_csv(os.path.join(OUT, "34c_spei_pilot.csv"))
    dD = np.load(os.path.join(OUT, "34c_dD.npz"))
    W_sp = sp.pivot(index="cell", columns="year", values="spei").sort_index().values
    ref = np.load(os.path.join(OUT, "30b_century_region_pilot.npz"))
    d = pd.read_csv(os.path.join(OUT, "r_pilot.csv"), float_precision="round_trip").merge(sp, on=["cell", "year"])
    say("")
    say("A1/B coefficients (posterior mean [95%]), frequency | severity")
    for conv, spec in (("cur", "total"), ("cur", "mediated"), ("cur", "eq11"), ("lag", "total"), ("lag", "mediated")):
        s = []
        for resp in ("ev_fire", "sev_fire"):
            fx = terms(conv, spec, resp)[1]
            s.append("  ".join(f"{v} {fx.loc[v, 'mean']:+.3f} [{fx.loc[v, 'q025']:+.3f},{fx.loc[v, 'q975']:+.3f}]"
                               for v in ("treg", "fwi", "sm", "spei") if v in fx.index))
        say(f"  {conv} {spec:8s} n {int(terms(conv, spec, 'ev_fire')[1].loc['n', 'mean'])}: {s[0]} | {s[1]}")
    n_e = [int(terms("cur", sp_, "ev_fire")[1].loc["n", "mean"]) for sp_ in ("mediated", "eq11")]
    n_s = [int(terms("cur", sp_, "sev_fire")[1].loc["n", "mean"]) for sp_ in ("mediated", "eq11")]
    chk3 = n_e[0] == n_e[1] and n_s[0] == n_s[1]
    say("")
    say("A2 slope of the yearly pilot mean on treg, per K (HC1 se)")
    b = {}
    for conv in ("cur", "lag"):
        yr = d.groupby("year")[["fwi", "sm", "spei", f"treg_{conv}"]].mean().sort_index()
        for v in ("fwi", "sm", "spei"):
            for tr in (False, True):
                b[(conv, v, tr)] = ols(yr[v].values, yr[f"treg_{conv}"].values, tr)
            say(f"  {conv} {v:4s} raw {b[(conv, v, False)][0]:+.3f} ({b[(conv, v, False)][1]:.3f})   "
                f"detrended {b[(conv, v, True)][0]:+.3f} ({b[(conv, v, True)][1]:.3f})")
    # cases
    cases, lab, mults = [(I["base"][c34.FLOOR], I["base_o"], I["fn"], I["ff"])], ["process"], {}
    chk1 = True
    for conv in ("cur", "lag"):
        rows, W = m30.panel("pilot", conv)
        rows = rows.merge(sp[sp.year == 2022][["cell", "spei"]], on="cell")
        W["spei"] = W_sp
        lst = [("total", "total", lambda k: {}), ("interannual", "mediated", lambda k: {}),
               ("interannual + fwi/sm co-movement", "mediated",
                lambda k: {"fwi": b[(conv, "fwi", False)][0] * w[k], "sm": b[(conv, "sm", False)][0] * w[k]}),
               ("detrended", "medtrend", lambda k: {}),
               ("detrended + fwi/sm co-movement", "medtrend",
                lambda k: {"fwi": b[(conv, "fwi", True)][0] * w[k], "sm": b[(conv, "sm", True)][0] * w[k]})]
        if conv == "cur":
            lst += [("eq11: temperature only", "eq11", lambda k: {}),
                    ("eq11: + CMIP6 dD", "eq11", lambda k: {"spei": dD[k]}),
                    ("eq11: + CMIP6 dD unadjusted", "eq11", lambda k: {"spei": dD[k + "_unadj"]}),
                    ("eq11: + D co-movement", "eq11", lambda k: {"spei": b[(conv, "spei", False)][0] * w[k]})]
        for nm, spec, extra in lst:
            r0 = replay(conv, spec, rows, W, {})
            mn = replay(conv, spec, rows, W, {"treg": w["near"], **extra("near")}) / r0
            mf = replay(conv, spec, rows, W, {"treg": w["far"], **extra("far")}) / r0
            key = f"{conv}|{nm}"
            mults[key] = np.vstack([mn, mf])
            if nm in ("interannual", "detrended"):
                same = np.array_equal(mults[key], ref[f"mult|pilot|{conv}_{nm}"])
                chk1 &= same
            cases.append((I["base"][c34.FLOOR], I["base_o"], mn, mf))
            lab.append(key)
        if conv == "cur":
            r0 = replay(conv, "eq11", rows, W, {})
            dz = replay(conv, "eq11", rows, W, {"spei": -1.0}) / r0
            say(f"\nB rate response to 1 z drier D (eq11 replay): median x{np.median(dz):.3f}, p10 {np.quantile(dz, .1):.3f}, "
                f"p90 {np.quantile(dz, .9):.3f}; CMIP6 dD 2085 pilot mean {dD['far'].mean():+.2f} z")
    say(f"\nreplays done ({time.time() - t0:.0f} s); engine on {len(cases)} cases")
    res, _ = c34.engine_many(I, cases, log=say)
    q = {k: c34.coar(Lc) for k, (Lc, _) in zip(lab, res)}
    chk2 = np.array_equal(res[0][0], ref[f"Lc|pilot|{c34.FLOOR}|-|process"]) and all(
        np.array_equal(res[lab.index(f"{cv}|{nm}")][0], ref[f"Lc|pilot|{c34.FLOOR}|{cv}|{nm}"])
        for cv in ("cur", "lag") for nm in ("interannual", "detrended"))
    say("")
    say(f"  {'case':42s} {'near med':>8s} {'far med':>8s} {'per K':>6s} {'P(rev)':>7s} {'CoaR95':>7s} {'vs process':>10s} "
        f"{'vs 09 response':>14s}")
    for k, (Lc, p) in zip(lab, res):
        mn, mf = (I["fn"], I["ff"]) if k == "process" else mults[k]
        base = None if k == "process" else q[k.split("|")[0] + ("|detrended" if "detrended" in k else "|interannual")]
        say(f"  {k:42s} {np.median(mn):8.2f} {np.median(mf):8.2f} {np.log(np.median(mf)) / w['far']:6.3f} {p:7.3f} "
            f"{q[k]:7.4f} {100 * (q[k] / q['process'] - 1):+9.1f}% " + ("" if base is None else f"{100 * (q[k] / base - 1):+13.1f}%"))
    say("")
    say(f"check (1) mediated/medtrend replays equal 30b's multipliers exactly: {'PASS' if chk1 else 'FAIL'}")
    say(f"check (2) process, interannual, detrended Lc equal 30b's exactly: {'PASS' if chk2 else 'FAIL'}")
    say(f"check (3) eq11 fits on the mediated fits' cell-years (ev {n_e}, sev {n_s}): {'PASS' if chk3 else 'FAIL'}")
    say(f"run time {time.time() - t0:.0f} s")
    np.savez(os.path.join(OUT, "34c_drought.npz"), labels=np.array(lab), **{f"mult|{k}": v for k, v in mults.items()},
             **{f"Lc|{k}": Lc for k, (Lc, _) in zip(lab, res)})
    with open(os.path.join(OUT, "34c_drought.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")
    return 0 if (chk1 and chk2 and chk3) else 1


if __name__ == "__main__":
    sys.exit(main())
