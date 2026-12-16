"""34b2 - Checks (1) and (2) of 34b revisited. Nothing in 34b or its outputs is changed.

What failed in 34b (cur and lag, S = 200): (2) the 200 draws of the severity intercept b0 of 'medtrend' sit 4.9 Monte
Carlo se (0.35 posterior sd) above the posterior mean, in both conventions (same random numbers, seed 134); (1) lag
only: 34a's refit of medtrend sev_fire differs from 30a's by 0.070 posterior sd on smc (tolerance 0.05).
Diagnostic 34b_diag_b0.R (a new fit of cur medtrend sev_fire): 2000 draws with seed 135 sit +0.69 MC se from the
posterior mean; 200 draws with seed 134 sit +4.9 MC se again. So the offset belongs to the seed-134 draw set, not to
the fit or to the centring of the sampler. Why that draw set is off was not traced.
Why it cannot reach 34b's numbers: the multiplier of cell i is r_i(dT) / r_i(0), r_i = mean_tau p_i,tau s_i,tau,
s = exp(b0 + u_i + beta . z + y_tau). Severity terms that are the same for every tau and every dT (b0, u_i, fwic, smc,
and a common shift of all y_tau) multiply numerator and denominator alike and cancel. Severity tclim does not cancel
(space-for-time shifts tclim), nor do treg, tloc, trend or the year effects relative to each other.
Tests (they can fail):
 (a) the cancellation, numerically: the replay with severity b0, fwic, smc and all y_tau shifted by 0.1 and u by a
     random field (sd 0.1) gives the same multipliers for the four responses (relative 1e-12), both conventions
 (b) 34b's checks (1) and (2), same tolerances (0.05 posterior sd; 4 MC se and 20% sd), on the parameters that reach
     the multipliers: every frequency fixed effect; severity tclim, treg, tloc, trend
 (c) new: the year effects of the eight fits, sample mean against 34a's posterior mean in MC se (sample sd / sqrt S),
     4 MC se; severity year effects taken relative to their mean over the years (22 x 8 = 176 tests)
Output: out/34b2_checks.txt
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
b34 = __import__("importlib").import_module("34b_coar_uncertainty")
C, m30, OUT, POST = b34.C, b34.m30, b34.OUT, b34.POST
CASES, SPEC = b34.CASES, b34.SPEC
CANCEL = ("b0", "fwic", "smc")
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def main():
    say(__doc__.split("\n")[0])
    I = C.inputs("pilot")
    w = I["w"]
    ok_a, ok_b, ok_c = True, True, True
    rng = np.random.default_rng(1341)
    for conv in ("cur", "lag"):
        rows, W = m30.panel("pilot", conv)
        g, _ = m30.trend_per_decade("pilot", conv, I["lat"], I["lon"])
        shift = {"interannual": {"treg": 1}, "detrended": {"treg": 1}, "trend-implied": {"treg": 1, "trend": 1 / g},
                 "space-for-time": {"tclim": 1}}
        dmax = 0.0
        for spec in ("mediated", "medtrend"):
            te = m30.terms_r("pilot", conv, spec, "ev_fire")[0]
            b0, u, beta, ye = m30.terms_r("pilot", conv, spec, "sev_fire")[0]
            beta2 = {v: beta[v] + (0.1 if v in CANCEL else 0.0) for v in beta}
            ts2 = (b0 + 0.1, u + 0.1 * rng.standard_normal(len(u)), beta2, ye + 0.1)
            for nm in [c for c in CASES if SPEC[c] == spec]:
                for k in ("near", "far"):
                    a = {v: f * w[k] for v, f in shift[nm].items()}
                    m1 = b34.replay(te, (b0, u, beta, ye), rows, W, lambda t, a=a: a) / b34.replay(te, (b0, u, beta, ye), rows, W, lambda t: {})
                    m2 = b34.replay(te, ts2, rows, W, lambda t, a=a: a) / b34.replay(te, ts2, rows, W, lambda t: {})
                    dmax = max(dmax, float(np.max(np.abs(m2 / m1 - 1))))
        ok_a &= dmax < 1e-12
        say(f"(a) {conv}: severity b0, fwic, smc, u, common year shift -> multipliers, max relative change {dmax:.1e} "
            f"-> {'PASS' if dmax < 1e-12 else 'FAIL'}")
        w1, w2, w3 = (0.0, ""), (0.0, ""), (0.0, "")
        for spec in ("mediated", "medtrend"):
            for resp in ("ev_fire", "sev_fire"):
                t = os.path.join(POST, f"m1p_pilot_{conv}_{resp}_{spec}")
                a = pd.read_csv(t + "_fixed.csv").set_index("name")
                b = pd.read_csv(os.path.join(OUT, f"m1r_pilot_{conv}_{resp}_{spec}_fixed.csv")).set_index("name")
                F = pd.read_csv(t + "_sfixed.csv")
                sev = resp.startswith("sev")
                for v in F.columns:
                    if sev and v in CANCEL:
                        continue
                    z1 = abs(a.loc[v, "mean"] - b.loc[v, "mean"]) / b.loc[v, "sd"]
                    mc = abs(F[v].mean() - a.loc[v, "mean"]) / (a.loc[v, "sd"] / np.sqrt(len(F)))
                    sr = abs(F[v].std(ddof=1) / a.loc[v, "sd"] - 1)
                    w1 = max(w1, (z1, f"{spec} {resp} {v}"))
                    w2 = max(w2, (max(mc / b34.TOL_MC, sr / b34.TOL_SDR), f"{spec} {resp} {v}: {mc:.1f} MC se, sd ratio {1 + sr:.2f}"))
                    ok_b &= z1 <= b34.TOL_SD and mc <= b34.TOL_MC and sr <= b34.TOL_SDR
                Yd = pd.read_csv(t + "_syear.csv")
                yrs = sorted(int(c) for c in Yd.columns)
                Y = Yd[[str(c) for c in yrs]].values
                y0 = pd.read_csv(t + "_year.csv").set_index("year").y.loc[yrs].values
                if sev:
                    Y, y0 = Y - Y.mean(1, keepdims=True), y0 - y0.mean()
                z = np.abs(Y.mean(0) - y0) / (Y.std(0, ddof=1) / np.sqrt(len(Y)))
                j = int(np.argmax(z))
                w3 = max(w3, (float(z[j]), f"{spec} {resp} year {yrs[j]}: {z[j]:.1f} MC se"))
                ok_c &= bool(np.all(z <= b34.TOL_MC))
        say(f"(b) {conv}: (1) worst {w1[1]} {w1[0]:.3f} posterior sd; (2) worst {w2[1]}")
        say(f"(c) {conv}: year effects, worst {w3[1]}")
    say(f"(a) {'PASS' if ok_a else 'FAIL'}   (b) {'PASS' if ok_b else 'FAIL'}   (c) {'PASS' if ok_c else 'FAIL'}")
    say("34b's numbers stand" if (ok_a and ok_b and ok_c) else "34b's numbers do not stand on these checks")
    with open(os.path.join(OUT, "34b2_checks.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")
    return 0 if (ok_a and ok_b and ok_c) else 1


if __name__ == "__main__":
    sys.exit(main())
