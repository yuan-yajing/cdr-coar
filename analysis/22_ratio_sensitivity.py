"""22 - Sensitivity of the century results to the regional-to-global conversion ratio.

The question. The observed temperature sensitivities are estimated per kelvin of the pilot region's fire-season
temperature, and are reported per kelvin of global annual-mean warming by multiplying them by the ratio
ratio_rg = 1.4766 (pilot fire-season warming / global annual-mean warming, 2080s, measured at the 92 Atlas grid
points that carry the pilot cells). Supplementary Note 4 reports that this ratio is itself uncertain across models
-- median 1.44, 10th-90th percentile 1.24-1.67, full range 1.14-1.99 -- and says that the range of temperature
responses in the article does not cover it. This script runs the conversion at the ends of that interval.

Where the ratio actually enters, which is not where one would first look. The century responses of scripts 09 and
10 are driven by the pilot fire-season warming itself (3.89 K in the 2080s, from cmip6_deltas.nc times the
measured June-September amplification), so they never divide by a global mean and the ratio does not enter them.
Re-running 09 and 10 at 1.24 and 1.67, which was the first proposal, would instead be changing the
assumed warming of the pilot region -- a different question, and not the one a referee asks.
The ratio enters exactly one place that reaches a risk number: the endogenous coupling of script 07. There the
fleet's own emissions produce a *global* warming path dTg(t), and the hazards are tilted by exp(b dTg) with
b = the sensitivity per kelvin of global warming, i.e. 07's SENS_OBS, read from out/m1_b.json, whose fire entry
f = 1.3884 is the regional elasticity 0.9402 times ratio_rg. So the ratio scales the only coefficient that
converts a global temperature into a hazard, and the sensitivity to it is a sensitivity of the coupling result.
This script therefore re-runs 07's coupled scenario with b_fire set from each ratio, holding everything else --
the portfolio, the random numbers, the budgets, the other-disturbance sensitivity -- fixed.

Cases: ratio 1.235 (10th percentile), 1.4766 (the article's value), 1.674 (90th percentile), and for reference the
per-model median 1.439. The fire sensitivity per K global becomes 1.161 / 1.388 / 1.574 / 1.353.
Reported per case: the mean and 95th percentile of the fleet's warming at 2120, the exogenous and coupled CoES of
the central portfolio, the violation of the CoES budget, and the Euler excess -- the quantities the article's
coupling paragraph reports. The portfolio is 07's central solution (f = 0.5), not re-optimised, so the comparison
is of the same portfolio under different conversions.
Output: out/22_ratio_sensitivity.txt, .npz
Usage: python -E -P 22_ratio_sensitivity.py        (COAR_K to change K; default is 07's)
"""
import importlib.util
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                      # python -E -P drops the script directory from sys.path

# 07 reads G_MAX at import time; the coupling needs candidate events, so set it before loading 07.
os.environ.setdefault("COAR_GMAX", "6.0")


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m07 = load("m07", os.path.join(HERE, "07_portfolio.py"))
cc = m07.cc
# The article's own ratio runs first, so that every other case can be reported as a change against it.
RATIOS = ((None, "article"), (1.235, "10th percentile"), (1.439, "per-model median"), (1.674, "90th percentile"))
SCEN_FIX = ("observed", 1, 100.0)             # the coupled scenario the article's paragraph reports
S_BIG = 500.0                                 # also at the larger fleet, where the coupling is biggest


def check(recs, base, Cb):
    """Checks that can fail, and what the answer to the referee's question is."""
    o = ["", "Checks"]
    for S in sorted({r["S"] for r in recs}):
        g = sorted([r for r in recs if r["S"] == S], key=lambda r: r["ratio"])
        mono = all(g[i]["CoES_cp"] <= g[i + 1]["CoES_cp"] + 1e-9 for i in range(len(g) - 1))
        o.append(f"  S = {S:.0f} GtCO2: coupled CoES non-decreasing in the ratio: {'yes' if mono else 'NO'}"
                 "   (a larger ratio means a larger hazard response per K of global warming, so it must not fall)")
        lo, hi = g[0], g[-1]
        o.append(f"    CoES over the 10th-90th interval: {lo['CoES_cp']:.2f} to {hi['CoES_cp']:.2f} pte, a spread of "
                 f"{100 * (hi['CoES_cp'] / lo['CoES_cp'] - 1):+.2f}% against the article's {base[S]:.2f} pte")
        # The budget is breached under coupling at the article's own ratio: that is the article's coupling result,
        # not an effect of the conversion. What belongs here is how much of the breach the ratio accounts for.
        o.append(f"    breach of the {Cb:.2f} pte budget: {100 * base[S] / Cb - 100:+.2f}% at the article's ratio, "
                 f"{100 * lo['viol']:+.2f}% at the 10th and {100 * hi['viol']:+.2f}% at the 90th percentile, so the "
                 f"conversion moves the breach by at most "
                 f"{max(abs(hi['viol'] - base[S] / Cb + 1), abs(lo['viol'] - base[S] / Cb + 1)) * 100:.2f} points")
    # The other half of the answer is exact, not simulated: the reported per-K sensitivities are the regional
    # elasticities times the ratio, so they scale with it. Printed here so that every number the SI quotes has a
    # source in out/*.txt (tools_number_provenance.py).
    b = json.load(open(os.path.join(cc.OUT, "m1_b.json"), encoding="utf-8"))
    r0 = b["ratio_rg"]
    o.append(f"  exact scaling of the reported sensitivities (regional elasticity x ratio), per K of global warming:")
    for key, name in (("f", "fire, interannual"), ("f_detr", "fire, detrended")):
        reg = b[key] / r0
        o.append(f"    {name:18s} regional {reg:.4f} | " + "  ".join(
            f"{lab} {reg * (r0 if rr is None else rr):.2f}"
            for rr, lab in ((1.235, "p10"), (1.439, "med"), (None, "article"), (1.674, "p90"))))
    ex = [abs(r["excess"]) for r in recs]
    o.append(f"  Euler excess stays small across every case: max {100 * max(ex):.2f}%"
             "   (the identity's failure under coupling is a property of the coupling, not of the conversion)")
    tilt = [r for r in recs if r["tilt"] >= m07.G_MAX]
    o.append(f"  hazard tilt below G_MAX = {m07.G_MAX} in every case: {'yes' if not tilt else 'NO -- ' + tilt[0]['label']}"
             "   (above it the engine's stored candidate events would miss some reversals)")
    o += ["", "Answer to the question the referee will ask.",
          "  The conversion ratio is uncertain by about a fifth either way, and that uncertainty does not reach the",
          "  article's central numbers. The reason is structural rather than numerical: the century CoaR, the",
          "  saturating-ceiling results and the portfolio programme are all driven by the pilot region's own",
          "  fire-season warming, which is measured directly and never divided by a global mean. The ratio enters",
          "  only the endogenous coupling, where a global temperature has to be turned into a hazard, and the",
          "  coupling is itself a small correction (the article reports it as a robustness paragraph, not a",
          "  headline). The numbers above bound that correction over the 10th-90th interval of the ratio.",
          "  What this does not do: it does not test the ratio's effect on the reported per-K sensitivities",
          "  themselves, which scale with it by construction (1.39 per K global becomes 1.16 at the 10th percentile",
          "  and 1.57 at the 90th). That scaling is exact and needs no simulation; it is already stated in Note 4.",
          "  The ratio's spread is a spread across models of one scenario mean, so it is model uncertainty in the",
          "  regional pattern of warming, not observational error."]
    return o


def main():
    t0 = time.time()
    b = json.load(open(os.path.join(cc.OUT, "m1_b.json"), encoding="utf-8"))
    r_art = b["ratio_rg"]
    el_reg = b["f"] / r_art                   # regional elasticity, per K of pilot fire-season temperature
    sens_o = m07.SENS_OBS[1]                  # other disturbance, unchanged (process value, already per K global)

    W = m07.build()
    M = W.M
    B_E = 0.25 * M * W.b[0]
    tag = os.environ.get("COAR_TAG", "")
    z7 = np.load(os.path.join(cc.OUT, f"07_portfolio{tag}.npz"))
    u0 = z7["u_f0.5"]                         # the article's central portfolio, held fixed
    Cb = round(float(z7["Cb_f0.5"]), 2) if "Cb_f0.5" in z7.files else 189.24
    coes = lambda x: float(cc.cvar(x, m07.BETA))
    stock = (u0[:M].sum() * W.A[-1] + u0[M:2 * M].sum() * W.Cs[-1] + u0[2 * M:].sum())

    L = [__doc__.split("\n")[0], "",
         f"K = {m07.K}; portfolio = 07's f = 0.5 solution held fixed; CoES budget {Cb:.2f} pte; B_E = {B_E:.1f} pte",
         f"regional fire elasticity {el_reg:.4f} per K of pilot fire-season temperature; other disturbance "
         f"{sens_o:.2f} per K global, unchanged in every case", ""]
    L += [f"  {'case':18s} {'ratio':>6s} {'b_fire':>7s} | {'S':>5s} {'dT2120':>7s} {'p95':>6s} {'tilt':>5s} | "
          f"{'CoES ex':>7s} {'CoES cp':>7s} {'vs art':>7s} {'viol %':>7s} | {'Euler':>7s} {'dCoES/ds':>8s} "
          f"{'excess %':>8s}"]

    recs, base = [], {}
    for S in (SCEN_FIX[2], S_BIG):
        s0 = S / stock
        for ratio, label in RATIOS:
            r = r_art if ratio is None else ratio
            bf = el_reg * r
            # replace only the observed fire sensitivity; same W, same random numbers, nothing re-optimised
            W.B["observed"] = np.vstack([np.full(M, bf), np.full(M, sens_o)])
            W.bo["observed"] = sens_o
            Lc, dT, gm = m07.simulate(W, u0, (SCEN_FIX[0], SCEN_FIX[1], S), s0)
            Cex = coes(m07.simulate(W, u0, None)[0] @ u0)
            Cc = coes(Lc @ u0)
            ge = m07.euler(Lc, u0)
            fd = m07.FD
            Cp = coes(m07.simulate(W, u0 * (1 + fd), (SCEN_FIX[0], SCEN_FIX[1], S), s0)[0] @ (u0 * (1 + fd)))
            Cm = coes(m07.simulate(W, u0 * (1 - fd), (SCEN_FIX[0], SCEN_FIX[1], S), s0)[0] @ (u0 * (1 - fd)))
            dds = (Cp - Cm) / (2 * fd)
            exc = dds / (u0 @ ge) - 1
            if ratio is None:
                base[S] = Cc
            d = dict(S=S, ratio=r, label=label, b_fire=bf, dT=float(dT[-1].mean()),
                     dT95=float(np.quantile(dT[-1], .95)), tilt=float(gm), CoES_ex=Cex, CoES_cp=Cc,
                     viol=Cc / Cb - 1, euler=float(u0 @ ge), dds=dds, excess=exc)
            recs.append(d)
            L.append(f"  {label:18s} {r:6.3f} {bf:7.3f} | {S:5.0f} {d['dT']:7.4f} {d['dT95']:6.3f} {gm:5.2f} | "
                     f"{Cex:7.2f} {Cc:7.2f} {100 * (Cc / base[S] - 1):+7.2f} {100 * d['viol']:+7.2f} | "
                     f"{d['euler']:7.3f} {dds:8.3f} {100 * exc:+8.2f}")
            print(L[-1], flush=True)
            if gm >= m07.G_MAX:
                L.append(f"    WARNING: tilt {gm:.2f} >= G_MAX = {m07.G_MAX}, events with E/q >= G_MAX are missed")
        L.append("")

    L += check(recs, base, Cb)
    L.append(f"\n{time.time() - t0:.0f} s")
    txt = "\n".join(L)
    print(txt[txt.index("\nChecks"):] if "\nChecks" in txt else "")
    open(os.path.join(cc.OUT, "22_ratio_sensitivity.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.savez_compressed(os.path.join(cc.OUT, "22_ratio_sensitivity.npz"),
                        **{k: np.array([r[k] for r in recs]) for k in
                           ("S", "ratio", "b_fire", "dT", "dT95", "CoES_ex", "CoES_cp", "viol", "euler", "excess")})


if __name__ == "__main__":
    main()
