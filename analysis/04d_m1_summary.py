"""04d - M1 summary: temperature sensitivity of the expected annual loss rate, observed (04c) against process models.

The pilot hazard of the CDR article is the expected annual loss rate r = p E[severity] (script 90), with
p = 1 - exp(-exp(eta)) (cloglog frequency) and log E[severity] linear. Its elasticity to a temperature term x is
    d ln r / dx = beta_freq Lambda (1 - p) / p + beta_sev,       Lambda = -ln(1 - p),
evaluated at the observed event frequency p of the mechanism. Coefficients are per K of fire-season (June-September)
temperature at the cell; the regional interannual term treg is the one that maps to a sustained regional warming,
tclim is the space-for-time contrast, tloc the within-year local anomaly. Conversion to per K of global warming:
x the pilot fire-season warming per K of global warming (CMIP6, 2080s; 14_fire_season_ratio.py, about 1.39).
Process-model reference (script 03): b = ln(m_far) / 2.74 K global, median over pilot cells.
Output: out/m1_summary.txt, out/m1_b.json (per K global: treg total-effect elasticities for fire and other)
"""
import json
import os
import sys
import numpy as np
import pandas as pd

OUT = r"D:\download\CoaR\out"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coar_core as cc
RF = cc.fire_season()["ratio_rg"]
PROC = {"fire": 0.139, "other": 0.293}


def fx(resp, spec):
    t = pd.read_csv(os.path.join(OUT, f"m1_{resp}_{spec}_fixed.csv")).set_index("name")
    return t


def main():
    d = pd.read_csv(os.path.join(OUT, "m1_pacific.csv"))
    L = [__doc__.split("\n")[0], ""]
    res = {}
    for mech in ("fire", "other"):
        p = d[f"ev_{mech}"].mean()
        Lam = -np.log(1 - p)
        g = Lam * (1 - p) / p
        L.append(f"{mech}: observed event frequency p = {p:.3f} (threshold 0.01% of canopy), frequency-to-rate factor "
                 f"{g:.3f}")
        L.append(f"  {'spec':9s} {'term':6s} {'beta_freq (95%)':>24s} {'beta_sev (95%)':>24s} {'dln r/dT reg K':>15s} "
                 f"{'per K global':>12s}")
        for spec in ("total", "mediated"):
            fq, sv = fx(f"ev_{mech}", spec), fx(f"sev_{mech}", spec)
            for term in ("treg", "treg1", "tloc", "tclim"):
                if term not in fq.index:
                    continue
                bf, bs = fq.loc[term], sv.loc[term]
                el = bf["mean"] * g + bs["mean"]
                sd = np.hypot(bf["sd"] * g, bs["sd"])
                L.append(f"  {spec:9s} {term:6s} {bf['mean']:+7.3f} [{bf['q025']:+.3f},{bf['q975']:+.3f}] "
                         f"{bs['mean']:+7.3f} [{bs['q025']:+.3f},{bs['q975']:+.3f}] {el:+8.3f} +/- {1.96 * sd:.3f} "
                         f"{RF * el:+9.3f}")
                res[(mech, spec, term)] = (el, sd)
            if spec == "mediated":
                for v in ("fwi", "sm"):
                    if v in fq.index:
                        L.append(f"  {spec:9s} {v:6s} {fq.loc[v, 'mean']:+7.3f} [{fq.loc[v, 'q025']:+.3f},"
                                 f"{fq.loc[v, 'q975']:+.3f}]   (per within-cell sd)")
        tot = res[(mech, "total", "treg")][0] + (res[(mech, "total", "treg1")][0] if mech == "other" else 0.0)
        L.append(f"  total interannual response (treg{' + treg1' if mech == 'other' else ''}): {tot:+.3f} per K "
                 f"regional = {RF * tot:+.3f} per K global; process models {PROC[mech]:.3f} per K global "
                 f"(ratio {RF * tot / PROC[mech]:.2f}); space for time (tclim) {RF * res[(mech, 'total', 'tclim')][0]:+.3f}")
        L.append("")
        res[(mech, "use")] = RF * tot
        res[(mech, "g")] = g
    fq, sv = fx("ev_fire", "detrended"), fx("sev_fire", "detrended")
    gf = res[("fire", "g")]
    eld = fq.loc["treg", "mean"] * gf + sv.loc["treg", "mean"]
    L.append(f"fire, detrended interannual response (spec detrended, treg): {eld:+.3f} per K regional = "
             f"{RF * eld:+.3f} per K global")
    b = {"f": res[("fire", "use")], "o": res[("other", "use")], "f_detr": RF * eld, "ratio_rg": RF}
    json.dump(b, open(os.path.join(OUT, "m1_b.json"), "w"))
    L.append(f"written m1_b.json (per K global, uniform over cells): fire {b['f']:.3f}, other {b['o']:.3f}, fire detrended "
             f"{b['f_detr']:.3f} (ratio {RF:.4f})")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "m1_summary.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
