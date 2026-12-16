"""26d - M1 elasticities for every region and both temperature conventions (04d's formula, per K regional).

Elasticity of the expected annual loss rate r = p E[severity] to a temperature term x (04d_m1_summary.py:4-6):
    d ln r / dx = beta_freq Lambda (1 - p) / p + beta_sev,     Lambda = -ln(1 - p),
at the observed event frequency p of the mechanism in that region. Reported per K of the region's fire-season
temperature. The conversion to per K of global warming needs each region's own fire-season ratio, which is a
separate step (14 did it for the pilot only), so no global number is printed here.
Interface check: the pilot's convention cur is the article's 04b data, and 26c is 04c with the data file as an
argument, so pilot/cur/total must reproduce out/m1_<response>_total_fixed.csv of 04c.
Usage: python -E -P 26d_m1_summary_region.py [regions...]
Output: out/26d_m1_summary_region.txt, out/26d_m1_summary_region.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = r"D:\download\CoaR\out"
REGIONS = sys.argv[1:] or ["pilot", "se_australia", "mediterranean"]
TOL = 0.01          # INLA (int.strategy eb) is deterministic for the same input; 0.01 on a coefficient is generous
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def fx(region, conv, resp, spec):
    p = os.path.join(OUT, f"m1r_{region}_{conv}_{resp}_{spec}_fixed.csv")
    return pd.read_csv(p).set_index("name") if os.path.exists(p) else None


def check_pilot():
    worst = 0.0
    for resp in ("ev_fire", "sev_fire", "ev_other", "sev_other"):
        a = pd.read_csv(os.path.join(OUT, f"m1_{resp}_total_fixed.csv")).set_index("name")
        b = fx("pilot", "cur", resp, "total")
        if b is None:
            say(f"  interface check: m1r_pilot_cur_{resp}_total missing")
            return False
        for v in ("b0", "tclim", "treg", "tloc", "treg1"):
            if v in a.index:
                worst = max(worst, abs(a.loc[v, "mean"] - b.loc[v, "mean"]))
    ok = worst < TOL
    say(f"interface check (pilot cur total vs 04c): max |coefficient difference| {worst:.2e} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ok = check_pilot()
    res = {}
    for g in REGIONS:
        d = pd.read_csv(os.path.join(OUT, f"r_{g}.csv"))
        say("=" * 100)
        say(f"{g}: {d.cell.nunique():,} cells, {len(d):,} cell-years")
        for mech in ("fire", "other"):
            p = d[f"ev_{mech}"].mean()
            lam = -np.log(1 - p)
            fac = lam * (1 - p) / p
            say(f"  {mech}: event frequency p = {p:.3f}, frequency-to-rate factor {fac:.3f}")
            say(f"    {'conv':4s} {'spec':9s} {'term':6s} {'beta_freq (95%)':>24s} {'beta_sev (95%)':>24s} "
                f"{'dln r/dT (95%) per K regional':>32s}")
            for conv in ("cur", "lag"):
                for spec in ("total", "detrended"):
                    fq, sv = fx(g, conv, f"ev_{mech}", spec), fx(g, conv, f"sev_{mech}", spec)
                    if fq is None or sv is None:
                        say(f"    {conv:4s} {spec:9s} (fits missing)")
                        continue
                    for term in ("treg", "treg1", "tloc", "tclim"):
                        if term not in fq.index:
                            continue
                        bf, bs = fq.loc[term], sv.loc[term]
                        el = bf["mean"] * fac + bs["mean"]
                        sd = np.hypot(bf["sd"] * fac, bs["sd"])
                        res[f"{g}|{mech}|{conv}|{spec}|{term}"] = dict(el=el, sd=sd, bf=bf["mean"], bs=bs["mean"], p=p)
                        say(f"    {conv:4s} {spec:9s} {term:6s} {bf['mean']:+7.3f} [{bf['q025']:+.3f},{bf['q975']:+.3f}] "
                            f"{bs['mean']:+7.3f} [{bs['q025']:+.3f},{bs['q975']:+.3f}] "
                            f"{el:+8.3f} [{el - 1.96 * sd:+.3f},{el + 1.96 * sd:+.3f}]")
    say("\ninterface check: " + ("PASS" if ok else "FAIL -- do not use"))
    with open(os.path.join(OUT, "26d_m1_summary_region.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(OUT, "26d_m1_summary_region.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
