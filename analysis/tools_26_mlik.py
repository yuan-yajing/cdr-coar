"""Compare the cur and lag temperature conventions of the 26c fits by INLA marginal likelihood, and locate the largest
difference between 26c (pilot, cur, total) and the article's 04c fits (the 26d interface check passed at 7.6e-3).

Marginal likelihoods are comparable between cur and lag because both fits have the same response, the same rows,
the same model and priors, and differ only in the values of the temperature covariates.
Usage: python -E -P tools_26_mlik.py [regions...]
"""
import os
import sys

import pandas as pd

OUT = r"D:\download\CoaR\out"
regions = sys.argv[1:] or ["pilot", "se_australia"]


def fx(path):
    return pd.read_csv(os.path.join(OUT, path)).set_index("name")


for g in regions:
    for r in ("ev_fire", "sev_fire", "ev_other", "sev_other"):
        for s in ("total", "detrended"):
            m = {c: fx(f"m1r_{g}_{c}_{r}_{s}_fixed.csv").loc["mlik", "mean"] for c in ("cur", "lag")}
            print(f"{g:13s} {r:9s} {s:9s} log mlik cur {m['cur']:12.2f}  lag {m['lag']:12.2f}  "
                  f"lag - cur {m['lag'] - m['cur']:+8.2f}")
worst = (0.0, "")
for r in ("ev_fire", "sev_fire", "ev_other", "sev_other"):
    a, b = fx(f"m1_{r}_total_fixed.csv"), fx(f"m1r_pilot_cur_{r}_total_fixed.csv")
    for v in ("b0", "tclim", "treg", "tloc", "treg1"):
        if v in a.index:
            d = abs(a.loc[v, "mean"] - b.loc[v, "mean"])
            if d > worst[0]:
                worst = (d, f"{r} {v}: 04c {a.loc[v, 'mean']:+.4f} (sd {a.loc[v, 'sd']:.4f}) vs 26c "
                            f"{b.loc[v, 'mean']:+.4f}")
print("\nlargest pilot 04c-vs-26c difference:", worst[1])
