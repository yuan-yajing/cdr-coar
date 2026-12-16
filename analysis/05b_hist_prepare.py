"""05b - Disturbance-history covariates for the INLA models of the history comparison (05c).
Same history as xgb_rich in 05_xgb_benchmark.py (previous-year loss h1, previous 3-year sum h3, cumulative loss since
2001 hc, for fire and other), transformed for a linear predictor: z = log10(1 + 1e4 h) (0 without loss, 0.3 at the
event threshold of 1e-4, 4 at total loss). Rows of 2001 have no observed history (left truncation), as in xgb_rich.
Output: out/m1_pacific_hist.csv (m1_pacific.csv + z columns)
"""
import importlib.util
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("m05", os.path.join(HERE, "05_xgb_benchmark.py"))
m05 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m05)

ZH = ["z" + h for h in m05.HIST]


def main():
    d = m05.data()
    for h in m05.HIST:
        d["z" + h] = np.log10(1 + 1e4 * d[h])
    cols = ["cell", "year", "fwi", "sm", "ev_fire", "ev_other", "sev_fire", "sev_other", "fwic", "smc",
            "treg", "treg1", "tloc", "tclim"] + ZH
    d[cols].to_csv(os.path.join(m05.OUT, "m1_pacific_hist.csv"), index=False)
    print(d[ZH].describe().T[["mean", "std", "max"]])
    print("share of rows with any fire history (h1 > 0):", float((d.h1_fire > 0).mean()))


if __name__ == "__main__":
    main()
