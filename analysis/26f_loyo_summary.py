"""26f - Leave-one-year-out summary of the regional fire elasticity (fits of 26e).

For each region and convention: the treg elasticity d ln r / dT = beta_freq Lambda (1 - p)/p + beta_sev (04d), with
p the event frequency of the rows that were fitted (the dropped year removed), for every dropped year; the year whose
removal moves it most; and whether the 95% interval still excludes zero without that year. The full-record value is
from the 26c fits, so the leave-one-out values are compared with exactly the fit they perturb.
Usage: python -E -P 26f_loyo_summary.py [regions...]
Output: out/26f_loyo_summary.txt
"""
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = r"D:\download\CoaR\out"
REGIONS = sys.argv[1:] or ["pilot", "se_australia"]
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def el(region, conv, d, drop=None):
    tag = "" if drop is None else f"_drop{drop}"
    fq = pd.read_csv(os.path.join(OUT, f"m1r_{region}_{conv}_ev_fire_total{tag}_fixed.csv")).set_index("name")
    sv = pd.read_csv(os.path.join(OUT, f"m1r_{region}_{conv}_sev_fire_total{tag}_fixed.csv")).set_index("name")
    rows = d if drop is None else d[d.year != drop]
    p = rows.ev_fire.mean()
    fac = -np.log(1 - p) * (1 - p) / p
    e = fq.loc["treg", "mean"] * fac + sv.loc["treg", "mean"]
    sd = np.hypot(fq.loc["treg", "sd"] * fac, sv.loc["treg", "sd"])
    return e, sd, fq.loc["treg", "mean"], sv.loc["treg", "mean"]


for g in REGIONS:
    d = pd.read_csv(os.path.join(OUT, f"r_{g}.csv"), usecols=["year", "ev_fire", "sev_fire"])
    share = d.groupby("year").sev_fire.sum()
    share = share / share.sum()
    say("=" * 100)
    say(f"{g}")
    for conv in ("lag", "cur"):
        e0, s0, _, _ = el(g, conv, d)
        say(f"  {conv}: full record {e0:+.3f} [{e0 - 1.96 * s0:+.3f}, {e0 + 1.96 * s0:+.3f}]")
        say(f"    {'dropped':>7s} {'fire loss share':>15s} {'elasticity':>10s} {'95% interval':>18s} {'change':>8s} "
            f"{'b_freq':>7s} {'b_sev':>7s}")
        res = []
        for y in range(2001, 2023):
            e, s, bf, bs = el(g, conv, d, y)
            res.append((y, e, s, bf, bs))
        for y, e, s, bf, bs in res:
            say(f"    {y:7d} {share.get(y, 0):15.1%} {e:+10.3f} [{e - 1.96 * s:+.3f}, {e + 1.96 * s:+.3f}] "
                f"{e - e0:+8.3f} {bf:+7.3f} {bs:+7.3f}")
        es = np.array([r[1] for r in res])
        lo = np.array([r[1] - 1.96 * r[2] for r in res])
        k = int(np.argmax(np.abs(es - e0)))
        say(f"    largest move: dropping {res[k][0]} gives {es[k]:+.3f} ({es[k] - e0:+.3f}, {(es[k] - e0) / e0:+.0%}); "
            f"range over the 22 drops {es.min():+.3f} to {es.max():+.3f}; lower 95% bound above zero in "
            f"{int((lo > 0).sum())} of 22 drops")
        two = os.path.join(OUT, f"m1r_{g}_{conv}_ev_fire_total_drop2019_2020_fixed.csv")
        if os.path.exists(two):
            # the Black Summer burned Sep 2019 - Feb 2020 and GFC split it over 2019 and 2020 (25: Nov 22-54%, Dec 1-18%
            # booked in the ignition year), so dropping one of the two years leaves half of it in
            fq = pd.read_csv(two).set_index("name")
            sv = pd.read_csv(two.replace("_ev_fire_", "_sev_fire_")).set_index("name")
            rows = d[~d.year.isin([2019, 2020])]
            p = rows.ev_fire.mean()
            fac = -np.log(1 - p) * (1 - p) / p
            e = fq.loc["treg", "mean"] * fac + sv.loc["treg", "mean"]
            s = np.hypot(fq.loc["treg", "sd"] * fac, sv.loc["treg", "sd"])
            say(f"    dropping 2019 AND 2020 ({share.get(2019, 0) + share.get(2020, 0):.1%} of the fire loss): {e:+.3f} "
                f"[{e - 1.96 * s:+.3f}, {e + 1.96 * s:+.3f}] ({(e - e0) / e0:+.0%})")
with open(os.path.join(OUT, "26f_loyo_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")
