"""Per-model spread of the 2080s fire-season conversion ratio (out/15_grid_per_model.csv).

Reports, for the mean of SSP2-4.5 and SSP5-8.5, the distribution over models of
ratio_rg = pilot JJAS warming / global annual warming, and of its two parts.
Models present in only one scenario (TaiESM1) are reported from that scenario.
"""
import csv, os, statistics as st

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
rows = list(csv.DictReader(open(os.path.join(OUT, "15_grid_per_model.csv"), encoding="utf-8")))

d = {}
for r in rows:
    if r["dec"] != "2080s":
        continue
    d.setdefault(r["model"], {})[r["scen"]] = (
        float(r["pilot_ann"]), float(r["pilot_jjas"]), float(r["glob_ann"]))


def pct(v, q):
    v = sorted(v)
    i = q * (len(v) - 1)
    lo = int(i)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (i - lo) * (v[hi] - v[lo])


rg, ann, seas = [], [], []
for m, s in sorted(d.items()):
    pa = st.mean(x[0] for x in s.values())
    pj = st.mean(x[1] for x in s.values())
    ga = st.mean(x[2] for x in s.values())
    rg.append(pj / ga)
    ann.append(pa / ga)
    seas.append(pj / pa)
    print(f"  {m:<16s} {len(s)} scen  ratio_rg {pj / ga:.3f}  annual {pa / ga:.3f}  JJAS/ann {pj / pa:.3f}")

for name, v in (("ratio_rg", rg), ("annual ratio", ann), ("JJAS/annual", seas)):
    print(f"{name:<14s} n={len(v)}  mean {st.mean(v):.3f}  median {st.median(v):.3f}  "
          f"min {min(v):.3f}  max {max(v):.3f}  10-90% [{pct(v, 0.1):.3f}, {pct(v, 0.9):.3f}]")
