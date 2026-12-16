"""25b - Fire season and GFC booking, separated: the windows and weights the M1 fits of every region will use.

Why 25 is not used as it stands. Script 25 fixed in advance a rule -- the shortest run of months holding 80% of a GFC
year's explained fire loss -- and its own pilot check failed: the rule returned July(G-1)..August(G), 14 months,
not the article's June-September. The rule was ill-posed, not the data: it assumed that a GFC year holds one fire
season, and 25 measured that it does not (pilot: 28-42% of the GFC loss of a July-September fire is booked in a
later year than the ignition, k >= 1 in 25's table). 25 is left unchanged as the record of that.

The two questions the rule mixed are answered separately here.
  season   the months that hold a region's forest burned area, from the perimeter record alone (no GFC). Criterion:
           the shortest run of months holding at least 90% of the forest burned area. 90% is the share that the
           article's window already meets -- June-September holds 93.0% of the pilot's forest burned area in MTBS,
           and no 3-month run holds 90% -- so the criterion is calibrated on the pilot convention, stated as such,
           and then applied unchanged to the other regions. 80% is reported beside it.
  booking  from which seasons a GFC year's fire loss comes: w_j = share of GFC year G's explained fire loss from
           the season that ends in year G + j (j = -1, 0, +1), the remainder being months outside every season.
           Computed from 25's beta and burned areas; no new fit. These weights define the temperature covariate
           of a GFC year as T*_G = sum_j w_j T_season(G + j) / sum_j w_j, the first-order (distributed-lag) form
           of E[L_G] = sum_j w_j E[loss of season G + j].
What booking in the year after ignition means physically -- delayed tree death after the fire, salvage logging of
fire-killed stands that the driver map attributes to fire, loss detected only in the next year's Landsat composite,
or GFC fire loss next to a perimeter that the perimeter record misses -- cannot be told apart with these data and
is not claimed either way.

Uncertainty: the same 1-degree block bootstrap as 25 (200 draws), re-run here because 25 stored only the windows.
Sensitivity for south-east Australia: ignition years from 2006 only (GFC years 2008-2022), because the records dated
1 January, whose month is unknown and which 25 drops, hold up to 73% of a year's area before 2005 and at most 5.5%
from 2006 (tools_ga_jan1.py); and GFC years up to 2012 against from 2013, for every region.

Usage: python -E -P 25b_season_booking.py
Output: out/25b_season_booking.txt, out/25b_season_booking.npz (per region: season months, w, bootstrap w)
"""
import importlib.util as ilu
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sp = ilu.spec_from_file_location("m25", os.path.join(HERE, "25_fire_window.py"))
m25 = ilu.module_from_spec(sp)
sp.loader.exec_module(m25)

SEASON_SHARE, SEASON_SIDE = 0.90, 0.80
JS = (-2, -1, 0, 1)                                   # season ending in G + j; 25's k = 2 reaches j = -2
OUT_TXT = os.path.join(m25.ROOT, "out", "25b_season_booking.txt")
OUT_NPZ = os.path.join(m25.ROOT, "out", "25b_season_booking.npz")
MON = m25.MON
say = m25.say


def season(A, share):
    """Shortest circular run of months holding >= share of the burned area; ties broken by the larger share."""
    tot = A.sum()
    for L in range(1, 13):
        best = max(((A[[(s + i) % 12 for i in range(L)]].sum(), s) for s in range(12)))
        if best[0] >= share * tot - 1e-12:
            return [(best[1] + i) % 12 + 1 for i in range(L)], best[0] / tot
    return None


def season_t(months):
    """Months of the season that ends in GFC year G, as t relative to January of G (December of G-1 is t = -1)."""
    last = months[-1]
    return [m - 1 - (12 if (m > last) else 0) for m in months]


def booking(beta, A, months):
    """w_j: share of a GFC year's explained fire loss from the season ending in G + j (j in JS); the rest of the
    explained loss comes from months outside the season."""
    c = m25.timeline(beta, A)[:36]                    # t = -24..11, physical part
    tot = c.sum()
    t0 = np.array(season_t(months))
    w = {}
    for j in JS:
        idx = t0 + 12 * j + 24
        idx = idx[(idx >= 0) & (idx < 36)]
        w[j] = c[idx].sum() / tot
    return w
def prepare(name, r):
    """The data of 25's run_region, rebuilt with 25's own functions (same records, grid, years)."""
    say("=" * 100)
    say(f"{name}: box {r['lon']} E, {r['lat']} N; record {r['source']}")
    G = m25.region_grid(r)
    f = m25.READ[r["source"]](r)
    y_last, y_first = m25.last_full_year(f)
    Gs = [g for g in m25.GFC_YEARS if g - max(m25.KS) >= y_first and g - min(m25.KS) <= y_last]
    need = range(min(Gs) - max(m25.KS), max(Gs) - min(m25.KS) + 1)
    B = m25.burn_stack(G, f[f.year.isin(list(need))], need)
    L = m25.gfc_fire_loss(G)
    la2, lo2 = np.meshgrid(G["lat"], G["lon"], indexing="ij")
    cl, co = la2[G["forest"]], lo2[G["forest"]]
    wc = np.cos(np.deg2rad(cl))
    blk = (np.floor(cl / m25.BLOCK_DEG) * 1000 + np.floor(co / m25.BLOCK_DEG)).astype(int)
    say(f"  forest cells {int(G['forest'].sum()):,}; GFC years {Gs[0]}-{Gs[-1]}")
    return dict(B=B, L=L, Gs=Gs, wc=wc, blk=blk)


def describe(tag, beta, A, months=None):
    s90, h90 = season(A, SEASON_SHARE)
    s80, h80 = season(A, SEASON_SIDE)
    months = months or s90
    w = booking(beta, A, months)
    rest = 1.0 - sum(w.values())
    say(f"  {tag}: season (>= {SEASON_SHARE:.0%} of forest burned area) {MON[s90[0] - 1]}-{MON[s90[-1] - 1]} "
        f"({len(s90)} months, {h90:.1%}); at {SEASON_SIDE:.0%}: {MON[s80[0] - 1]}-{MON[s80[-1] - 1]} ({h80:.1%})")
    say(f"    booking with season {MON[months[0] - 1]}-{MON[months[-1] - 1]}: GFC year G holds "
        + ", ".join(f"{w[j]:.1%} from the season ending in {'G' if j == 0 else f'G{j:+d}'}" for j in JS)
        + f", {rest:.1%} from months outside the season")
    return s90, w


def run(name, r, rng):
    D = prepare(name, r)
    beta, XtX, Xty, Ab = m25.fit_window(D["B"], D["L"], D["Gs"], D["wc"], D["blk"])
    A = Ab.sum(0)
    say("  forest burned area by month: " + ", ".join(f"{MON[m]} {A[m] / A.sum():.1%}" for m in range(12)
                                                       if A[m] / A.sum() >= 0.005))
    months, w = describe("all GFC years", beta, A)
    nb = XtX.shape[0]
    same, wb = 0, []
    for _ in range(m25.NBOOT):
        cnt = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
        bb = m25.solve(np.tensordot(cnt, XtX, 1), cnt @ Xty)
        Ast = cnt @ Ab
        same += season(Ast, SEASON_SHARE)[0] == months
        wd = booking(bb, Ast, months)
        wb.append([wd[j] for j in JS])
    wb = np.array(wb)
    say(f"  block bootstrap ({m25.NBOOT} draws, {nb} blocks): season reproduced in {same / m25.NBOOT:.0%}; booking "
        f"(season fixed) 90%: " + ", ".join(f"j={j:+d} {np.percentile(wb[:, i], 5):.1%}-{np.percentile(wb[:, i], 95):.1%}"
                                            for i, j in enumerate(JS)))
    subsets = [("GFC years <= 2012", [g for g in D["Gs"] if g <= 2012]),
               ("GFC years >= 2013", [g for g in D["Gs"] if g >= 2013])]
    if name == "se_australia":
        subsets.append(("ignitions from 2006 (GFC years >= 2008)", [g for g in D["Gs"] if g >= 2008]))
    sub = {}
    for lab, gs in subsets:
        bs, _, _, Abs = m25.fit_window(D["B"], D["L"], gs, D["wc"], D["blk"])
        sub[lab] = describe(lab, bs, Abs.sum(0), months)[1]
    return dict(months=np.array(months), A=A, w=np.array([w[j] for j in JS]), boot_w=wb,
                **{f"w_{k.split()[0]}_{i}": np.array([v[j] for j in JS]) for i, (k, v) in enumerate(sub.items())})


def main():
    rng = np.random.default_rng(m25.SEED)
    res = {name: run(name, r, rng) for name, r in m25.REGIONS.items()}
    p = list(res["pilot"]["months"])
    say("\n" + "=" * 100)
    say(f"pilot check: the article's June-September is {'reproduced' if p == [6, 7, 8, 9] else 'NOT reproduced'} by the "
        f"season criterion (gives {MON[p[0] - 1]}-{MON[p[-1] - 1]})")
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(m25.LOG) + "\n")
    np.savez(OUT_NPZ, js=np.array(JS), **{f"{k}_{q}": v for k, d in res.items() for q, v in d.items()})
    say(f"written {OUT_TXT}, {OUT_NPZ}")


if __name__ == "__main__":
    main()
