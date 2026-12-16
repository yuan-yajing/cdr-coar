"""28c - Regional base hazard from the 28b Cox fits, an out-of-sample check, and the interface check on the pilot.

Rate (as CDR 105_cox_pilot.py:40-59): r = P(event | anomalies 0, year effect averaged over the training years)
x gamma mean severity, both with the clim covariates and the spatial field; per mechanism (fire, other), from the
fits to 2001-2022. This is the article's Cox_clim, i.e. the base rate WITHOUT the LANDFIRE floor. 27 showed that no
perimeter record can stand in for LANDFIRE, so the cross-region comparison uses Cox_clim everywhere and the pilot
reports the floor version (Cox_floor_fire, article) beside it.

Out-of-sample check (as CDR 105, part two): fits to 2001-2015, prediction of the mean annual loss of 2016-2022 per
cell; Pearson (105 uses it) and Spearman correlation with the observed mean, and the ratio of means. Reference
predictor: the 2001-2015 mean loss of the cell shrunk to the regional mean with 5 pseudo-years (105 shrinks to the
state mean; the new regions have no states, so the regional mean is used for all three, the pilot included).

Interface check: the pilot fits of 28b against the article's fits (CDR out/wu/cox_<resp>_2022_60_clim_fixed.csv):
every fixed effect and hyperparameter within 0.01 of its posterior sd (the article's 95% interval / 3.92), and the
rates against CDR out/wu/cox_hazard.npz Cox_clim_fire / Cox_clim_other within 1% in every cell.
History of this check, stated because the criterion was changed after a run: the first criterion was 26d's
absolute 0.01. Run 1 failed on the mesh (28a, round_trip). Run 2 had the article's mesh and failed at 1.01e-2 on
"Precision for year" of ev_fire, a hyperparameter of 19.06 with posterior sd 6.1, i.e. 0.0017 sd; two identical
runs of 28b differ by 1e-3 there. An absolute tolerance meant for coefficients has no meaning on that scale, so
the criterion is in posterior-sd units since run 3.

Usage: python -E -P 28c_cox_hazard_region.py
Output: out/28c_cox_hazard_region.txt, out/28c_cox_hazard_region.npz (<region>_fire, <region>_other, _lat, _lon)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"D:\download\CoaR"
OUT = os.path.join(ROOT, "out")
WU = r"C:\Users\DELL\Desktop\MSD-data\analysis\out\wu"
REGIONS = ("pilot", "se_australia", "mediterranean")
COVS = ["fwic", "smc"]
TOL_SD, TOL_RATE = 0.01, 0.01
K_SHRINK = 5
cll = lambda x: 1 - np.exp(-np.exp(x))
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def tag(region, resp, last):
    return os.path.join(OUT, f"coxr_{region}_{resp}_{last}_60_clim")


def fit(t):
    fx = pd.read_csv(f"{t}_fixed.csv").set_index("name")
    u = pd.read_csv(f"{t}_u.csv").sort_values("cell").u.values
    yr = pd.read_csv(f"{t}_year.csv") if os.path.exists(f"{t}_year.csv") else None
    return fx, u, yr


def rate(region, k, last, X):
    """105_cox_pilot.py:40-59 for one mechanism."""
    out = []
    for resp in (f"ev_{k}", f"sev_{k}"):
        fx, u, yr = fit(tag(region, resp, last))
        lin = fx.loc["b0", "mean"] + u
        for v in COVS:
            lin = lin + fx.loc[v, "mean"] * X[v].values
        out.append(np.mean([cll(lin + y) for y in yr.y.values], 0) if resp.startswith("ev_") else np.exp(lin))
    return out[0] * out[1], out[0], out[1]


def full_loss(region):
    """(year, cell) fire and other loss share including the losses below the event threshold (105 tests on these),
    rebuilt with 28a's cell function, which reproduces the article's records on the pilot."""
    import importlib.util as ilu
    s = ilu.spec_from_file_location("r28a", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "28a_cox_region_prepare.py"))
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    lat, lon, F, O, cl = m.cells(region)
    return lat, lon, {"fire": F, "other": O}


def check_pilot(X):
    worst, where = 0.0, ""
    for resp in ("ev_fire", "sev_fire", "ev_other", "sev_other"):
        a = pd.read_csv(f"{tag('pilot', resp, 2022)}_fixed.csv").set_index("name")["mean"]
        b = pd.read_csv(os.path.join(WU, f"cox_{resp}_2022_60_clim_fixed.csv")).set_index("name")
        for nm in a.index:
            if nm in ("mlik", "n") or nm not in b.index:
                continue
            dlt = abs(a[nm] - b.loc[nm, "mean"]) / ((b.loc[nm, "q975"] - b.loc[nm, "q025"]) / 3.92)
            if dlt > worst:
                worst, where = dlt, f"{resp} {nm} ({b.loc[nm, 'mean']:.4f} vs {a[nm]:.4f})"
    hz = np.load(os.path.join(WU, "cox_hazard.npz"))
    rel = {}
    for k in ("fire", "other"):
        r = rate("pilot", k, 2022, X)[0]
        ref = hz[f"Cox_clim_{k}"]
        rel[k] = (float(np.max(np.abs(r / ref - 1))), float(r.mean() / ref.mean() - 1))
    ok = worst < TOL_SD and max(v[0] for v in rel.values()) < TOL_RATE
    say(f"interface check (pilot 28b fits vs the article's 105 fits): max |difference| {worst:.2e} posterior sd at "
        f"{where}; rates below -> {'PASS' if ok else 'FAIL'}")
    say("  rates vs CDR cox_hazard.npz Cox_clim: " + "; ".join(
        f"{k} max |relative difference| {a:.2e}, mean {b:+.2e}" for k, (a, b) in rel.items()))
    return ok


def main():
    ok = True
    store = {}
    for region in REGIONS:
        say("=" * 100)
        d = pd.read_csv(os.path.join(OUT, f"cox_{region}.csv"))
        X = d.groupby("cell")[COVS].first().sort_index()
        n = len(X)
        lat, lon, L = full_loss(region)
        assert L["fire"].shape == (22, n)
        if region == "pilot":
            ok = check_pilot(X) and ok
        say(f"{region}: {n:,} cells")
        tr, te = np.arange(2001, 2023) <= 2015, np.arange(2001, 2023) > 2015
        for k in ("fire", "other"):
            r, p, s = rate(region, k, 2022, X)
            store[f"{region}_{k}"] = r
            never = L[k].sum(0) == 0
            fxf = pd.read_csv(f"{tag(region, f'ev_{k}', 2022)}_fixed.csv").set_index("name")
            fxs = pd.read_csv(f"{tag(region, f'sev_{k}', 2022)}_fixed.csv").set_index("name")
            hr = lambda fx, v: f"{np.exp(fx.loc[v, 'mean']):.2f} [{np.exp(fx.loc[v, 'q025']):.2f}, {np.exp(fx.loc[v, 'q975']):.2f}]"
            say(f"  {k}: base rate (Cox_clim, fits to 2022) median {np.median(r):.5f}, mean {r.mean():.5f}, "
                f"10-90% {np.quantile(r, 0.1):.5f}-{np.quantile(r, 0.9):.5f}; observed 2001-2022 mean {L[k].mean():.5f}; "
                f"cells with no loss in 22 years {never.mean():.1%} (their median rate {np.median(r[never]) if never.any() else np.nan:.5f})")
            say(f"    frequency HR: FWI climatology {hr(fxf, 'fwic')}, soil-moisture climatology {hr(fxf, 'smc')}, "
                f"FWI anomaly {hr(fxf, 'fwi')}, SM anomaly {hr(fxf, 'sm')}; year-effect sd "
                f"{fxf.loc['Precision for year', 'mean'] ** -0.5:.2f}; field range {fxf.loc['Range for u', 'mean']:.0f} km, "
                f"sd {fxf.loc['Stdev for u', 'mean']:.2f}")
            say(f"    severity ratio: FWI climatology {hr(fxs, 'fwic')}, soil-moisture climatology {hr(fxs, 'smc')}; "
                f"field range {fxs.loc['Range for u', 'mean']:.0f} km, sd {fxs.loc['Stdev for u', 'mean']:.2f}")
            if region == "pilot":
                continue
            obs = L[k][te].mean(0)
            a = L[k][tr].mean(0)
            shr = (tr.sum() * a + K_SHRINK * a.mean()) / (tr.sum() + K_SHRINK)
            r15 = rate(region, k, 2015, X)[0]
            fmt = lambda x: (f"Pearson {np.corrcoef(x, obs)[0, 1]:+.2f}, Spearman {spearmanr(x, obs)[0]:+.2f}, "
                             f"mean ratio {x.mean() / obs.mean():.2f}")
            say(f"    out of sample (fit 2001-2015, test 2016-2022; test/training mean loss "
                f"{L[k][te].mean() / L[k][tr].mean():.2f}): Cox_clim {fmt(r15)}; shrunk 2001-2015 mean {fmt(shr)}")
        store[f"{region}_lat"], store[f"{region}_lon"] = lat, lon
    hz = np.load(os.path.join(WU, "cox_hazard.npz"))
    say("=" * 100)
    say(f"pilot with the article's LANDFIRE floor (CDR Cox_floor_fire): median {np.median(hz['Cox_floor_fire']):.5f} "
        f"vs Cox_clim {np.median(hz['Cox_clim_fire']):.5f}; floor binds in "
        f"{np.mean(hz['Cox_floor_fire'] > hz['Cox_clim_fire']):.1%} of cells")
    store["pilot_fire_floor"] = hz["Cox_floor_fire"]
    np.savez(os.path.join(OUT, "28c_cox_hazard_region.npz"), **store)
    say("\ninterface check: " + ("PASS" if ok else "FAIL -- do not use"))
    with open(os.path.join(OUT, "28c_cox_hazard_region.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
