"""29 - Tail dependence of annual natural disturbance for every region: CDR script 130 on the regional cells.

Everything that defines the estimate is 130's own code, imported, not copied: thresholds TH (0.1, 1, 5% of canopy),
the nu grid, the pair sampling (EDGES, 500 pairs per distance bin, seed 130), the composite likelihood CL, the
optimiser (fit_one: Nelder-Mead from two starts) and the year bootstrap (boot_one, B = 60).
What differs by region (fixed before any fit):
  data     fire + other loss share per cell-year from 28a's cells (the cells of the 28b/28c base hazard)
  margins  130 shrinks the category frequencies towards the state mean with 5 pseudo-years. The new regions have
           no states, so they shrink towards the regional mean (one group). The pilot keeps its three states.
           Effect of that choice on the pilot: logCL at 130's fitted parameters with the two kinds of margins
           (reported by "check"; it does not refit).
Interface check ("check", pilot): (1) categories from 28a's records equal those of 130's input; (2) the pair
sample of seed 130 equals the article's (I, J); (3) logCL at the article's theta reproduces the article's
profile for every nu to 1e-6 relative.

Usage: python -E -P 29_tail_dependence_region.py check | se_australia | mediterranean
Output: out/29_tail_<region>.npz (keys of CDR out/wu/tail_dependence_pilot.npz), out/29_tail_<region>.txt,
        out/29_tail_check.txt
"""
import importlib.util as ilu
import os
import sys
import time

import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.stats import t as tdist

AN = r"C:\Users\DELL\Desktop\MSD-data\analysis"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = r"D:\download\CoaR\out"


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    sys.modules[name] = m                    # so that Pool workers can unpickle m130.fit_one / boot_one
    s.loader.exec_module(m)
    return m


m130 = _load("m130", os.path.join(AN, "130_tail_dependence.py"))
STATES = ("CA", "OR", "WA")                  # 88_real_portfolio_west.py:44
POOL_FIT, POOL_BOOT = len(m130.NUS), 10


def xyz(la, lo):                             # 59 xyz
    la, lo = np.deg2rad(la), np.deg2rad(lo)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def gc_dist(la, lo):                         # 88_real_portfolio_west.py:104-106
    P = xyz(la, lo)
    return 2 * 6371 * np.arcsin(np.clip(np.sqrt(np.maximum(2 - 2 * P @ P.T, 0)) / 2, 0, 1))


def categories(x):
    cat = np.zeros(x.shape, np.int8)
    for k, th in enumerate(m130.TH, 1):
        cat[x >= th] = k
    return cat


def region_data(region):
    r28 = _load("r28a", os.path.join(HERE, "28a_cox_region_prepare.py"))
    lat, lon, F, O, cl = r28.cells(region)
    if region == "pilot":
        st = pd.read_csv(os.path.join(r28.WU, "inla_pacific_cells.csv")).state.map({s: k for k, s in enumerate(STATES)}).values
    else:
        st = np.zeros(len(lat), int)
    return lat, lon, categories(F + O), st


def profile_text(region, M, I, cat, fits, prof, nu_boot, t0):
    lam = lambda r, nu: 0.0 if not np.isfinite(nu) else 2 * tdist.cdf(-np.sqrt((nu + 1) * (1 - r) / (1 + r)), nu + 1)
    L = [f"29 tail dependence, {region} (M = {M}), pairs = {len(I)}, years = {cat.shape[0]}, thresholds = {m130.TH}",
         "category shares: " + ", ".join(f"{np.mean(cat == k):.4f}" for k in range(4)), "",
         "nu      logCL        dlogCL   a1     l1(km)  a2     l2(km)  rho(16km) rho(100) rho(500)  lambda_U(16km)"]
    for nu, ll, th in fits:
        r, (a1, l1, a2, l2) = m130.rho_of(th, np.array([16.0, 100.0, 500.0]))
        L.append(f"{nu:6.1f} {ll:12.1f} {ll - prof.max():9.1f}  {a1:.3f} {l1:7.1f}  {a2:.3f} {l2:7.1f}   "
                 f"{r[0]:.3f}    {r[1]:.3f}   {r[2]:.3f}     {lam(r[0], nu):.3f}")
    vals, cnts = np.unique(nu_boot, return_counts=True)
    L += ["", f"best nu = {fits[int(np.argmax(prof))][0]}",
          f"year-bootstrap distribution of the best nu (B = {m130.NBOOT}): "
          + ", ".join(f"{v:g}: {n}" for v, n in zip(vals, cnts)), f"elapsed {time.time() - t0:.0f} s"]
    return L


def check():
    """Interface check on the pilot, without refitting."""
    L = []
    z = np.load(os.path.join(AN, "out", "wu", "tail_dependence_pilot.npz"))
    lat, lon, cat, st = region_data("pilot")
    # 130's own input: 89's npz at the same cells (130 cells_and_categories, without loading 88's census step)
    p = np.load(os.path.join(AN, "out", "wu", "pacific_fire_other_16km.npz"))
    i = np.rint((p["lat"][0] - lat) / (p["lat"][0] - p["lat"][1])).astype(int)
    j = np.rint((lon - p["lon"][0]) / (p["lon"][1] - p["lon"][0])).astype(int)
    cat_a = categories(np.nan_to_num(p["fire"][:, i, j]) + np.nan_to_num(p["other"][:, i, j]))
    nmis = int((cat != cat_a).sum())
    L.append(f"(1) categories from 28a's records vs 130's input: {nmis} of {cat.size} cell-years differ")
    D = gc_dist(lat, lon)
    I, J, _ = m130.sample_pairs(D, np.random.default_rng(130))
    same_pairs = np.array_equal(I, z["I"]) and np.array_equal(J, z["J"])
    L.append(f"(2) pair sample of seed 130 equals the article's (I, J): {same_pairs}; max |d - article d| "
             f"{np.abs(D[I, J] - z['d']).max():.1e} km")
    d = D[I, J]
    worst = 0.0
    rows = []
    for which, c_ in (("130 input", cat_a), ("28a records", cat)):
        q = m130.margins(c_, st)
        cnt = m130.pair_counts(c_, I, J)
        v = np.array([m130.CL(nu, I, J, d, cnt, q).value(th) for nu, th in zip(z["nus"], z["theta"])])
        rel = np.abs(v / z["logcl"] - 1)
        if which == "28a records":
            worst = rel.max()
        rows.append(f"    {which:12s} max relative difference from the article's logCL {rel.max():.1e}")
    L.append("(3) logCL at the article's theta, every nu:")
    L += rows
    ok = nmis == 0 and same_pairs and worst < 1e-6
    # margins towards the regional mean instead of the state mean (the choice made for the new regions)
    q1 = m130.margins(cat, np.zeros_like(st))
    cnt = m130.pair_counts(cat, I, J)
    v1 = np.array([m130.CL(nu, I, J, d, cnt, q1).value(th) for nu, th in zip(z["nus"], z["theta"])])
    L.append("effect of shrinking the margins to the regional mean (new regions) instead of the state mean, at the "
             "article's theta: logCL change by nu " + ", ".join(f"{nu:g}: {a - b:+.1f}" for nu, a, b in
                                                                  zip(z["nus"], v1, z["logcl"]))
             + f"; best nu {z['nus'][int(np.argmax(v1))]:g} (article {z['nus'][int(np.argmax(z['logcl']))]:g})")
    L.append("interface check: " + ("PASS" if ok else "FAIL -- do not use"))
    print("\n".join(L))
    open(os.path.join(OUT, "29_tail_check.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def fit_region(region):
    """130 main() on a region; same seeds, starts and bootstrap."""
    t0 = time.time()
    rng = np.random.default_rng(130)
    lat, lon, cat, st = region_data(region)
    D = gc_dist(lat, lon)
    I, J, B = m130.sample_pairs(D, rng)
    d = D[I, J]
    q = m130.margins(cat, st)
    counts = m130.pair_counts(cat, I, J)
    starts = [np.array([0.0, 0.8, np.log(15.0), np.log(300.0)]), np.array([1.0, 0.0, np.log(30.0), np.log(800.0)]),
              np.array([-0.5, 1.5, np.log(8.0), np.log(150.0)])]                 # 130 main()
    with Pool(POOL_FIT) as pool:
        fits = pool.map(m130.fit_one, [(nu, I, J, d, counts, q, starts) for nu in m130.NUS])
    fits.sort(key=lambda x: x[0])
    prof = np.array([f[1] for f in fits])
    with Pool(POOL_BOOT) as pool:
        boot = np.array(pool.map(m130.boot_one, [(b, cat, st, I, J, d, [(f[0], f[2]) for f in fits])
                                                 for b in range(m130.NBOOT)]))
    nu_boot = np.array([fits[int(np.argmax(r))][0] for r in boot])
    L = profile_text(region, len(lat), I, cat, fits, prof, nu_boot, t0)
    open(os.path.join(OUT, f"29_tail_{region}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    np.savez(os.path.join(OUT, f"29_tail_{region}.npz"), nus=np.array(m130.NUS), logcl=prof,
             theta=np.array([f[2] for f in fits]), nu_boot=nu_boot, boot=boot, I=I, J=J, d=d, edges=m130.EDGES,
             thresholds=np.array(m130.TH), lat=lat, lon=lon)
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    arg = sys.argv[1]
    if arg == "check":
        check()
    else:
        assert arg in ("se_australia", "mediterranean")
        fit_region(arg)
