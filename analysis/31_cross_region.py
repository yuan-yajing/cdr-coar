"""31 - Cross-region risk without costs (decision of 2026-12-11): risk discount factors, break-even cost
ratios, and the diversification of an equal-weight three-region portfolio.

Per region the stand-alone uniform afforestation portfolio of 30b (SSP3-7.0, 100 yr, main engine of 131), base rate
Cox_clim without floor in all three regions (27: the floor exists for the US only), each of 30b's fire responses.
  risk discount factor  1 - s, s = CoaR_0.95 (share of contracted cooling lost at the 95% level): a buyer divides
                        the price per contracted pte by it to get the price per pte that survives at that level
  break-even cost ratio (1 - s_A) / (1 - s_B): region A is the better buy at the 95% level iff its cost per
                        contracted pte is below that ratio times region B's; no cost data enter
Pooled portfolio: equal contracted cooling in the three regions, so the pooled loss share is the mean of the three.
Dependence across regions, bracketed because it is not identified by any data used here:
  common climate response  the shared multipliers xi_fire, xi_other of 131 are the same draw in every region (one
                           global realisation of the response), latent fields independent across regions (the
                           regions are thousands of km apart; each region's fitted correlation at 1,500 km, the
                           largest distance 130 fits, is printed as the check)
  independent              the scenario index of each region permuted independently (seed 31): nothing shared
Diversification benefit = 1 - CoaR95(pooled) / mean of the stand-alone CoaR95. Euler allocation of CoES95 to the
regions: mean of L_r / 3 over the 200 worst of K = 4,000 pooled scenarios (exact tail, no atom).
Engine: 30b's, with xi drawn from seed 131 exactly as 131/09 do (the pilot's xi are 09's) and the latent fields and
chi-square mixing from a seed per region (1311, 1312, 1313), so that the regions do not share random numbers. The
pilot's stand-alone results therefore differ from 30b's by Monte Carlo noise only; that difference is reported.

Usage: python -E -P 31_cross_region.py
Output: out/31_cross_region.txt, out/31_cross_region.npz
"""
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


m30 = load("m30b", os.path.join(HERE, "30b_century_region.py"))
cc, OUT, WU = m30.cc, m30.OUT, m30.WU
REGIONS = m30.REGIONS
K, BETA, NT = 4000, 0.95, 200
CASES = [("-", "process")] + [(c, n) for c in ("cur", "lag") for n in m30.CASES]
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def inputs(region, md, m90, m131):
    """Cells, base rates (no floor), multipliers per case (process recomputed, temperature ones from 30b's npz)."""
    import pandas as pd
    if region == "pilot":
        lat, lon, groups = md.c["lat"], md.c["lon"], md.c["state"]
        hz = np.load(os.path.join(WU, "cox_hazard.npz"))
        rf, ro = hz["Cox_clim_fire"], hz["Cox_clim_other"]
    else:
        cl = pd.read_csv(os.path.join(OUT, f"cox_{region}_cells.csv"), float_precision="round_trip")
        lat, lon, groups = cl.lat.values, cl.lon.values, np.zeros(len(cl), int)
        h = np.load(os.path.join(OUT, "28c_cox_hazard_region.npz"))
        rf, ro = h[f"{region}_fire"], h[f"{region}_other"]
    (fn, ff), _ = m30.multipliers(lat, lon, groups, "fire", "ssp370")
    (on, of), _ = m30.mult_other(lat, lon, groups)
    z = np.load(os.path.join(OUT, "30b_century_region.npz"))
    cases = []
    for conv, nm in CASES:
        a, b = (fn, ff) if nm == "process" else z[f"mult|{region}|{conv}_{nm}"]
        cases.append((rf, ro, a, b))
    nu, par = m30.dependence(region, m131)
    return lat, lon, cases, on, of, nu, par, m30.SIGMA[region]


def engine_x(lat, lon, dl, binf, sig, nu, par, on, of, cases, m90, m131, seed_z, seed_xi=131):
    """30b engine_r with separate streams: xi from seed_xi (first K normals fire, next K other, as 131/09),
    latent fields and chi-square mixing from seed_z."""
    from scipy.special import stdtr
    H, M = len(dl), len(lat)
    D = m90.m88.gc_dist(lat, lon)
    Lc = np.linalg.cholesky(m131.corr_matrix(D, par) + 1e-9 * np.eye(M))
    dH = []
    for rf, ro, a, b in cases:
        Hf, Ho = m90.path(rf, a, b)[0], m90.path(ro, on, of)[0]
        dH.append([np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0) for Hc in (Hf, Ho)])
    rx = np.random.default_rng(seed_xi)
    mult = [np.exp(s * rx.standard_normal(K) - s * s / 2) for s in sig]
    rng = np.random.default_rng(seed_z)
    alive = [np.ones((K, M), bool) for _ in cases]
    T = [np.full((K, M), H, np.int16) for _ in cases]
    for t in range(H):
        for j in (0, 1):
            Z = (Lc @ rng.standard_normal((M, K))).T
            E = -np.log(stdtr(nu, Z / np.sqrt(rng.chisquare(nu, K) / nu)[:, None]))
            for c in range(len(cases)):
                ev = alive[c] & (E < mult[j][:, None] * dH[c][j][t][None, :])
                T[c][ev] = t
                alive[c] &= ~ev
    return [np.where(T[c] < H, dl[np.minimum(T[c], H - 1)], 0).mean(1) / binf for c in range(len(cases))]


def tail_stats(Ls):
    """Ls: (3, K) stand-alone loss shares. Pooled = mean; CoaR, CoES and the Euler shares of CoES."""
    P = Ls.mean(0)
    q = np.quantile(P, BETA)
    idx = np.argsort(P)[-NT:]
    coes = P[idx].mean()
    euler = Ls[:, idx].mean(1) / 3 / coes
    return q, coes, euler


def main():
    t0 = time.time()
    md, m90, m131 = cc.pilot()
    say(__doc__.split("\n")[0])
    m130 = load("m130", os.path.join(cc.AN, "130_tail_dependence.py"))
    L = {}
    for r, region in enumerate(REGIONS):
        lat, lon, cases, on, of, nu, par, sig = inputs(region, md, m90, m131)
        rho = par["a1"] * np.exp(-1500 / par["l1"]) + par["a2"] * np.exp(-1500 / par["l2"])
        say(f"{region}: {len(lat):,} cells, nu {nu:g}, correlation at 1,500 km {rho:.1e}; engine ...")
        L[region] = np.array(engine_x(lat, lon, md.dl, md.binf, sig, nu, par, on, of, cases, m90, m131, 1311 + r))
        say(f"  done ({time.time() - t0:.0f} s)")
    z30 = np.load(os.path.join(OUT, "30b_century_region.npz"))
    say("")
    say("Stand-alone (no floor): CoaR95 and the risk discount factor 1 - s; in brackets 30b's CoaR95 (one stream)")
    say(f"  {'conv':4s} {'response':16s} " + " ".join(f"{r:>24s}" for r in REGIONS))
    for c, (conv, nm) in enumerate(CASES):
        cells = []
        for region in REGIONS:
            q = np.quantile(L[region][c], BETA)
            q30 = np.quantile(z30[f"Lc|{region}|no floor|{conv}|{nm}"], BETA)
            cells.append(f"{q:.3f} ({q30:.3f}) 1-s {1 - q:.3f}")
        say(f"  {conv:4s} {nm:16s} " + " ".join(f"{x:>24s}" for x in cells))
    say("")
    say("Break-even cost ratios (1 - s_A) / (1 - s_B), 95% level: A is the better buy iff cost_A < ratio x cost_B")
    pairs = [("se_australia", "pilot"), ("mediterranean", "pilot"), ("se_australia", "mediterranean")]
    say(f"  {'conv':4s} {'response':16s} " + " ".join(f"{a[:3] + '/' + b[:3]:>10s}" for a, b in pairs))
    for c, (conv, nm) in enumerate(CASES):
        s = {r: np.quantile(L[r][c], BETA) for r in REGIONS}
        say(f"  {conv:4s} {nm:16s} " + " ".join(f"{(1 - s[a]) / (1 - s[b]):10.3f}" for a, b in pairs))
    say("")
    say("Equal-weight three-region portfolio: CoaR95 pooled vs mean stand-alone, diversification benefit, "
        "Euler shares of CoES95 (pilot / se_australia / mediterranean)")
    perm = np.random.default_rng(31)
    P = {r: perm.permutation(K) for r in REGIONS}
    store = {}
    for c, (conv, nm) in enumerate(CASES):
        Ls = np.vstack([L[r][c] for r in REGIONS])
        Li = np.vstack([L[r][c][P[r]] for r in REGIONS])
        mean_sa = np.mean([np.quantile(x, BETA) for x in Ls])
        for lab, X in (("common xi", Ls), ("independent", Li)):
            q, coes, eu = tail_stats(X)
            say(f"  {conv:4s} {nm:16s} {lab:12s} pooled {q:.3f} vs mean stand-alone {mean_sa:.3f}: benefit "
                f"{1 - q / mean_sa:+.1%}; CoES95 {coes:.3f}, Euler " + " / ".join(f"{e:.1%}" for e in eu))
        store.update({f"L|{r}|{conv}|{nm}": L[r][c] for r in REGIONS})
    say(f"\nrun time {time.time() - t0:.0f} s")
    np.savez_compressed(os.path.join(OUT, "31_cross_region.npz"), **store)
    with open(os.path.join(OUT, "31_cross_region.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
