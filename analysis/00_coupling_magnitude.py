"""00 - Magnitude of the endogenous reversal-climate coupling (RP(7), Sec. 4.3) on the 1,803 pilot cells.

Engine: the main configuration of script 131 (t copula of annual events, independent years, shared climate-response
multiplier per mechanism), stepped forward year by year for both mechanisms together. In year t the hazard increment
of cell i is multiplied by exp(k * b_i * dTg(t)), where
    dTg(t) = sum_{s<t} AGTP_CO2(t - s) R(s)        (extra global warming from earlier reversal releases, K)
    b_i    = ln(m_far,i) / dTg_far                 (hazard response per K of global warming implied by the pilot's
                                                    SSP3-7.0 far multipliers: ISIMIP3b fire, CMIP6 soil-moisture
                                                    drought for other disturbance; pattern scaling)
    k      = 1 (pilot-implied) or 3 (stress test).
The kernel is causal, so every realisation is solved exactly by the forward step; no fixed-point iteration.
Fleet: afforestation with final stock S GtCO2 (A(t) = 1 - exp(-t/28)), uniform over the pilot cells, releasing
    comonotone  R_k(s) = S * A(s) * (cells of realisation k reversing in s) / M        (upper bound)
    mean field  R(s)   = mean over realisations of R_k(s)                               (all realisations advance in
                                                                                         lockstep, so the mean of
                                                                                         earlier years is known)
All cases use the same random numbers, so differences from the uncoupled case have small Monte Carlo error.
Output: D:/download/CoaR/out/00_coupling_magnitude.txt and .npz
Run:    python -I 00_coupling_magnitude.py   (reads the pilot inputs of the CDR analysis folder)
"""
import os
import sys
import time
import importlib.util as ilu
import numpy as np
from scipy.special import stdtr

AN = r"C:\Users\DELL\Desktop\MSD-data\analysis"
OUT = r"D:\download\CoaR\out"
os.makedirs(OUT, exist_ok=True)
os.chdir(AN)
sys.path.insert(0, AN)
sys.path.insert(0, os.path.join(AN, "..", "base_repo"))

K, SEED, BETA = 4000, 2026, 0.95
TAU_G = 28.0
CASES = [("none", 0.0, 0)] + [("como", S, k) for S in (1, 10, 100, 500) for k in (1, 3)] \
        + [("mf", S, k) for S in (10, 100, 500) for k in (1, 3)]


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def global_warming_far():
    """Global area-weighted multi-model warming of the 2080s relative to 2001-2022, SSP3-7.0 taken as the mean of
    SSP2-4.5 and SSP5-8.5 (the convention of script 90 for the drought multiplier)."""
    import xarray as xr
    d = xr.open_dataset("out/wu/cmip6_deltas.nc")
    w = np.cos(np.deg2rad(d.lat))
    g = d.dT_mean.sel(decade=2080).weighted(w).mean(("lat", "lon"))
    return float(g.mean("scen")), {str(s): float(g.sel(scen=s)) for s in d.scen.values}


def agtp_per_gt(H):
    """AGTP_CO2 at lags 0..H-1 years, K per GtCO2, AR6 model with carbon-climate feedback (cipo)."""
    from cipo_min.climate import AR6
    lag = np.arange(H, dtype=float)
    a = np.zeros(H)
    a[1:] = AR6(feedback=True).agtp("CO2", lag[1:]) * 1e12
    return a


def cvar(x, b=BETA):
    q = np.quantile(x, b)
    return q + np.maximum(x - q, 0).mean() / (1 - b)


def run():
    t0 = time.time()
    m131 = _load("m131", "131_annual_engine.py")
    m90 = _load("m90", "90_plan_portfolio_west.py")
    md = m90.Model("ssp370", 1.0)
    H, M = md.Hf.shape[0], md.M
    D = m90.m88.gc_dist(md.c["lat"], md.c["lon"])
    f = m131.fitted()
    nu, par = f["nu"], f["t"]
    Lc = np.linalg.cholesky(m131.corr_matrix(D, par) + 1e-9 * np.eye(M))

    _, ff = m90.m88.multipliers(md.c, "fire", "ssp370")
    _, of = m90.mult_other(md.c, "ssp370")
    dTg_far, dTg_by = global_warming_far()
    b = {"f": np.log(np.maximum(ff, 1e-6)) / dTg_far, "o": np.log(np.maximum(of, 1e-6)) / dTg_far}
    agtp = agtp_per_gt(H)
    A = 1 - np.exp(-(np.arange(H) + 0.5) / TAU_G)

    rng = np.random.default_rng(SEED)
    dH = {j: np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0) for j, Hc in (("f", md.Hf), ("o", md.Ho))}
    sig = {"f": md.sig_f, "o": md.sig_o}
    mult = {j: np.exp(sig[j] * rng.standard_normal(K) - sig[j] ** 2 / 2) for j in ("f", "o")}

    nC = len(CASES)
    alive = [np.ones((K, M), bool) for _ in range(nC)]
    T = [np.full((K, M), H, np.int16) for _ in range(nC)]
    R = np.zeros((nC, K, H))                    # releases, GtCO2 per year
    dT_rec = np.zeros((nC, K, H))               # extra global warming used in year t, K
    for t in range(H):
        dT = np.zeros((nC, K))
        if t > 0:
            w = agtp[t - np.arange(t)]          # lags t - s for s = 0..t-1
            for c, (mode, S, k) in enumerate(CASES):
                if mode == "como":
                    dT[c] = R[c, :, :t] @ w
                elif mode == "mf":
                    dT[c] = R[c, :, :t].mean(0) @ w
        dT_rec[:, :, t] = dT
        for j in ("f", "o"):
            Z = (Lc @ rng.standard_normal((M, K))).T
            U = stdtr(nu, Z / np.sqrt(rng.chisquare(nu, K) / nu)[:, None])
            base = mult[j][:, None] * dH[j][t][None, :]
            for c, (mode, S, k) in enumerate(CASES):
                if mode == "none":
                    q = base
                else:
                    q = base * np.exp(k * b[j][None, :] * dT[c][:, None])
                ev = alive[c] & (U > np.exp(-q))
                T[c][ev] = t
                alive[c] &= ~ev
        for c, (mode, S, k) in enumerate(CASES):
            if S > 0:
                R[c, :, t] = S * A[t] * (T[c] == t).sum(1) / M
        if t % 20 == 0:
            print(f"year {t}: {time.time() - t0:.0f} s", flush=True)
    return dict(md=md, T=T, R=R, dT=dT_rec, b=b, dTg_far=dTg_far, dTg_by=dTg_by, agtp=agtp, A=A, nu=nu, t0=t0)


def report(r):
    md, H = r["md"], r["md"].Hf.shape[0]
    dl, binf, A = md.dl, md.binf, r["A"]
    rows, Lc_all, Lm_all = [], [], []
    for c, (mode, S, k) in enumerate(CASES):
        Tc = r["T"][c]
        hit = Tc < H
        Lc = np.where(hit, dl[np.minimum(Tc, H - 1)], 0.0).mean(1) / binf      # share of no-reversal cooling
        Lm = np.where(hit, A[np.minimum(Tc, H - 1)], 0.0).mean(1) / A[-1]     # share of final stock
        Lc_all.append(Lc)
        Lm_all.append(Lm)
    boot = np.random.default_rng(7).integers(0, K, (300, K))
    L0c, L0m = Lc_all[0], Lm_all[0]
    q0c, q0m = np.quantile(L0c, BETA), np.quantile(L0m, BETA)
    es0 = cvar(L0c)
    lines = [__doc__.split("\n")[0], "",
             f"pilot cells M = {md.M}, realisations K = {K}, t copula nu = {r['nu']:g}, SSP3-7.0, horizon {H} yr",
             f"global warming 2080s vs 2001-2022: SSP2-4.5 {r['dTg_by']['ssp245']:.2f} K, SSP5-8.5 "
             f"{r['dTg_by']['ssp585']:.2f} K, SSP3-7.0 (mean) {r['dTg_far']:.2f} K",
             f"hazard response per K global warming, median over cells: fire {np.median(r['b']['f']):.3f}, "
             f"other {np.median(r['b']['o']):.3f}  (5-95%: fire {np.quantile(r['b']['f'], .05):.3f}-"
             f"{np.quantile(r['b']['f'], .95):.3f}, other {np.quantile(r['b']['o'], .05):.3f}-"
             f"{np.quantile(r['b']['o'], .95):.3f})",
             f"AGTP_CO2 per GtCO2 (feedback): 10 yr {r['agtp'][10]:.2e} K, 50 yr {r['agtp'][50]:.2e} K, "
             f"99 yr {r['agtp'][99]:.2e} K", "",
             f"uncoupled: E[cooling loss] {L0c.mean():.4f}, CoaR95 {q0c:.4f}, CoES95 {es0:.4f} (share of b_inf = "
             f"{binf:.2f}); carbon E {L0m.mean():.4f}, CaR95 {q0m:.4f}", "",
             f"{'fleet':6s} {'S GtCO2':>8s} {'k':>2s} {'dT2120 mean':>11s} {'p95':>8s} {'E[L] %':>8s} "
             f"{'CoaR95 %':>9s} {'(5-95% boot)':>15s} {'CoES95 %':>9s} {'CaR95 %':>8s}"]
    for c, (mode, S, k) in enumerate(CASES):
        if c == 0:
            continue
        Lc, Lm = Lc_all[c], Lm_all[c]
        rel = lambda a, a0, fn: 100 * (fn(a) / fn(a0) - 1)
        bq = np.array([np.quantile(Lc[i], BETA) / np.quantile(L0c[i], BETA) - 1 for i in boot]) * 100
        dT_end = r["dT"][c][:, -1]
        rows.append((mode, S, k, dT_end.mean(), np.quantile(dT_end, .95), rel(Lc, L0c, np.mean),
                     rel(Lc, L0c, lambda x: np.quantile(x, BETA)), np.quantile(bq, .05), np.quantile(bq, .95),
                     rel(Lc, L0c, cvar), rel(Lm, L0m, lambda x: np.quantile(x, BETA))))
        lines.append(f"{mode:6s} {S:8g} {k:2d} {dT_end.mean():11.4f} {np.quantile(dT_end, .95):8.4f} "
                     f"{rows[-1][5]:+8.2f} {rows[-1][6]:+9.2f} {rows[-1][7]:+7.2f}..{rows[-1][8]:+6.2f} "
                     f"{rows[-1][9]:+9.2f} {rows[-1][10]:+8.2f}")
    lines += ["", "columns: extra global warming in 2120 from fleet reversals (mean, 95th pct over realisations);",
              "relative change (%) of expected cooling loss, CoaR95, CoES95 (cooling units) and CaR95 (carbon) vs",
              "uncoupled with the same random numbers; boot = 5-95% of 300 bootstrap resamples of the CoaR95 ratio.",
              f"run time {time.time() - r['t0']:.0f} s"]
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUT, "00_coupling_magnitude.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.savez_compressed(os.path.join(OUT, "00_coupling_magnitude.npz"), cases=np.array(CASES, dtype=object),
                        Lc=np.array(Lc_all), Lm=np.array(Lm_all), dT_end=r["dT"][:, :, -1], rows=np.array(rows),
                        b_f=r["b"]["f"], b_o=r["b"]["o"], agtp=r["agtp"])


if __name__ == "__main__":
    report(run())
