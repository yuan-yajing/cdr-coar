"""01 - Benchmark against Lee et al. (2026, Nature Climate Change): carbon at risk (CaR) of their single-project forest
simulation, reproduced in Python, and cooling at risk (CoaR) of the same simulated stock paths.

Lee et al. model (Methods; code/0_funcs/fire_funcs.R of Zenodo 10.5281/zenodo.22877463), per realisation:
    beta_t  resampled with replacement from the 2002-2023 EFFIS record, burn fraction = lc1 burned / lc1 area
    beta~_t = min(beta_t (1 + gamma (t - 1)), 1),  gamma = 0.005
    U_t     = clamp(U_{t-1} (1 - beta~_t) + (1 - U_{t-1}) r, 0, 1),  U_0 = 1;  r = 2.0% (California),
              3.0% (Mato Grosso), 1.5% (Papua)
    CaR_95(T) = 95th percentile of 1 - U_T                                          (mass, share of contract)
Cooling at risk on the same paths (stock-path form of the cooling functional, RP(7) Eq. 2, exact for a stock that is
constant within each year):
    B^_T  = sum_{s=1}^{T} U_s w_s,   w_s = Psi(T - s + 1) - Psi(T - s),   B_T = Psi(T)
    CoaR_95(T) / B_T = 95th percentile of sum_s (1 - U_s) w_s / Psi(T)              (share of contracted cooling)
Psi = integrated AGTP_CO2 of the AR6 model with carbon-climate feedback (cipo). CVaR95 (CoES) in both units.
Inputs (read only): refs/lee2026_zenodo/x/CarbonAtRisk/data/effis_cache/effis_fire_*.csv and the lc1 forest areas
of effis_forest_*.rds (values copied below from readRDS).
Output: D:/download/CoaR/out/01_lee_benchmark.txt, .npz
"""
import os
import sys
import numpy as np

ROOT = r"D:\download\CoaR"
LEE = os.path.join(ROOT, r"refs\lee2026_zenodo\x\CarbonAtRisk")
OUT = os.path.join(ROOT, "out")
sys.path.insert(0, r"C:\Users\DELL\Desktop\MSD-data\base_repo")

REGIONS = {   # file code: (name, lc1 forest area ha from effis_forest_<code>.rds, regrowth rate)
    "USA_5_1": ("California", 4199153.0, 0.020),
    "BRA_12_1": ("Mato Grosso", 33457237.0, 0.030),
    "IDN_23_1": ("Papua", 26681536.0, 0.015),
}
LEE_REPORTED = {   # outputs/intermediate/figure2_numbers.csv, car_95 in kg per tonne
    "California": {30: 475.3, 100: 648.8, 200: 730.6},
    "Mato Grosso": {30: 361.4, 100: 506.4, 200: 587.4},
    "Papua": {30: 22.6, 100: 49.4, 200: 74.4},
}
N, TMAX, GAMMA, BETA, SEED = 5000, 200, 0.005, 0.95, 2026
HORIZONS = (10, 30, 50, 100, 150, 200)


def burn_fractions(code, area):
    a = np.genfromtxt(os.path.join(LEE, "data", "effis_cache", f"effis_fire_{code}.csv"), delimiter=",",
                      names=True, dtype=None, encoding="utf-8")
    return np.asarray(a["lc1"], float) / area, np.asarray(a["year"], int)


def simulate(bf, r, rng):
    U = np.ones(N)
    path = np.empty((TMAX + 1, N))
    path[0] = U
    for t in range(1, TMAX + 1):
        b = np.minimum(rng.choice(bf, N, replace=True) * (1 + GAMMA * (t - 1)), 1.0)
        U = np.clip(U * (1 - b) + (1 - U) * r, 0, 1)
        path[t] = U
    return path


def psi_grid():
    from cipo_min.climate import AR6
    g = np.arange(TMAX + 1, dtype=float)
    p = np.zeros(TMAX + 1)
    p[1:] = AR6(feedback=True).iagtp("CO2", g[1:])
    return p


def cvar(x, b=BETA):
    q = np.quantile(x, b)
    return q + np.maximum(x - q, 0).mean() / (1 - b)


def cooling_loss_share(path, psi, T):
    s = np.arange(1, T + 1)
    w = psi[T - s + 1] - psi[T - s]
    return ((1 - path[1:T + 1]) * w[:, None]).sum(0) / psi[T]


def main():
    psi = psi_grid()
    rng = np.random.default_rng(SEED)
    lines = [__doc__.split("\n")[0], "", f"N = {N} realisations, gamma = {GAMMA}, seed {SEED}", ""]
    store = {}
    for code, (name, area, r) in REGIONS.items():
        bf, yrs = burn_fractions(code, area)
        path = simulate(bf, r, rng)
        lines.append(f"{name}: {yrs.min()}-{yrs.max()}, mean burn fraction {100 * bf.mean():.2f}%/yr, max "
                     f"{100 * bf.max():.1f}%, regrowth r = {100 * r:.1f}%/yr")
        lines.append(f"  {'T':>4s} {'E[mass]':>8s} {'CaR95':>7s} {'Lee':>6s} {'CVaR95':>7s} | {'E[cool]':>8s} "
                     f"{'CoaR95':>7s} {'CoES95':>7s} | {'CoaR/CaR':>8s} {'tail C':>7s} {'tail Co':>8s}")
        rows = []
        for T in HORIZONS:
            Lm = 1 - path[T]
            Lc = cooling_loss_share(path, psi, T)
            car, coar = np.quantile(Lm, BETA), np.quantile(Lc, BETA)
            lee = LEE_REPORTED[name].get(T)
            rows.append((T, Lm.mean(), car, cvar(Lm), Lc.mean(), coar, cvar(Lc)))
            lines.append(f"  {T:4d} {100 * Lm.mean():7.1f}% {100 * car:6.1f}% "
                         f"{(f'{lee / 10:5.1f}%' if lee else '     -'):>6s} {100 * cvar(Lm):6.1f}% | "
                         f"{100 * Lc.mean():7.1f}% {100 * coar:6.1f}% {100 * cvar(Lc):6.1f}% | "
                         f"{coar / car:8.3f} {100 * (car - Lm.mean()):6.1f}  {100 * (coar - Lc.mean()):7.1f}")
        store[name] = np.array(rows)
        lines.append("")
    lines += ["E[.] = expected loss (contracting gap), tail = CaR or CoaR minus expected loss (tail component, points);",
              "all as % of the contracted quantity (mass) or of the contracted no-reversal cooling Psi(T)."]
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUT, "01_lee_benchmark.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.savez_compressed(os.path.join(OUT, "01_lee_benchmark.npz"), psi=psi, **{k.replace(" ", "_"): v
                                                                             for k, v in store.items()})


if __name__ == "__main__":
    main()
