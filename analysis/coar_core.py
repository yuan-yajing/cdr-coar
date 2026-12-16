"""Shared functions for the Cooling-at-Risk (RP(7)) analyses.

climate kernel  K(lag) = AGTP_CO2, Psi(T) = int_0^T K, AR6 impulse-response model with carbon-climate feedback
                (cipo_min of the base paper; thermal_scale rescales the thermal response, ECS = 3.0 K x scale)
loss shares     for a contract path C_s and a realised stock S_s on years s = 1..T (stock of year s held over
                [s-1, s]), with loss l_s = C_s - S_s:
                  mass (Lee et al. 2026 CaR)   l_T / C_T
                  cooling (CoaR)               sum_s l_s w_s / sum_s C_s w_s,   w_s = Psi(T-s+1) - Psi(T-s)
                The cooling share is a weighted mean of l_s/C_s (weights C_s w_s >= 0), so it cannot exceed the mass
                share on any path whose lost share l_s/C_s never decreases.
SSC             Storage Security Calculator of Alcalde et al. (2018) as adapted by Lee et al. (2026,
                code/main/figure3/ssc_common.R, ssc_offshore.R, ssc_onshore.R), vectorised over realisations.
"""
import os
import sys
import numpy as np

AN = r"C:\Users\DELL\Desktop\MSD-data\analysis"
ROOT = r"D:\download\CoaR"
OUT = os.path.join(ROOT, "out")
BASE_REPO = os.path.join(AN, "..", "base_repo")
if BASE_REPO not in sys.path:
    sys.path.insert(0, BASE_REPO)
BETA = 0.95


def fire_season():
    """Fire-season (June-September) factors measured ON the pilot grid points (15b_grid_season_ratio.py, gridded
    monthly CMIP6 of the IPCC AR6 Atlas): ratio_rg, the pilot fire-season warming per K of global annual-mean
    warming (2080s; converts regional sensitivities to global ones), and jjas_over_annual by decade.
    14_fire_season_ratio.py got these by rescaling the whole WNA region instead, which gave 1.386 against the
    1.477 measured here, because WNA includes high latitudes whose fire season amplifies less."""
    import json
    return json.load(open(os.path.join(OUT, "15_fire_season_grid.json"), encoding="utf-8"))


def pilot_warming(c):
    """Pilot-mean fire-season warming of the 2030s and the 2080s relative to 2001-2022, K: the annual-mean warming of
    cmip6_deltas.nc at the pilot cells (22 CMIP6 models, mean of SSP2-4.5 and SSP5-8.5) times the June-September /
    annual warming ratio measured at the pilot grid points themselves (15b_grid_season_ratio.py: 1.287 in the 2030s
    and 1.206 in the 2080s). Returns {'near', 'far', 'near_annual', 'far_annual'}."""
    import xarray as xr
    x = xr.open_dataset(os.path.join(AN, "out", "wu", "cmip6_deltas.nc")).dT_mean.mean("scen")
    pts = x.sel(lat=xr.DataArray(c["lat"]), lon=xr.DataArray(c["lon"]), method="nearest")
    an = {"near": float(pts.sel(decade=2030).mean()), "far": float(pts.sel(decade=2080).mean())}
    k = fire_season()["jjas_over_annual"]
    return {"near": an["near"] * k["2030s"], "far": an["far"] * k["2080s"],
            "near_annual": an["near"], "far_annual": an["far"]}


def climate(thermal_scale=1.0):
    from cipo_min.climate import AR6
    m = AR6(feedback=True)
    return m if thermal_scale == 1.0 else m.with_perturbation(thermal_scale=thermal_scale)


def psi_grid(T, thermal_scale=1.0):
    """Psi(0..T) per kg CO2 (K yr); ratios only, so the unit does not matter."""
    g = np.arange(T + 1, dtype=float)
    p = np.zeros(T + 1)
    p[1:] = climate(thermal_scale).iagtp("CO2", g[1:])
    return p


def agtp_per_gt(H, thermal_scale=1.0):
    """AGTP_CO2 at integer lags 0..H-1, K per GtCO2 (lag 0 set to 0: causal, release affects later years)."""
    lag = np.arange(H, dtype=float)
    a = np.zeros(H)
    a[1:] = climate(thermal_scale).agtp("CO2", lag[1:]) * 1e12
    return a


def weights(psi, T):
    s = np.arange(1, T + 1)
    return psi[T - s + 1] - psi[T - s]


def shares(C, S, psi, T):
    """C, S: (T, N) or (T,) contract and realised stock for years 1..T. Returns (mass share, cooling share)."""
    C = np.asarray(C, float)
    S = np.asarray(S, float)
    if C.ndim == 1 and S.ndim == 2:
        C = C[:, None]
    w = weights(psi, T)[:, None] if S.ndim == 2 else weights(psi, T)
    lost = C - S
    return lost[T - 1] / C[T - 1], (lost[:T] * w).sum(0) / (C[:T] * w).sum(0)


def cvar(x, b=BETA):
    q = np.quantile(x, b)
    return q + np.maximum(x - q, 0).mean() / (1 - b)


def risk(x, b=BETA):
    """mean, VaR_b, CVaR_b of a loss sample."""
    return float(np.mean(x)), float(np.quantile(x, b)), float(cvar(x, b))


# ------------------------------------------------------------------------------------------------- SSC
def _rtri(rng, n, a, b, c):
    p = rng.random(n)
    lo = p <= (c - a) / (b - a)
    out = np.empty(n)
    out[lo] = a + np.sqrt(p[lo] * (b - a) * (c - a))
    out[~lo] = b - np.sqrt((1 - p[~lo]) * (b - a) * (b - c))
    return out


def ssc_params(rng, n, scenario):
    on = scenario == "onshore"
    P = dict(
        CO2target=np.full(n, 1.2e10),
        injectperWell=rng.normal(0.75e6, 0.00415e6, n),
        InjectionPeriod=np.full(n, 30.0),
        meanPlumeArea=rng.lognormal(-0.7595, 0.1763, n),
        ActiveWellFreq=rng.lognormal(-2.89, 0.7, n) if on else rng.lognormal(-2.17, 0.6, n),
        SlowLeakInjector=rng.normal(158.5, 5.2, n),
        MinorBlowFreq=rng.uniform(0.062, 0.0762, n),
        MinorBlowout=np.exp(rng.lognormal(1.27, 0.0397, n)),
        MajorBlowFreq=rng.normal(1.35e-4, 4.4e-5, n) if on else rng.normal(1.48e-4, 3.33e-5, n),
        CO2MajorBlowout=np.exp(rng.lognormal(2.57, 0.045, n)),
        KnownWellDensity=rng.uniform(2.25, 2.75, n) if on else rng.uniform(0.4, 0.48, n),
        wellUnderEst=rng.uniform(1.1, 2, n) if on else np.ones(n),
        UnPlugWells=np.full(n, 0.3 if on else 0.0),
        DegradWells=rng.lognormal(-2.89, 0.7, n) if on else rng.lognormal(-2.17, 0.6, n),
        IntactHighRate=rng.uniform(0.049, 0.0595, n),
        IntactDegrad=np.zeros(n),
        PlugBlowoutYear=rng.lognormal(-8.6125, 0.23, n),
        BlowoutWellYear=rng.uniform(1e-5, 1e-4, n),
        CO2largeBlowout=rng.lognormal(13.4, 0.35, n),
        CO2degraded=rng.uniform(270, 330, n),
        CO2intactHigh=rng.uniform(207, 253, n),
        CO2intactLow=rng.uniform(0.0036, 0.0044, n),
        NatLeakRate=rng.lognormal(0.693, 0.37, n),
        A=_rtri(rng, n, 3, 53, 12),
        B=rng.uniform(0.0143, 0.5, n),
        res_sat=rng.normal(0.58, 0.0286, n),
        migration=np.ones(n),
    )
    return P


def _ab_setup(p, ActiveWellsAB1):
    KWD = p["KnownWellDensity"]
    TrueWD = KWD * p["wellUnderEst"]
    UnKWD = TrueWD - KWD
    KnownUnPlug = KWD * p["UnPlugWells"]
    UnKnownUnPlug = UnKWD * p["UnPlugWells"]
    KnownPlug = KWD * (1 - p["UnPlugWells"])
    UnKnownPlug = UnKWD * (1 - p["UnPlugWells"])
    KnownDegPlug = KnownPlug * p["DegradWells"]
    UnKnownIntactPlug = UnKnownPlug * (1 - p["DegradWells"])
    KnownIntactPlug = KnownPlug * (1 - p["DegradWells"])
    # AB1
    RemUnPlug = KnownUnPlug
    RemDegPlug = KnownDegPlug * p["IntactDegrad"]
    KnownIntactWells = RemDegPlug + RemUnPlug + KnownIntactPlug
    KnownDegWells = KnownDegPlug - RemDegPlug
    UnKnownDegWells = UnKnownPlug * p["DegradWells"]
    BlowoutUnPlugged = UnKnownUnPlug / p["InjectionPeriod"]
    BlowoutPlugYear = p["PlugBlowoutYear"] / p["InjectionPeriod"]
    BlowoutKnownKmYear = BlowoutPlugYear * KWD
    BlowoutUnKnownKmYear = UnKnownPlug * BlowoutPlugYear
    CO2blowout = (BlowoutKnownKmYear + BlowoutUnKnownKmYear + BlowoutUnPlugged) * p["CO2largeBlowout"]
    TotalDegWells = UnKnownDegWells + KnownDegWells
    TotalIntWells = UnKnownIntactPlug + KnownIntactWells
    High = TotalIntWells * p["IntactHighRate"]
    Low = TotalIntWells - High
    AB1 = CO2blowout + TotalDegWells * p["CO2degraded"] + High * p["CO2intactHigh"] + Low * p["CO2intactLow"]
    # AB2
    UnKnownBlewOut = BlowoutUnKnownKmYear * p["InjectionPeriod"]
    UnKnownUnRemediated = UnKnownDegWells - UnKnownBlewOut
    NewTotalWells = TrueWD + ActiveWellsAB1
    KnownWellsAB2 = KnownIntactWells + ActiveWellsAB1 + UnKnownUnPlug + UnKnownBlewOut + KnownDegWells
    UnKHigh = UnKnownIntactPlug * p["IntactHighRate"]
    UnKLow = UnKnownIntactPlug * (1 - p["IntactHighRate"])
    AB2 = (p["BlowoutWellYear"] * NewTotalWells * p["CO2largeBlowout"] + UnKnownUnRemediated * p["CO2degraded"]
           + UnKHigh * p["CO2intactHigh"] + (KnownWellsAB2 + UnKLow) * p["CO2intactLow"])
    return AB1, AB2


def ssc_paths(p, T):
    """Injected and cumulative leaked CO2 (t) for years 1..T, shape (T, n); free-CO2 truncation as in SSCBase
    (after the first year with free CO2 <= 0 leakage is frozen; for T <= 1000 it does not occur in practice).
    Also returns 'trunc', the share of realisations with any year of free CO2 <= 0."""
    Q = p["CO2target"]
    t = np.arange(1, T + 1, dtype=float)[:, None]
    annual = Q / p["InjectionPeriod"]
    wells = annual / p["injectperWell"]
    leakNat = Q * p["meanPlumeArea"] / 1e6 * p["NatLeakRate"]
    leakAct = wells * (p["SlowLeakInjector"] * p["ActiveWellFreq"] + p["MinorBlowFreq"] * p["MinorBlowout"]
                       + p["CO2MajorBlowout"] * p["MajorBlowFreq"])
    AB1, AB2 = _ab_setup(p, wells / Q / p["meanPlumeArea"] * 1e6)
    lab1, lab2 = Q * p["meanPlumeArea"] * AB1 / 1e6, Q * p["meanPlumeArea"] * AB2 / 1e6
    inj = np.where(t <= 30, Q * t / 30, Q)
    rate = np.where(t <= 30, (leakNat + leakAct + lab1) * inj / Q,
                    (p["A"] + (100 - p["A"]) * np.exp(-p["B"] * (t - 31))) * (leakNat + lab2) / 100)
    cum = np.empty_like(rate)
    cum[0] = 0.5 * rate[0]
    cum[1:] = cum[0] + np.cumsum(0.5 * (rate[1:] + rate[:-1]), 0)
    mint = (inj - cum) * (-1.669497e-13 * t ** 3 + 2.903893e-9 * t ** 2 + 1.403357e-5 * t)
    solt = (inj - cum) * 0.204 * t ** 0.0342144145
    rest = (inj - (mint + solt)) * (1 - (1 - p["res_sat"]) ** p["migration"])
    free = inj - (mint + solt + cum + rest)
    bad = free <= 0
    trunc = bad.any(0)
    if trunc.any():
        first = np.where(trunc, bad.argmax(0), T)
        k = np.arange(T)[:, None]
        cum = np.where(k >= first[None, :], cum[np.clip(first - 1, 0, T - 1), np.arange(cum.shape[1])][None, :], cum)
    return inj, cum, float(trunc.mean())


# ----------------------------------------------------------------------------------- Lee forest dynamics
LEE = os.path.join(ROOT, r"refs\lee2026_zenodo\x\CarbonAtRisk")
LEE_REGIONS = {"California": ("USA_5_1", 4199153.0, 0.020), "Mato Grosso": ("BRA_12_1", 33457237.0, 0.030),
               "Papua": ("IDN_23_1", 26681536.0, 0.015)}


def lee_burn_fractions(region):
    code, area, r = LEE_REGIONS[region]
    a = np.genfromtxt(os.path.join(LEE, "data", "effis_cache", f"effis_fire_{code}.csv"), delimiter=",",
                      names=True, dtype=None, encoding="utf-8")
    return np.asarray(a["lc1"], float) / area, r


def lee_intact(bf, r, T, N, rng, gamma=0.005):
    """Fraction of the original stock intact, years 1..T, shape (T, N)."""
    U = np.ones(N)
    out = np.empty((T, N))
    for t in range(1, T + 1):
        b = np.minimum(rng.choice(bf, N, replace=True) * (1 + gamma * (t - 1)), 1.0)
        U = np.clip(U * (1 - b) + (1 - U) * r, 0, 1)
        out[t - 1] = U
    return out


# ------------------------------------------------------------------------------------------ pilot model
def _load(name, path):
    import importlib.util as ilu
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def pilot():
    """The pilot model of the CDR article (cwd switched to its analysis folder). Returns (md, m90, m131)."""
    os.chdir(AN)
    if AN not in sys.path:
        sys.path.insert(0, AN)
    m131 = _load("m131", "131_annual_engine.py")
    m90 = _load("m90", "90_plan_portfolio_west.py")
    return m90.Model("ssp370", 1.0), m90, m131
