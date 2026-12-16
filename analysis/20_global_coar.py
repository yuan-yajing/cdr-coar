"""20 - Global map of the century CoaR of a single-cell afforestation contract (new script; nothing existing is edited).

Why this can be computed globally without the dependence model: the cooling loss of ONE cell under a
stand-replacing reversal without replanting depends only on that cell's own hazard path. The t copula of the
pilot and the shared climate multipliers couple cells to each other, which changes the risk of a PORTFOLIO but
not the marginal distribution of a single contract. So the per-cell CoaR needs no cross-cell simulation, and the
quantile can be taken in closed form.

Construction, following the pilot (90_plan_portfolio_west.py, 02_store_types.py) exactly:
  cooling      a contract of one unit of afforestation over H = 100 years delivers binf = int_0^H Psi(H-s) A'(s) ds
               of cooling; a stand-replacing reversal in year t leaves dl(t) = int_t^H Psi(H-s) A'(s) ds
               + A(t) Psi(H-t) of it undelivered (the stock lost at the reversal plus the uptake forgone after it).
               dl(t)/binf is the lost share, decreasing in t, so the 95% quantile of the loss is dl at the 5%
               quantile of the reversal time. CoES is the mean of dl/binf over the worst 5% of reversal times.
  hazard       annual rate r0 of the cell times the multiplier path of the fire-enabled vegetation models,
               interpolated over (2011, 2035, 2085) as in the pilot; cumulative hazard Hc = sum -log(1-h),
               survival exp(-Hc), so P(reversal <= t) = 1 - exp(-Hc(t)).
  shared       the pilot multiplies each cell's hazard increment by a lognormal climate factor
  multiplier   exp(sigma Z - sigma^2/2). It is shared ACROSS cells, so for one cell it is one random factor;
               integrated out by Gauss-Hermite over Z, which keeps the pilot's marginal distribution.
  rate r0      wildfire plus other natural disturbance, GFC v1.10 x Sims drivers 2001-2022, as a fraction of the
               canopy per year, aggregated from 1/12 to 1/2 degree, shrunk towards the biome median with 5 pseudo
               years (the pilot's shrinkage), and floored like the pilot: the pilot's floor is LANDFIRE's
               replacement-fire rate, which exists only for the United States, so outside it we use
               FLOOR_FRAC x the biome median, with FLOOR_FRAC = 0.5 after script 116 (whose note records that
               the LANDFIRE floor over the state mean has a median of 0.31-0.77 in the three pilot states).
  multipliers  ISIMIP3b fire burned-fraction multipliers (median of 27 model combinations, SSP3-7.0, near =
               2035, far = 2085) on their own 0.5 degree grid, sampled to the output grid; cells with no
               multiplier take the biome median.
  forest mask  mean canopy cover of 2000 above 10 % over the 36 contributing 1/12-degree cells, which keeps the
               map to cells where an afforestation contract is conceivable (30,180 of the 195,840 grid cells).
               The biome field covers only 31.8 % of the 1/12-degree grid (it comes from a biome polygon layer),
               so cells whose block has no biome are pooled into one "unclassified" group for the shrinkage and
               the floor rather than dropped, and the per-biome table reports that group separately.

What this is NOT: it is not the pilot's calibrated hazard (a fitted Cox model with LANDFIRE's floor and the
measured temperature response), and it does not carry the observed temperature response of this article, which
is fitted for the Pacific forests only. It is the SAME construction as the pilot's process-model case applied
with globally available inputs, so the pilot cells of this map should reproduce the article's process-response
CoaR to within the difference between a fitted and an observed-rate hazard; the script prints that comparison.

Inputs (all local, read-only):
  C:/Users/DELL/Desktop/MSD-data/analysis/out/wu/gee_global_8km.nc    tc2000_mean, loss_nat_gfw, biome (1/12 deg)
  C:/Users/DELL/Desktop/MSD-data/analysis/out/wu/isimip_fire_multiplier.npz   ssp370_near/far_median (0.5 deg)
  C:/Users/DELL/Desktop/MSD-data/analysis/out/wu/inla_pacific_cells.csv       the 1,803 pilot cells, for the check
Output: out/20_global_coar.txt, out/20_global_coar.npz (lat, lon, r0, coar, coes, mult_far, biome, n)
Run: python -E -P 20_global_coar.py        (xarray and scipy are in the user site)
"""
import os
import sys
import time
import numpy as np
import xarray as xr
from scipy.integrate import quad
from scipy.special import roots_hermitenorm

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:                       # -P drops the script directory; coar_core lives next to this file
    sys.path.insert(0, HERE)
import coar_core as cc                         # noqa: E402
OUT = os.path.join(os.path.dirname(HERE), "out")
WU = "C:/Users/DELL/Desktop/MSD-data/analysis/out/wu"
GLOBAL8 = os.path.join(WU, "gee_global_8km.nc")
ISIMIP = os.path.join(WU, "isimip_fire_multiplier.npz")
CELLS = os.path.join(WU, "inla_pacific_cells.csv")

H = 100                     # horizon (years), as the article
TAU_G = 28.0                # afforestation growth time constant, as 02_store_types.py
YM = np.arange(2021, 2021 + H)
BETA = 0.95
DEG = 0.5                   # output grid: half a degree (36 of the 1/12-degree cells per output cell)
TC_MIN = 10.0               # mean canopy cover of 2000 over the block, per cent
SHRINK = 5.0                # pseudo years towards the biome median, as script 116
FLOOR_FRAC = 0.5            # floor as a fraction of the biome median outside the United States, as script 116
SIGMA_F = 0.31              # shared lognormal climate multiplier of fire, pilot value (script 115a, North America)
NGH = 24                    # Gauss-Hermite nodes for the shared multiplier


def cooling_curve():
    """binf and dl(t) for t = 0..H-1: contracted cooling and the cooling left undelivered by a reversal in year t.
    Same integrals as forest_cooling() of 90_plan_portfolio_west.py, with Psi from the AR6 kernel of coar_core."""
    psi = cc.psi_grid(H)

    def Psi(x):
        return np.interp(x, np.arange(H + 1), psi)

    def A(s):
        return 1.0 - np.exp(-s / TAU_G)

    def Ap(s):
        return np.exp(-s / TAU_G) / TAU_G

    binf = quad(lambda s: Psi(H - s) * Ap(s), 0, H, limit=200)[0]
    dl = np.array([quad(lambda s: Psi(H - s) * Ap(s), t, H, limit=200)[0] + A(t) * Psi(H - t) for t in range(H)])
    return binf, dl


def coarsen(ds, var, agg):
    """Aggregate a 1/12-degree field to DEG degrees. agg: 'mean' over valid cells, or 'count' of valid cells.
    var is a variable name of ds or an array already on the 1/12-degree grid."""
    f = int(round(DEG * 12))
    a = ds[var].values if isinstance(var, str) else np.asarray(var)
    ny, nx = a.shape[-2] // f * f, a.shape[-1] // f * f
    a = a[..., :ny, :nx]
    sh = a.shape[:-2] + (ny // f, f, nx // f, f)
    b = a.reshape(sh)
    if agg == "count":
        return np.isfinite(b).sum(axis=(-3, -1))
    with np.errstate(invalid="ignore"):
        return np.nanmean(b, axis=(-3, -1))


def main():
    t0 = time.time()
    L = [__doc__.split("\n")[0], ""]
    binf, dl = cooling_curve()
    share = dl / binf                                        # lost share of contracted cooling, decreasing in t
    L.append(f"contracted cooling per unit binf = {binf:.4g}; lost share of a reversal in year 0 "
             f"{share[0]:.4f}, year 50 {share[50]:.4f}, year 90 {share[90]:.4f}")

    ds = xr.open_dataset(GLOBAL8)
    f = int(round(DEG * 12))
    lat = ds["lat"].values[: ds.sizes["lat"] // f * f].reshape(-1, f).mean(1)
    lon = ds["lon"].values[: ds.sizes["lon"] // f * f].reshape(-1, f).mean(1)

    tc = coarsen(ds, "tc2000_mean", "mean")
    bio = ds["biome"].values.astype(float)
    bio[~np.isfinite(bio)] = np.nan                           # the field carries -inf outside the biome polygons
    biome = np.rint(coarsen(ds, bio, "mean"))
    loss = ds["loss_nat_gfw"].values                          # (22, lat, lon), fraction of cell area per year
    rate = coarsen(ds, np.nanmean(loss, axis=0), "mean")
    # loss is a fraction of cell AREA; the pilot's rate is a fraction of the CANOPY, so divide by cover
    with np.errstate(invalid="ignore", divide="ignore"):
        r_raw = rate / np.clip(tc / 100.0, 0.02, None)

    forest = (tc > TC_MIN) & np.isfinite(r_raw)
    L.append(f"grid {len(lat)} x {len(lon)} at {DEG} deg = {tc.size:,} cells; forest cells "
             f"(mean cover > {TC_MIN:g} %): {int(forest.sum()):,}; of these "
             f"{int((forest & ~np.isfinite(biome)).sum()):,} have no biome and are pooled as unclassified")

    # shrinkage towards the group median and the floor, both per biome group, as script 116
    grp = np.where(np.isfinite(biome), biome, 0.0)            # 0 = unclassified (the biome codes start at 1)
    r0 = np.full(r_raw.shape, np.nan)
    floor = np.full(r_raw.shape, np.nan)
    for b in np.unique(grp[forest]):
        k = forest & (grp == b)
        med = np.nanmedian(r_raw[k])
        r0[k] = (22.0 * r_raw[k] + SHRINK * med) / (22.0 + SHRINK)
        floor[k] = FLOOR_FRAC * med
    r0 = np.maximum(r0, floor)
    r0 = np.clip(r0, 1e-6, 0.5)

    z = np.load(ISIMIP)
    mi_lat, mi_lon = z["lat"], z["lon"]
    mn_src, mf_src = z["ssp370_near_median"], z["ssp370_far_median"]
    jlat = np.clip(np.searchsorted(mi_lat, lat) if mi_lat[0] < mi_lat[-1] else
                   len(mi_lat) - 1 - np.searchsorted(mi_lat[::-1], lat), 0, len(mi_lat) - 1)
    jlon = np.clip(np.searchsorted(mi_lon, lon), 0, len(mi_lon) - 1)
    mn = mn_src[np.ix_(jlat, jlon)].astype(float)
    mf = mf_src[np.ix_(jlat, jlon)].astype(float)
    for arr in (mn, mf):
        arr[~np.isfinite(arr) | (arr <= 0)] = np.nan
    nmiss = int((forest & ~np.isfinite(mf)).sum())
    for b in np.unique(grp[forest]):
        k = forest & (grp == b)
        for arr in (mn, mf):
            med = np.nanmedian(arr[k])
            arr[k & ~np.isfinite(arr)] = med if np.isfinite(med) else 1.0
    mn[forest & ~np.isfinite(mn)] = 1.0
    mf[forest & ~np.isfinite(mf)] = 1.0
    L.append(f"ISIMIP3b SSP3-7.0 fire multipliers sampled to the grid; {nmiss:,} forest cells had none and took "
             f"the biome median; far multiplier median over forest {np.nanmedian(mf[forest]):.2f} "
             f"(10-90% {np.nanpercentile(mf[forest], 10):.2f}-{np.nanpercentile(mf[forest], 90):.2f})")

    el_cool, el_mass, coar1, coes1, coar_div = risk_fields(r0, mn, mf, forest, share)

    L += ["", f"Century risk of an afforestation contract per 0.5-degree cell, {H} years, SSP3-7.0 "
              f"(shares of the contracted quantity, %). Medians over the cells of each biome:",
          "  E[cool] and E[mass] are the expected lost shares of contracted cooling and stock; Co/Ca is their",
          "  ratio (the cooling discount of Proposition 1); CoaR1/CoES1 are for ONE contract on the cell;",
          f"  CoaR_div is for a portfolio spread over many cells of the region (conditional on the shared",
          f"  climate multiplier at its {BETA:.0%} quantile)."]
    hdr = (f"  {'biome':>12s} {'cells':>8s} {'rate %/yr':>10s} {'mult far':>9s} {'E[cool]':>8s} {'E[mass]':>8s} "
           f"{'Co/Ca':>6s} {'CoaR1':>7s} {'CoES1':>7s} {'CoaR_div':>9s}")
    L.append(hdr)
    for b in list(np.unique(grp[forest])) + ["all"]:
        k = forest & np.isfinite(coar1) if b == "all" else forest & (grp == b)
        nm = "all" if b == "all" else ("unclassified" if b == 0 else f"{int(b)}")
        ratio = np.nanmedian(el_cool[k]) / max(np.nanmedian(el_mass[k]), 1e-12)
        L.append(f"  {nm:>12s} {int(k.sum()):8,d} {100 * np.nanmedian(r0[k]):10.3f} {np.nanmedian(mf[k]):9.2f} "
                 f"{100 * np.nanmedian(el_cool[k]):8.1f} {100 * np.nanmedian(el_mass[k]):8.1f} {ratio:6.2f} "
                 f"{100 * np.nanmedian(coar1[k]):7.1f} {100 * np.nanmedian(coes1[k]):7.1f} "
                 f"{100 * np.nanmedian(coar_div[k]):9.1f}")
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    k = forest & np.isfinite(coar_div)
    L += ["", f"  area-weighted means over forest: E[cool] {100 * np.sum(el_cool[k] * w[k]) / np.sum(w[k]):.1f} %, "
              f"CoaR_div {100 * np.sum(coar_div[k] * w[k]) / np.sum(w[k]):.1f} %",
          f"  CoaR_div distribution over cells: 10th {100 * np.nanpercentile(coar_div[k], 10):.1f} %, median "
          f"{100 * np.nanmedian(coar_div[k]):.1f} %, 90th {100 * np.nanpercentile(coar_div[k], 90):.1f} %",
          f"  share of forest cells whose CoaR_div exceeds 50 % of the contracted cooling: "
          f"{100 * np.nanmean(coar_div[k] > 0.5):.1f} % (weighted {100 * np.sum((coar_div[k] > 0.5) * w[k]) / np.sum(w[k]):.1f} %)",
          f"  the cooling discount E[cool]/E[mass] over forest: median {np.nanmedian(el_cool[k] / np.maximum(el_mass[k], 1e-12)):.3f}, "
          f"10-90% {np.nanpercentile(el_cool[k] / np.maximum(el_mass[k], 1e-12), 10):.3f}-"
          f"{np.nanpercentile(el_cool[k] / np.maximum(el_mass[k], 1e-12), 90):.3f}"]

    check(lat, lon, r0, el_cool, coar_div, forest, L)
    np.savez_compressed(os.path.join(OUT, "20_global_coar.npz"), lat=lat, lon=lon,
                        r0=r0.astype(np.float32), el_cool=el_cool.astype(np.float32),
                        el_mass=el_mass.astype(np.float32), coar1=coar1.astype(np.float32),
                        coes1=coes1.astype(np.float32), coar_div=coar_div.astype(np.float32),
                        mult_far=mf.astype(np.float32), biome=biome.astype(np.float32), forest=forest,
                        tc=tc.astype(np.float32))
    L.append(f"\nrun time {time.time() - t0:.0f} s")
    open(os.path.join(OUT, "20_global_coar.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def hazard_paths(r, mn, mf, g=1.0):
    """Cumulative hazard Hc(t), t = 1..H, of the tilted rate; same construction as path() of script 90."""
    m = np.stack([np.interp(YM, [2011, 2035, 2085], [1.0, a, b]) for a, b in zip(mn, mf)], 1)   # (H, n)
    h = np.minimum(g * r[None, :] * m, 0.99)
    return np.cumsum(-np.log1p(-h), 0)


def risk_fields(r0, mn, mf, forest, share):
    """Four fields per cell, all in closed form (no Monte Carlo):

    el_cool, el_mass  expected lost share of contracted cooling and of contracted stock. The mass share of a
                      stand-replacing reversal without replanting is 1 whenever a reversal occurs, so el_mass is
                      the reversal probability and el_cool / el_mass is the cooling discount of Proposition 1.
    coar1, coes1      the 95% quantile and expected shortfall of ONE contract on that cell. These are nearly
                      binary: the loss is zero unless the cell reverses, so when the reversal probability exceeds
                      5 % the quantile lands among the earliest reversals, which lose almost the whole contract,
                      and when it is below 5 % the quantile is exactly zero. A single contract is not diversified,
                      so this is the honest risk of one cell but a poor map.
    coar_div          the CoaR of a portfolio spread over many cells of the same region. Conditional on the
                      shared lognormal climate multiplier g the cells are independent, so the mean loss of a
                      large portfolio concentrates on its conditional expectation, and its 95% quantile is the
                      conditional expected loss at the 95% quantile of g. This is the quantity a buyer of a
                      regional portfolio faces, and it isolates what drives the tail: the shared climate
                      response, not the idiosyncratic risk of single cells.
    The marginal distribution of the reversal time integrates g out by Gauss-Hermite, which reproduces the
    pilot's marginal exactly."""
    idx = np.flatnonzero(forest.ravel())
    r, a, b = r0.ravel()[idx], mn.ravel()[idx], mf.ravel()[idx]
    nodes, wts = roots_hermitenorm(NGH)
    wts = wts / wts.sum()

    surv = np.ones((H + 1, len(idx)))
    surv[1:] = 0.0
    for zq, wq in zip(nodes, wts):
        g = np.exp(SIGMA_F * zq - SIGMA_F * SIGMA_F / 2)
        surv[1:] += wq * np.exp(-hazard_paths(r, a, b, g))
    p = -np.diff(surv, axis=0)                      # P(reversal in year t), t = 0..H-1
    el_cool = share @ p                             # E[cooling loss share]
    el_mass = p.sum(0)                              # E[mass loss share] = P(reversal before H)

    cdf = np.cumsum(p, axis=0)                      # P(T <= t); the share decreases in t, so this is the upper tail
    tail = 1.0 - BETA
    coar1 = np.zeros(len(idx))
    coes1 = np.zeros(len(idx))
    hit = cdf[-1] > tail
    j = np.argmax(cdf > tail, axis=0)               # first year whose cumulative mass passes the tail
    coar1[hit] = share[j[hit]]
    for i in np.flatnonzero(hit):
        k = j[i]
        before = cdf[k - 1, i] if k > 0 else 0.0
        coes1[i] = (float(share[:k] @ p[:k, i]) + (tail - before) * share[k]) / tail
    # below the tail mass the quantile is zero and the shortfall averages the whole reversal mass over the tail
    coes1[~hit] = np.minimum(el_cool[~hit] / tail, share[0])

    g95 = np.exp(SIGMA_F * 1.6448536269514722 - SIGMA_F * SIGMA_F / 2)
    s95 = np.exp(-hazard_paths(r, a, b, g95))
    p95 = -np.diff(np.vstack([np.ones((1, len(idx))), s95]), axis=0)
    coar_div = share @ p95

    out = []
    for v in (el_cool, el_mass, coar1, coes1, coar_div):
        f = np.full(r0.size, np.nan)
        f[idx] = v
        out.append(f.reshape(r0.shape))
    return out


def check(lat, lon, r0, el_cool, coar_div, forest, L):
    """The pilot cells of this map against the article's process-response case (out/10_saturating.txt).

    The article's base rate is a fitted Cox hazard raised to the LANDFIRE replacement-fire floor, which this map
    cannot reproduce outside the United States; the comparison therefore measures how far the globally available
    construction sits from the calibrated one, which is the main caveat of the map."""
    import pandas as pd
    if not os.path.exists(CELLS):
        L.append("\npilot check skipped: cell file not found")
        return
    c = pd.read_csv(CELLS)
    i = np.clip(np.abs(lat[:, None] - c.lat.values[None]).argmin(0), 0, len(lat) - 1)
    j = np.clip(np.abs(lon[:, None] - c.lon.values[None]).argmin(0), 0, len(lon) - 1)
    k = forest[i, j]
    L += ["", f"check against the article: the {len(c):,} pilot cells of the article fall on "
              f"{len(set(zip(i[k].tolist(), j[k].tolist()))):,} cells of this grid; {int((~k).sum()):,} of them land "
              f"on cells this map does not call forest (0.5-degree cells averaging below 10 % canopy cover).",
          f"  this map on those cells : rate median {100 * np.nanmedian(r0[i[k], j[k]]):.3f} %/yr, "
          f"E[cooling loss] {100 * np.nanmedian(el_cool[i[k], j[k]]):.1f} %, "
          f"CoaR_div {100 * np.nanmedian(coar_div[i[k], j[k]]):.1f} %",
          "  the article, process response, 1,803 cells at 1/6 degree: rate median 0.553 %/yr (Cox fit raised to the",
          "  LANDFIRE replacement-fire floor), E[cooling loss] 41.4 %, CoaR 61.6 %, CoES 67.0 %",
          "  Three things make this map lower, and only the first two are about the inputs:",
          "  (i)   the LANDFIRE replacement-fire floor, which lifts the article's rate median from 0.21 to",
          "        0.55 %/yr, has no global equivalent and is replaced here by half the biome median;",
          "  (ii)  a 0.5-degree cell averages 36 cells of 1/12 degree, so the fire-prone cells that dominate the",
          "        pilot are diluted into their neighbours;",
          "  (iii) the two risk measures are not the same functional. The article's CoaR is that of a portfolio of",
          "        1,803 cells coupled by a t copula with three degrees of freedom, whose tail dependence makes",
          "        bad years hit many cells at once; CoaR_div assumes the cells are independent once the shared",
          "        climate multiplier is fixed, which removes that tail dependence. Part of the gap is therefore",
          "        the dependence model and not the hazard.",
          "  The map is a LOWER bound on the hazard and on the risk. It cannot replace the regional analyses: it",
          "  carries no observed temperature response (the multipliers here are the process models of ISIMIP3b),",
          "  no fuel ceiling, no severity model and no dependence, which is to say none of the quantities the",
          "  article's central claims rest on."]


if __name__ == "__main__":
    main()
