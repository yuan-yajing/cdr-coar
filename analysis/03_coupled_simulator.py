"""03 - Coupled reversal-climate simulator (RP(7) Sec. 4.3, Definition 4.1, and the coupling checks of Sec. 8).

Portfolio measured: uniform afforestation on the 1,803 pilot cells (main engine of script 131: t copula, independent
years, shared climate-response multipliers xi_f, xi_o). Fleet driving the temperature: a global CDR fleet of final
stock S GtCO2, forest-only or mixed (forest 0.5, soil 0.3, geological 0.2 of S).
Effective emission of the fleet = annual increment of its shortfall l(t) = contracted - realised stock
    forest      l_m(t) = A(t) 1{t >= tau_m}: the stock at reversal plus the uptake forgone afterwards (RP(7) Eq. 4);
                the plan's Eq. 16 counts only the stock at reversal
    soil        maintained store of script 02; drought loss rate scales with the drought multiplier
    geological  SSC annual leakage (Lee et al. 2026 adaptation), 50% onshore and 50% offshore; climate-insensitive
Temperature:  dTg(t) = kappa sum_{s<t} AGTP_CO2(t - s) R(s)  (AR6 + carbon-climate feedback; ECS 3 K x thermal scale)
Hazard (Eq. 11 with pattern scaling): dH_i,j(t) -> dH_i,j(t) exp(b_i,j dTg(t)), b = ln(m_far)/dTg_far, j = fire,
other; soil drought loss rate x exp(median b_o dTg).
Fleet dependence on the portfolio realisation k:
    como   R_k(s) from realisation k itself                                    (comonotone, upper bound)
    cmf    mean of R over the realisations in the same bin of (xi_f, xi_o)     (shares only the climate response)
    mf     mean over all realisations                                          (mean field, deterministic path)
    pic    Picard iteration of the plan: iterate j uses the mean-field release path of iterate j - 1; iterate 0 is a
           prescribed temperature path (zero, or 'high' = 0.5 K x t/100). All iterates run in lockstep on common
           random numbers; because the kernel is causal, iterate j equals the self-consistent mean field in years < j.
kappa = 1 is the physical coupling; kappa > 1 scales it (the check "over the range of the coupling strength").
Self-excitation gain n: with g = extra mean-field fleet emission / exogenous emission, n = g / (1 + g) (geometric
series of the branching process); n -> 1 is the critical point.
Output: out/03_coupled_simulator.txt, .npz
"""
import os
import sys
import time
import numpy as np
from scipy.special import stdtr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coar_core as cc

K, SEED, BETA, TAU_G, TAU_S, TA = 3000, 2026, 0.95, 28.0, 25.0, 20 / 3
MIX = {"forest": (1.0, 0.0, 0.0), "mixed": (0.5, 0.3, 0.2)}
NBIN = 5
HIGH = lambda H: 0.5 * np.arange(H) / 100


def build_cases():
    C = [dict(name="none", mode="none", kappa=0.0, S=0.0, mix="forest", ts=1.0)]
    if os.environ.get("COAR_CASES") == "physical":       # kappa = 1 only (used with observed sensitivities, 04e)
        for S in (100.0, 500.0):
            for mode in ("como", "cmf", "mf"):
                C.append(dict(name=f"{mode} S{S:g}", mode=mode, kappa=1, S=S, mix="forest", ts=1.0))
            C.append(dict(name=f"como mixed S{S:g}", mode="como", kappa=1, S=S, mix="mixed", ts=1.0))
            C.append(dict(name=f"como ECS4 S{S:g}", mode="como", kappa=1, S=S, mix="forest", ts=4 / 3))
        C[0]["S"] = 100.0
        return C
    for kap in (1, 10, 30, 100, 300):
        for mode in ("como", "cmf", "mf"):
            C.append(dict(name=f"{mode} k{kap}", mode=mode, kappa=kap, S=100.0, mix="forest", ts=1.0))
        prev = 0
        for j in range(1, 7):
            C.append(dict(name=f"pic{j} k{kap}", mode="pic", kappa=kap, S=100.0, mix="forest", ts=1.0, src=prev))
            prev = len(C) - 1
    C.append(dict(name="high0 k300", mode="fixed", kappa=300, S=100.0, mix="forest", ts=1.0))
    prev = len(C) - 1
    for j in range(1, 7):
        C.append(dict(name=f"pichigh{j} k300", mode="pic", kappa=300, S=100.0, mix="forest", ts=1.0, src=prev))
        prev = len(C) - 1
    for S in (100.0, 500.0):
        C.append(dict(name=f"como mixed S{S:g}", mode="como", kappa=1, S=S, mix="mixed", ts=1.0))
        for ts in (2 / 3, 4 / 3):
            C.append(dict(name=f"como ECS{3 * ts:.0f} S{S:g}", mode="como", kappa=1, S=S, mix="forest", ts=ts))
    C.append(dict(name="como S500", mode="como", kappa=1, S=500.0, mix="forest", ts=1.0))
    C[0]["S"] = 100.0           # the exogenous run also records the releases of a 100 GtCO2 forest fleet
    return C


def global_warming_far():
    import xarray as xr
    d = xr.open_dataset("out/wu/cmip6_deltas.nc")
    g = d.dT_mean.sel(decade=2080).weighted(np.cos(np.deg2rad(d.lat))).mean(("lat", "lon"))
    return float(g.mean("scen"))


def regional_factor(c):
    """Pilot fire-season warming per K of global warming (2080s, 14_fire_season_ratio.py); for reporting."""
    return float(cc.fire_season()["ratio_rg"])


def run():
    t0 = time.time()
    md, m90, m131 = cc.pilot()
    H, M = md.Hf.shape[0], md.M
    D = m90.m88.gc_dist(md.c["lat"], md.c["lon"])
    f = m131.fitted()
    nu, par = f["nu"], f["t"]
    Lc = np.linalg.cholesky(m131.corr_matrix(D, par) + 1e-9 * np.eye(M))
    _, ff = m90.m88.multipliers(md.c, "fire", "ssp370")
    on, of = m90.mult_other(md.c, "ssp370")
    dTg_far = global_warming_far()
    b = {"f": np.log(np.maximum(ff, 1e-6)) / dTg_far, "o": np.log(np.maximum(of, 1e-6)) / dTg_far}
    if os.environ.get("COAR_B"):                         # uniform per-K-global sensitivities, e.g. '{"f":1.1,"o":0.3}'
        import json
        ov = json.loads(os.environ["COAR_B"])
        b = {j: np.full(M, float(ov[j])) for j in ("f", "o")}
    bo_med = float(np.median(b["o"]))
    cases = build_cases()
    agtp = {ts: cc.agtp_per_gt(H, ts) for ts in sorted({c["ts"] for c in cases})}
    A_mid = 1 - np.exp(-(np.arange(H) + 0.5) / TAU_G)

    rng = np.random.default_rng(SEED)
    dH = {j: np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0) for j, Hc in (("f", md.Hf), ("o", md.Ho))}
    sig = {"f": md.sig_f, "o": md.sig_o}
    xi = {j: rng.standard_normal(K) for j in ("f", "o")}
    mult = {j: np.exp(sig[j] * xi[j] - sig[j] ** 2 / 2) for j in ("f", "o")}
    qb = lambda v: np.minimum((np.argsort(np.argsort(v)) * NBIN) // K, NBIN - 1)
    binid = qb(xi["f"]) * NBIN + qb(xi["o"])
    nb = NBIN * NBIN
    cnt = np.bincount(binid, minlength=nb)

    # soil (maintained store, drought loss with the shared other-disturbance multiplier) and geological (SSC)
    ym = 2021 + np.arange(H) + 0.5
    mpath = np.interp(ym, [2011, 2035, 2085], [1.0, float(np.mean(on)), float(np.mean(of))])
    eta = np.exp(0.3 * rng.standard_normal((H, K)) - 0.045)
    Cs = 1 - (1 - 1 / TA) ** (np.arange(H) + 1)
    geo = np.zeros((H, K))
    for scen in ("onshore", "offshore"):
        inj, cum, _ = cc.ssc_paths(cc.ssc_params(rng, K, scen), H)
        geo += 0.5 * np.diff(np.vstack([np.zeros((1, K)), cum / inj[-1]]), axis=0)

    nC = len(cases)
    alive = [np.ones((K, M), bool) for _ in range(nC)]
    T = [np.full((K, M), H, np.int16) for _ in range(nC)]
    soil = np.zeros((nC, K))
    ls_prev = np.zeros((nC, K))
    lf_prev = np.zeros((nC, K))
    R = np.zeros((nC, K, H))
    dT_rec = np.zeros((nC, K, H))
    for t in range(H):
        dT = np.zeros((nC, K))
        for c, cs in enumerate(cases):
            if cs["mode"] == "fixed":
                dT[c] = HIGH(H)[t]
            elif t > 0 and cs["mode"] != "none":
                w = cs["kappa"] * agtp[cs["ts"]][t - np.arange(t)]
                if cs["mode"] == "como":
                    dT[c] = R[c, :, :t] @ w
                elif cs["mode"] == "cmf":
                    Rb = np.stack([np.bincount(binid, R[c, :, s], nb) for s in range(t)], 1) / cnt[:, None]
                    dT[c] = (Rb @ w)[binid]
                elif cs["mode"] == "mf":
                    dT[c] = R[c, :, :t].mean(0) @ w
                elif cs["mode"] == "pic":
                    dT[c] = R[cs["src"], :, :t].mean(0) @ w
        dT_rec[:, :, t] = dT
        scalar = [cs["mode"] in ("none", "fixed", "mf", "pic") for cs in cases]
        for j in ("f", "o"):
            Z = (Lc @ rng.standard_normal((M, K))).T
            V = -np.log(stdtr(nu, -(Z / np.sqrt(rng.chisquare(nu, K) / nu)[:, None])))   # = -log(1 - U)
            base = mult[j][:, None] * dH[j][t][None, :]
            for c in range(nC):
                if cases[c]["mode"] == "none":
                    q = base
                elif scalar[c]:
                    q = base * np.exp(b[j] * dT[c, 0])[None, :]
                else:
                    q = base * np.exp(b[j][None, :] * dT[c][:, None])
                ev = alive[c] & (V < q)
                T[c][ev] = t
                alive[c] &= ~ev
        for c, cs in enumerate(cases):
            wf, ws, wg = MIX[cs["mix"]]
            dead = 1 - alive[c].mean(1)
            lf = A_mid[t] * dead
            e = np.maximum(mpath[t] * mult["o"] * eta[t] * np.exp(bo_med * dT[c]) - 1, 0) / TAU_S
            soil[c] = np.clip(soil[c] + (1 - soil[c]) / TA - e * soil[c], 0, 1)
            ls = Cs[t] - soil[c]
            R[c, :, t] = cs["S"] * (wf * (lf - lf_prev[c]) + ws * (ls - ls_prev[c]) + wg * geo[t])
            lf_prev[c], ls_prev[c] = lf, ls
        if t % 10 == 0:
            print(f"year {t}: {time.time() - t0:.0f} s", flush=True)
    return dict(md=md, cases=cases, T=T, R=R, dT=dT_rec, b=b, dTg_far=dTg_far, agtp=agtp, A=A_mid,
                rf=regional_factor(md.c), t0=t0)


def report(r):
    md, cases, H = r["md"], r["cases"], r["md"].Hf.shape[0]
    A = r["A"]
    met = []
    for c in range(len(cases)):
        Tc = r["T"][c]
        hit = Tc < H
        Tq = np.minimum(Tc, H - 1)
        Lc = np.where(hit, md.dl[Tq], 0).mean(1) / md.binf
        Lr = np.where(hit, A[Tq], 0).mean(1) / A[-1]
        Lf = hit.mean(1)
        Etot = r["R"][c].sum(1)
        met.append(dict(Lc=Lc, Lr=Lr, Lf=Lf, E=Lc.mean(), CoaR=np.quantile(Lc, BETA), CoES=cc.cvar(Lc),
                        CaR=np.quantile(Lr, BETA), CaRf=np.quantile(Lf, BETA), Etot=Etot.mean(),
                        dTend=r["dT"][c][:, -1], dTmean=r["dT"][c].mean(0)))
    m0 = met[0]
    rel = lambda a, k: 100 * (met[a][k] / m0[k] - 1)
    L = [__doc__.split("\n")[0], "",
         f"K = {K}, M = {md.M}, SSP3-7.0, horizon {H} yr; global warming 2080s vs 2001-2022 (SSP3-7.0) "
         f"{r['dTg_far']:.2f} K; pilot fire-season/global warming {r['rf']:.2f}",
         f"hazard response per K global warming (median): fire {np.median(r['b']['f']):.3f}, other "
         f"{np.median(r['b']['o']):.3f}",
         f"exogenous (kappa = 0): E[cooling loss] {m0['E']:.4f}, CoaR95 {m0['CoaR']:.4f}, CoES95 {m0['CoES']:.4f}, "
         f"CaR95 registry {m0['CaR']:.4f}, forward {m0['CaRf']:.4f}; fleet (100 GtCO2 forest) effective emission "
         f"{m0['Etot']:.1f} GtCO2 over {H} yr", "",
         f"{'case':20s} {'dT2120':>7s} {'p95':>6s} {'emis':>6s} {'gain n':>7s} | {'E[L]':>7s} {'CoaR95':>7s} "
         f"{'CoES95':>7s} {'CaR reg':>7s} {'CaR fwd':>7s}   (relative change %, vs exogenous)"]
    for c, cs in enumerate(cases[1:], start=1):
        m = met[c]
        g = m["Etot"] / m0["Etot"] - 1 if (cs["S"] == 100 and cs["mix"] == "forest") else np.nan
        n = g / (1 + g) if np.isfinite(g) else np.nan
        L.append(f"{cs['name']:20s} {m['dTend'].mean():7.4f} {np.quantile(m['dTend'], .95):6.3f} {m['Etot']:6.1f} "
                 f"{n:7.4f} | {rel(c, 'E'):+7.2f} {rel(c, 'CoaR'):+7.2f} {rel(c, 'CoES'):+7.2f} "
                 f"{rel(c, 'CaR'):+7.2f} {rel(c, 'CaRf'):+7.2f}")
    L += ["", "Picard iteration of the plan (mean field) against the self-consistent forward mean field (mf):",
          f"{'kappa':>6s} {'iter':>4s} {'max|dT-dTmf| t<=j':>18s} {'max|dT-dTmf| all':>17s} {'CoaR - CoaR_mf (%)':>19s}"]
    idx = {cs["name"]: i for i, cs in enumerate(cases)}
    for kap in (1, 10, 30, 100, 300):
        if f"mf k{kap}" not in idx:
            continue
        mf = met[idx[f"mf k{kap}"]]
        for chain in ("pic",) + (("pichigh",) if kap == 300 else ()):
            for j in range(1, 7):
                m = met[idx[f"{chain}{j} k{kap}"]]
                d = np.abs(m["dTmean"] - mf["dTmean"])
                L.append(f"{kap:6d} {chain[3:] + str(j):>7s} {d[:j + 1].max():18.2e} {d.max():17.2e} "
                         f"{100 * (m['CoaR'] / mf['CoaR'] - 1):+19.3f}")
    L += ["", "dT2120: extra global warming in 2120 from the fleet (mean, 95th pct); emis: mean fleet effective emission",
          "(GtCO2); gain n = g/(1+g), g = extra emission relative to the exogenous run (100 GtCO2 forest cases).",
          f"run time {time.time() - r['t0']:.0f} s"]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(cc.OUT, f"03_coupled_simulator{os.environ.get('COAR_TAG', '')}.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.savez_compressed(os.path.join(cc.OUT, f"03_coupled_simulator{os.environ.get('COAR_TAG', '')}.npz"), names=np.array([c["name"] for c in cases]),
                        Lc=np.array([m["Lc"] for m in met]), Lr=np.array([m["Lr"] for m in met]),
                        dTmean=np.array([m["dTmean"] for m in met]), dTend=np.array([m["dTend"] for m in met]),
                        Etot=np.array([m["Etot"] for m in met]))


if __name__ == "__main__":
    report(run())
