"""12 - Evidence for the two illustrative inputs of the portfolio programme (07): the soil-carbon practice-reversal
hazard and the dependence of geological storage, and the portfolio under evidence-based settings.

Soil carbon (07: practice reversal 1 %/yr per cell, independent; contract = practice kept for 100 yr)
  Observed persistence of the practices that soil-carbon credits pay for (United States):
    cover crops   USDA ERS EIB-293 (Pratt et al., March 2026), Census of Agriculture: of operations with cover crops
                  in 2012, 48% report them in 2017 and 27% in 2022 -> constant annual exit 13.7% (5 yr), 12.3% (10 yr),
                  10.9% between years 5 and 10; field level (CARD, Indiana windshield survey) 33-54% again the next
                  year; ARMS (retrospective, producer reported) 57-76% in every year of 3-4 subsequent years
                  (7-17 %/yr)
    no-till       USDA ERS EIB-197 (Claassen et al. 2018), ARMS: 21% of acreage in no-till/strip-till in all 4
                  years, 30% alternating, 49% continuous tillage -> of acreage with any no-till, 41% continuous over
                  4 years (an interruption is a tillage pass, not necessarily a permanent reversal)
  Hazard settings (annual probability that the practice ends for good; the stock then relaxes to the old
  equilibrium with the 07 time constant):
    S1  1 %/yr throughout (07; no empirical basis)
    S2  1 %/yr during a 20-yr contract (assumption), then 12 %/yr (Census exit rate)
    S3  12 %/yr from the start (voluntary practice)
    S4  S2 with a shared lognormal multiplier of the hazard (sigma 0.5, illustrative): exits driven by common
        programme and price conditions, the Census persistence varying by region and period (EIB-293)
Geological storage (07: offshore well regulated and onshore poorly regulated regimes, each regime one SSC draw for
all its units, regimes independent)
  Alcalde et al. (2018, Nat. Commun. 9:2201): the SSC evaluates a regional deployment (12 Gt, 2020-2050), its leakage
  fluxes are regional-to-global averages 'independent from site-specific subsurface conditions', and its Monte Carlo
  spreads the uncertainty of the region's parameters. A draw therefore applies to all sites of a region: one draw
  per regime (07) is the SSC's own semantics. Alcalde et al. call the poorly regulated onshore case a worst-case,
  'highly unlikely' scenario and also define a well-regulated onshore scenario (Texas analogue: under-estimation
  factor 1, no unplugged wells; it differs from the poorly regulated one in these two inputs).
  Cross-regime dependence: the SSC parameters whose distribution is the same in the offshore and onshore scenarios
  (trapping, leak-rate decay, natural seepage, blowout masses and the industry-wide blowout frequencies) describe
  leakage physics, not the region; they are epistemic quantities shared by all regimes (my classification, by the
  inputs' distributions in the SSC port; not stated by the SSC authors). Regional inputs (well density,
  under-estimation, unplugged and degraded shares, injection-well leak and major-blowout frequencies) stay
  independent between regimes.
    G1  07: offshore WR + onshore PR, all inputs independent between regimes
    G2  offshore WR + onshore WR, physics shared
    G3  offshore WR + onshore PR, physics shared (dependence effect alone)
Check: the SSC port against Table 1 of Alcalde et al. (cumulative leakage % at 100 and 1000 yr, P50 and upper 5%).
Portfolio (07 programme, process fire response, K = 3000, same forest reversal years as 07): cost-only and the
least-cost portfolio at the 07 CoES budget (189.24 pte) for each setting.
Output: out/12_soil_geo.txt
"""
import importlib.util
import os
import time
import numpy as np

os.environ.setdefault("COAR_GMAX", "1.0")
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m07 = load("m07", os.path.join(HERE, "07_portfolio.py"))
cc = m07.cc
BUDGET = 189.24
ALCALDE = {"offshore WR": {100: (0.0447, 0.0888), 1000: (0.213, 0.646)},
           "onshore WR": {100: (0.156, 0.358), 1000: (0.888, 2.96)},
           "onshore PR": {100: (6.41, 16.5), 1000: (8.05, 20.0)}}
SOIL = {"S1": dict(h0=0.01, h1=0.01, tc=0, sig=0.0), "S2": dict(h0=0.01, h1=0.12, tc=20, sig=0.0),
        "S3": dict(h0=0.12, h1=0.12, tc=0, sig=0.0), "S4": dict(h0=0.01, h1=0.12, tc=20, sig=0.5)}
GEO = {"G1": ("onshore PR", False), "G2": ("onshore WR", True), "G3": ("onshore PR", True)}
CASES = [("07 base", "S1", "G1"), ("soil S2", "S2", "G1"), ("soil S3", "S3", "G1"), ("soil S4", "S4", "G1"),
         ("geo G2", "S1", "G2"), ("geo G3", "S1", "G3"), ("evidence S2 + G2", "S2", "G2"),
         ("evidence S4 + G2", "S4", "G2")]


def params(rng, n, scen):
    p = cc.ssc_params(rng, n, "offshore" if scen == "offshore WR" else "onshore")
    if scen == "onshore WR":
        p["wellUnderEst"] = np.ones(n)
        p["UnPlugWells"] = np.zeros(n)
    return p


# inputs with the same distribution in the offshore and onshore scenarios of the SSC (coar_core.ssc_params)
SHARED = ["injectperWell", "meanPlumeArea", "SlowLeakInjector", "MinorBlowFreq", "MinorBlowout", "CO2MajorBlowout",
          "IntactHighRate", "PlugBlowoutYear", "BlowoutWellYear", "CO2largeBlowout", "CO2degraded", "CO2intactHigh",
          "CO2intactLow", "NatLeakRate", "A", "B", "res_sat"]
REGIONAL = ["ActiveWellFreq", "MajorBlowFreq", "KnownWellDensity", "wellUnderEst", "DegradWells", "UnPlugWells"]


def check_alcalde(L, n=5000):
    rng = np.random.default_rng(2018)
    L += ["SSC port against Alcalde et al. (2018) Table 1, cumulative leakage in % of injected (P50 / upper 5%):",
          f"  {'scenario':12s} {'yr':>5s} {'port P50':>9s} {'Alcalde':>8s} {'port P95':>9s} {'Alcalde':>8s}"]
    for scen, ref in ALCALDE.items():
        inj, cum, tr = cc.ssc_paths(params(rng, n, scen), 1000)
        for yr, (a50, a95) in ref.items():
            x = 100 * cum[yr - 1] / inj[-1]
            L.append(f"  {scen:12s} {yr:5d} {np.median(x):9.3f} {a50:8.3f} {np.quantile(x, .95):9.3f} {a95:8.3f}")


def geo_inputs(W, onshore, shared, seed):
    rng = np.random.default_rng(seed)
    po, pn = params(rng, m07.K, "offshore WR"), params(rng, m07.K, onshore)
    if shared:
        for k in SHARED:
            pn[k] = po[k]
    short, loss = [], np.zeros((m07.K, 2))
    for i, p in enumerate((po, pn)):
        inj, cum, _ = cc.ssc_paths(p, m07.H)
        short.append(cum / inj[-1])
        loss[:, i] = (short[-1] * W.w[:, None]).sum(0) / W.psiH
    return np.stack(short, 2), loss


def soil_exit(W, h0, h1, tc, sig, seed):
    """Years the practice is kept (07 semantics: kept while t < Ts), hazard h0 for t < tc, then h1; optional shared
    lognormal multiplier per realisation."""
    rng = np.random.default_rng(seed)
    K, M, H = m07.K, W.M, m07.H
    h = np.where(np.arange(H) < tc, h0, h1)
    mult = np.exp(sig * rng.standard_normal(K) - sig * sig / 2) if sig > 0 else np.ones(K)
    E = rng.exponential(size=(K, M))
    T = np.empty((K, M), np.int16)
    for k in range(K):
        c = -np.cumsum(np.log1p(-np.minimum(h * mult[k], 0.999)))
        T[k] = np.searchsorted(c, E[k])
    return np.minimum(T, H)


def main():
    t0 = time.time()
    L = [__doc__.split("\n")[0], ""]
    check_alcalde(L)
    W = m07.build()
    M = W.M
    B_E = 0.25 * M * W.b[0]
    soil = {k: soil_exit(W, seed=1200 + i, **v) for i, (k, v) in enumerate(SOIL.items())}
    geo = {"G1": (W.geo_short.copy(), W.geo_loss.copy())}
    for i, (k, (on, sh)) in enumerate(GEO.items()):
        if k != "G1":
            geo[k] = geo_inputs(W, on, sh, 1210 + i)
    Ts07 = W.Ts.copy()
    L += ["", f"soil practice kept 100 yr / mean years kept: " + "; ".join(
        f"{k} {np.mean(v >= m07.H):.1%} / {v.mean():.1f}" for k, v in soil.items()) + f"  (07 draw: {np.mean(Ts07 >= m07.H):.1%})"]
    L += ["", "Stand-alone technology losses (% of contracted cooling, 100 yr): E[L] / CoaR95 / CoES95; correlation of the "
          "offshore and onshore losses across realisations"]
    rows = []
    for name, sk, gk in CASES:
        W.Ts = Ts07 if sk == "S1" else soil[sk]
        W.geo_short, W.geo_loss = geo[gk]
        L0, _, _ = m07.simulate(W, None)
        st = []
        for i in range(4):
            k = W.tech == i
            x = L0[:, k] @ W.cap[k] / (W.b[k] @ W.cap[k])
            st.append((x.mean(), np.quantile(x, .95), m07.coes(x)))
        rho = np.corrcoef(W.geo_loss[:, 0], W.geo_loss[:, 1])[0, 1]
        uc = m07.cost_only(W, L0, B_E)
        s = m07.solve(W, L0, B_E, BUDGET)
        u = s["u"]
        g = m07.euler(L0, u)
        rate = []
        for i in range(4):
            k = (W.tech == i) & (u > 1e-4)
            wq = u[k] * W.b[k]
            rate.append(float((g[k] / W.b[k] * wq).sum() / wq.sum()) if k.any() else np.nan)
        rows.append(dict(name=name, st=st, rho=rho, cc=m07.fcost(uc, W), cC=m07.coes(L0 @ uc), cmix=m07.mix(W, uc, L0),
                         ok=s["ok"], cost=s["cost"], lam=s["lam"], mix=m07.mix(W, u, L0), rate=rate))
        L.append(f"  {name:18s} " + "  ".join(f"{t} {100 * a:5.1f}/{100 * b:5.1f}/{100 * c:5.1f}"
                                            for t, (a, b, c) in zip(m07.TECHS, st)) + f"  rho_geo {rho:+.2f}")
        print(L[-1], f"{time.time() - t0:.0f} s", flush=True)
    tl = ("forest", "soil", "offsh", "onsh")
    L += ["", "Cost-only portfolio (delivery B_E only): cost, CoES (pte), delivered-cooling mix",
          f"  {'case':18s} {'cost':>7s} {'CoES':>7s} | " + " ".join(f"{t:>6s}" for t in tl)]
    for r in rows:
        L.append(f"  {r['name']:18s} {r['cc']:7.0f} {r['cC']:7.1f} | " + " ".join(f"{100 * x:5.1f}%" for x in r["cmix"]))
    L += ["", f"Least-cost portfolio at CoES <= {BUDGET} pte: cost, change vs 07, CoES dual (USD/pte), mix, Euler buffer "
          "rates (pte per pte contracted, deployed projects)",
          f"  {'case':18s} {'cost':>7s} {'vs 07':>7s} {'lambda':>7s} | " + " ".join(f"{t:>6s}" for t in tl) + " | "
          + " ".join(f"{'r_' + t:>8s}" for t in tl)]
    for r in rows:
        L.append(f"  {r['name']:18s} {r['cost']:7.0f} {100 * (r['cost'] / rows[0]['cost'] - 1):+6.1f}% {r['lam']:7.1f} | "
                 + " ".join(f"{100 * x:5.1f}%" for x in r["mix"]) + " | " + " ".join(f"{x:8.4f}" for x in r["rate"])
                 + ("" if r["ok"] else "  (not solved)"))
    L += ["", f"run time {time.time() - t0:.0f} s"]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(cc.OUT, "12_soil_geo.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
