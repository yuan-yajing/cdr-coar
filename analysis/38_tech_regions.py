"""38 - Plan deliverable D4: the four technologies in the three study regions, in cooling and in mass, and the
technology-agnostic buffer schedule. New script; 02, 07, 12, 21, 30b and 34 are used as they are and not edited.

Regions: the pilot (1,803 Pacific-state forest cells), south-east Australia (1,431) and the Mediterranean (1,794),
with the inputs 30b uses for each (34_common.inputs builds them as 30b.region_run does).
Stores, all deployed uniformly over the region's cells, horizons T = 30 and 100 yr (the forest engine stops at 100):
  afforestation  30b's engine (34_common.engine_many: t copula, shared multipliers, K = 4000, seed 131, first event
                 stand-replacing, no regrowth), fire responses 'process' and 'lag interannual' (30b's multipliers,
                 read from 30b_century_region.npz). Base rate: 'no floor' (28c Cox) in every region, and the pilot
                 also with the article's LANDFIRE floor. Cooling lost by reversal year: CDR 90 forest_cooling,
                 recomputed for T = 30 with the same quadrature. Mass: forward share, the share of cells reversed
                 by T (each reversed cell has lost its whole stock A(T)), Lee et al.'s CaR quantity.
  soil carbon    07's model on the region's cells: relaxation 20/3 yr, drought loss (m_d(t) M e^eta_t - 1)_+ / 25
                 with the region's own CMIP6 drought multipliers (30b.mult_other), M = the region's shared other-
                 disturbance multiplier of the forest engine (same realisation k, regenerated from the first draws
                 of seed 131 exactly as engine_many draws it), eta_t ~ N(-0.045, 0.3^2) as in 07. Practice exit
                 (12's settings): S1 1 %/yr; S2 1 %/yr during a 20-yr contract, then 12 %/yr (US Census rate).
                 ASSUMPTIONS for the two other regions: the US Census exit rate and 07's year shock eta are applied
                 unchanged (no Australian or European persistence data were used), and soil-carbon sites are put on
                 the region's forest grid cells, i.e. they see the drought multipliers of those cells.
  geological     SSC of Alcalde et al. (2018) via 12.params: offshore WR, onshore WR, onshore PR. The SSC describes
                 a regional deployment whose parameters are not site specific (12's docstring), so there is no
                 regional input to change: one result per regime, stated as region-independent.
  biomass        21's stores. Biochar (two pools, Q10 = 1, 1.5, 2) driven by the region's annual-mean warming
                 (30b.warming: near_annual, far_annual on 2011/2035/2085, held after 2085, as 21's path) instead
                 of 21's global path. Wood products (sawnwood, panels; Tier 1 half-lives, CV 0.2, early loss 0 or
                 0.5 %/yr): no climate input, region-independent. BECCS (SSC offshore + 30-yr ramp): feedstock
                 from the region's own afforestation reversal years (process and lag interannual; the pilot's
                 LANDFIRE-floor base), 1 or 20 feedstock cells per plant, as 21 does with the pilot's
                 engine_t_phi0.npz.
Units: cooling share = contracted minus realised cooling over contracted cooling (coar_core.shares; for the forest
the CDR 90 quadrature); mass share = contracted minus realised stock at T over the contract at T.
Buffer schedule (Prop. 7.1, the same rule for every store): Phi* = CoaR_alpha of the cooling share at
alpha = 1 - c_b/c_u, c_b/c_u = 10/185, 0.10, 30/185 (07's CB_LIST) and also 0.05. The plan converts the cooling
buffer to carbon as 'the mass whose no-reversal cooling equals' it: a tonne held from t = 0 to T cools Psi(T), so
the equivalent carbon buffer per credited tonne is Phi* x b_T, b_T = B_T / (Cmax Psi(T)), B_T the store's
contracted cooling and Cmax the largest contracted stock over [0, T] (the tonnes credited). Shown next to it: the
mass-unit buffer at the same alpha in the same unit, CaR_alpha x C_T / Cmax (CaR_alpha, the alpha-quantile of the
mass share, is per tonne still contracted at T; for a decaying contract that is fewer than the tonnes credited).
Checks: (1) the quadrature at T = 100 equals CDR 90's dl and binf; (2) every afforestation case at T = 100 equals
30b's stored losses exactly; (3) the pilot soil at T = 100 matches 12's stand-alone S1 and S2 values within 3
standard errors; (4) 12's SSC port table is reproduced, and offshore WR / onshore PR at T = 100 match 12's stand-
alone values; (5) biochar on 21's global path and seed reproduces 21's rows exactly; (6) the BECCS feedstock
function reproduces 21.feedstock on engine_t_phi0.npz exactly (reversal-year encoding).
Output: out/38_tech_regions.txt, out/38_tech_regions.npz (loss samples), out/38_tech_regions.npy (summary rows).
"""
import importlib.util
import os
import re
import sys
import time
import numpy as np
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                      # python -E -P drops the script directory from sys.path


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


m34 = load("m34", os.path.join(HERE, "34_common.py"))
m12 = load("m12", os.path.join(HERE, "12_soil_geo_evidence.py"))
m21 = load("m21", os.path.join(HERE, "21_biomass.py"))
cc = m34.cc
OUT = cc.OUT
REGIONS = ("pilot", "se_australia", "mediterranean")
HOR = (30, 100)
H, SEED_E = 100, 131
K = int(os.environ.get("C38_K", 4000))             # smaller K only for a smoke test (outputs then get _smoke)
TAG = "" if K == 4000 else "_smoke"
TAU_S, TA = 25.0, 20 / 3                      # 07
SOIL = {k: m12.SOIL[k] for k in ("S1", "S2")}
GEO = ("offshore WR", "onshore WR", "onshore PR")
ALPHA = {"0.05": 0.95, "10/185": 1 - 10 / 185, "0.10": 0.90, "30/185": 1 - 30 / 185}
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def q(x, a):
    return float(np.quantile(x, a))


def forest_cooling(m90, Hh):
    """CDR 90 forest_cooling() with the horizon H replaced by Hh: no-reversal cooling binf and the cooling lost by a
    reversal in year t (t = 0..Hh-1, mid-year), same integrands, same quadrature."""
    Psi, tg = m90.Psi, m90.TAU_G
    Ap = lambda s: np.exp(-s / tg) / tg
    A = lambda s: 1 - np.exp(-s / tg)
    binf = quad(lambda s: Psi(Hh - s) * Ap(s), 0, Hh, limit=200)[0]
    ts = np.arange(Hh) + 0.5
    dl = np.array([quad(lambda s: Psi(Hh - s) * Ap(s), t, Hh, limit=200)[0] + A(t) * Psi(Hh - t) for t in ts])
    return binf, dl


def shared_mult(sig, Kc=K, seed=SEED_E):
    """The shared climate multipliers of engine_many: its first draws from default_rng(seed), same order."""
    rng = np.random.default_rng(seed)
    return [np.exp(s * rng.standard_normal(Kc) - s * s / 2) for s in sig]


def forest(I, z30, chk):
    """Afforestation reversal years and losses for one region. Returns {case: dict(T=..., c={T: x}, m={T: x})}."""
    region = I["region"]
    mn, mf = z30[f"mult|{region}|lag_interannual"]
    bases = [m34.FLOOR, "no floor"] if region == "pilot" else ["no floor"]
    cases, labs = [], []
    for bn in bases:
        cases += [(I["base"][bn], I["base_o"], I["fn"], I["ff"]), (I["base"][bn], I["base_o"], mn, mf)]
        labs += [(bn, "-", "process"), (bn, "lag", "interannual")]
    res, kept = m34.engine_many(I, cases, Kc=K, seed=SEED_E, keep=set(range(len(cases))), log=say)
    m90 = I["m90"]
    cool = {Hh: forest_cooling(m90, Hh) for Hh in HOR}
    out = {}
    for c, (bn, conv, nm) in enumerate(labs):
        Tk = kept[c]
        ref = z30[f"Lc|{region}|{bn}|{conv}|{nm}"][:K]          # [:K] matters only in a smoke test
        e = float(np.max(np.abs(res[c][0] - ref)))
        chk.append((f"(2) {region}, {bn}, {nm}: engine T = 100 losses vs 30b, max |difference| {e:.1e}", e == 0.0))
        d = dict(T=Tk, c={}, m={}, b={})
        for Hh in HOR:
            binf, dl = cool[Hh]
            hit = Tk < Hh
            d["c"][Hh] = np.where(hit, dl[np.minimum(Tk, Hh - 1)], 0).mean(1) / binf
            d["m"][Hh] = hit.mean(1)
            d["b"][Hh] = binf / ((1 - np.exp(-Hh / m90.TAU_G)) * m90.Psi(Hh))
        e2 = float(np.max(np.abs(d["c"][100] - ref)))
        chk.append((f"(2) {region}, {bn}, {nm}: T = 100 cooling share from the kept reversal years vs 30b, "
                    f"max |difference| {e2:.1e}", e2 < 1e-12))
        nmb = "process" if nm == "process" else "lag interannual"
        out[f"afforestation, {nmb}" + (", LANDFIRE floor" if bn == m34.FLOOR else "")] = d
    return out


def exit_years(rng, h0, h1, tc, M):
    """12.soil_exit for sig = 0 (the two settings used here) with K realisations: the practice is kept while
    t < Ts; hazard h0 for t < tc, then h1. Without a shared multiplier the cumulative hazard is the same for every
    realisation, so one searchsorted replaces 12's loop over k."""
    h = np.where(np.arange(H) < tc, h0, h1)
    c = -np.cumsum(np.log1p(-np.minimum(h, 0.999)))
    return np.minimum(np.searchsorted(c, rng.exponential(size=(K, M))), H).astype(np.int16)


def soil(I, Mo, psi, seed):
    """07's soil-carbon store on the region's cells, uniform deployment. Returns {setting: dict(c, m, b)}."""
    on, of = I["on"], I["of"]
    M = len(on)
    ym = I["m90"].YM
    mdp = np.stack([np.interp(ym, [2011, 2035, 2085], [1.0, a, b]) for a, b in zip(on, of)], 1).astype(np.float32)
    rng = np.random.default_rng(seed)
    eta = np.exp(0.3 * rng.standard_normal((H, K)) - 0.045)
    Cs = 1 - (1 - 1 / TA) ** (np.arange(H) + 1)
    out = {}
    for name, p in SOIL.items():
        Ts = exit_years(rng, p["h0"], p["h1"], p["tc"], M)
        S = np.zeros((K, M), np.float32)
        Sbar = np.zeros((H, K))
        for t in range(H):
            e = np.maximum(mdp[t][None, :] * (Mo * eta[t]).astype(np.float32)[:, None] - 1, 0) / TAU_S
            S = np.clip(S + ((t < Ts) - S) / TA - e * S, 0, 1)
            Sbar[t] = S.mean(1)
        d = dict(c={}, m={}, b={}, kept=float(np.mean(Ts >= H)))
        for Hh in HOR:
            d["m"][Hh], d["c"][Hh] = cc.shares(Cs, Sbar, psi, Hh)
            d["b"][Hh] = float((Cs[:Hh] * cc.weights(psi, Hh)).sum() / (Cs[:Hh].max() * psi[Hh]))
        out[f"soil carbon, {name}"] = d
    return out


def ssc_store(rng, scen, psi):
    """DACCS site under one SSC regime: contract = the injection ramp, realised = injected minus leaked."""
    inj, cum, tr = cc.ssc_paths(m12.params(rng, K, scen), H)
    d = dict(c={}, m={}, b={}, trunc=float(tr))
    for Hh in HOR:
        d["m"][Hh], d["c"][Hh] = cc.shares(inj, inj - cum, psi, Hh)
        d["b"][Hh] = float((inj[:Hh] * cc.weights(psi, Hh)[:, None]).sum(0).mean()
                           / (inj[:Hh].max(0).mean() * psi[Hh]))
    return d


def store(C, S, psi):
    """coar_core shares at both horizons for a contract C (T,) or (T, N) and realised S (T, N)."""
    C2 = C if np.ndim(C) == 2 else np.asarray(C)[:, None]
    d = dict(c={}, m={}, b={}, cret={})
    for Hh in HOR:
        d["m"][Hh], d["c"][Hh] = cc.shares(C, S, psi, Hh)
        w = cc.weights(psi, Hh)[:, None]
        cmax = C2[:Hh].max(0)
        d["b"][Hh] = float(((C2[:Hh] * w).sum(0) / (cmax * psi[Hh])).mean())
        d["cret"][Hh] = float((C2[Hh - 1] / cmax).mean())
    return d


def regional_path(w):
    """21.warming_path() with the region's annual-mean warming (30b.warming) in place of the global one."""
    ym = 2021 + np.arange(m21.TMAX) + 0.5
    dT = np.interp(ym, [2011.0, 2035.0, 2085.0], [0.0, w["near_annual"], w["far_annual"]])
    dT[ym > 2085.0] = w["far_annual"]
    return dT


def feedstock(rng, n_cells, Tm):
    """21.feedstock() on a given array of first-event years Tm (K, cells): year index 0..H-1, H = no reversal, the
    encoding of engine_t_phi0.npz (CDR 131 stores H for no event; check (6) prints its range) and of engine_many."""
    Kc, nc = Tm.shape
    k = rng.integers(0, Kc, m21.N)
    j = rng.integers(0, nc, (m21.N, n_cells))
    tr = Tm[k[:, None], j]
    t = np.arange(1, m21.TMAX + 1)
    tt = np.minimum(t, 100)[:, None, None]
    return (tr[None, :, :] >= tt).mean(2)


def beccs(rng, n_cells, Tm):
    """21.beccs() with the feedstock drawn from Tm; same draw order (SSC parameters first, then the feedstock)."""
    N = m21.N
    p = cc.ssc_params(rng, N, "offshore")
    inj, cum, tr = cc.ssc_paths(p, m21.TMAX)
    sup = feedstock(rng, n_cells, Tm)
    step = np.diff(np.vstack([np.zeros((1, N)), inj]), axis=0)
    got = np.cumsum(step * sup, axis=0)
    frac = np.clip(got / np.maximum(inj, 1e-9), 0.0, 1.0)
    return inj, np.maximum(got - cum * frac, 0.0), tr


def boot_se(x, f, B=200, seed=3899):
    rng = np.random.default_rng(seed)
    n = len(x)
    return float(np.std([f(x[rng.integers(0, n, n)]) for _ in range(B)], ddof=1))


def stats3(x):
    return float(np.mean(x)), q(x, cc.BETA), float(cc.cvar(x))


def check_12(stores, chk):
    """(3) pilot soil S1/S2 and (4) offshore WR / onshore PR at T = 100 against 12's stand-alone values (K = 3000,
    one decimal in %): |difference| <= 3 SE x sqrt(1 + 4000/3000) + the rounding of 12's table."""
    txt = open(os.path.join(OUT, "12_soil_geo.txt"), encoding="utf-8").read()
    num = r"\s*([\d.]+)/\s*([\d.]+)/\s*([\d.]+)"
    pat = re.compile(r"^\s+(07 base|soil S2)\s+forest" + num + r"\s+soil" + num + r"\s+offshore" + num +
                     r"\s+onshore" + num, re.M)
    got = {m.group(1): [float(v) / 100 for v in m.groups()[1:]] for m in pat.finditer(txt)}
    assert set(got) == {"07 base", "soil S2"}, got.keys()
    pairs = [("07 base", 3, ("pilot", "soil carbon, S1")), ("soil S2", 3, ("pilot", "soil carbon, S2")),
             ("07 base", 6, ("all", "geological, offshore WR")), ("07 base", 9, ("all", "geological, onshore PR"))]
    fs = (np.mean, lambda x: q(x, cc.BETA), cc.cvar)
    for row, i0, key in pairs:
        x = stores[key]["c"][100]
        for j, (lab, f) in enumerate(zip(("E[L]", "CoaR95", "CoES95"), fs)):
            mine, ref = float(f(x)), got[row][i0 + j]
            tol = 3 * boot_se(x, f) * np.sqrt(1 + 4000 / 3000) + 0.0005
            chk.append((f"(3/4) {key[1]} T = 100 {lab}: {100 * mine:.2f}% vs 12 ({row}) {100 * ref:.1f}%, "
                        f"tolerance {100 * tol:.2f} points", abs(mine - ref) <= tol))


def check_alcalde(chk):
    """(4) 12.check_alcalde() rerun: its rows must equal the rows of 12's output."""
    L = []
    m12.check_alcalde(L)
    txt = open(os.path.join(OUT, "12_soil_geo.txt"), encoding="utf-8").read().splitlines()
    rows = [s for s in L if re.match(r"\s+(offshore|onshore) (WR|PR)\s+\d", s)]
    ok = len(rows) == 6 and all(s in txt for s in rows)
    chk.append((f"(4) SSC port vs Alcalde et al. Table 1: the {len(rows)} rows of 12's table reproduced", ok))
    return rows


def check_21(psi, chk):
    """(5) biochar Q10 = 1.0 on 21's global path with 21's seed (its first draw) = 21's rows; (6) feedstock() on
    engine_t_phi0.npz = 21.feedstock() for the same generator state."""
    recs = np.load(os.path.join(OUT, "21_biomass.npy"), allow_pickle=True)
    C, S = m21.biochar(np.random.default_rng(m21.SEED), m21.warming_path(), 1.0)
    for Hh in HOR:
        m, c = cc.shares(C, S, psi, Hh)
        r = [d for d in recs if d["store"] == "biochar, Q10 = 1.0" and d["T"] == Hh][0]
        e = max(abs(q(c, cc.BETA) - r["CoaR"]), abs(q(m, cc.BETA) - r["CaR"]), abs(float(np.mean(c)) - r["Ec"]))
        chk.append((f"(5) biochar Q10 = 1.0, T = {Hh}, 21's path and seed vs 21: max |difference| {e:.1e}", e < 1e-12))
    Tm = np.load(os.path.join(cc.AN, "out", "wu", "engine_t_phi0.npz"))["T"]
    a = m21.feedstock(np.random.default_rng(7), 20)
    b = feedstock(np.random.default_rng(7), 20, Tm)
    chk.append((f"(6) feedstock() vs 21.feedstock() on engine_t_phi0.npz (years {Tm.min()}..{Tm.max()}): "
                f"identical {np.array_equal(a, b)}", bool(np.array_equal(a, b))))
    return float(np.mean(Tm < 100))


def summarize(region, name, d):
    """Rows of the tables for one store: cooling and mass at both horizons and the buffer schedule."""
    rows = []
    for Hh in HOR:
        c, m = np.asarray(d["c"][Hh]), np.asarray(d["m"][Hh])
        cret = d.get("cret", {}).get(Hh, 1.0)
        okm = cret >= m21.C_MIN
        r = dict(region=region, store=name, T=Hh, b=float(d["b"][Hh]), cret=cret)
        r["Ec"], r["CoaR"], r["CoES"] = stats3(c)
        r["Em"], r["CaR"], r["CVaRm"] = stats3(m) if okm else (np.nan,) * 3
        r["se_CoaR"] = boot_se(c, lambda x: q(x, cc.BETA))
        for k, a in ALPHA.items():
            r[f"phi|{k}"] = q(c, a)
            r[f"carbon|{k}"] = q(c, a) * r["b"]
            r[f"mass|{k}"] = q(m, a) * cret if okm else np.nan      # mass-unit buffer, t per t credited
        rows.append(r)
    return rows


def compute(psi, chk):
    stores = {}
    rng = np.random.default_rng(3801)
    for scen in GEO:
        stores[("all", f"geological, {scen}")] = ssc_store(rng, scen, psi)
    rng = np.random.default_rng(3802)
    zero = np.zeros(m21.TMAX)
    for pool in ("sawnwood", "wood panels"):
        for haz in m21.HWP_HAZ:
            C, S = m21.wood(rng, zero, pool, haz)
            lab = f"{pool}, HL {m21.HWP[pool]:.0f} yr" + (f", loss {100 * haz:.1f}%/yr" if haz > 0 else "")
            stores[("all", lab)] = store(C, S, psi)
    z30 = np.load(os.path.join(OUT, "30b_century_region.npz"))
    for ir, region in enumerate(REGIONS):
        t0 = time.time()
        I = m34.inputs(region)
        say(f"{region}: {len(I['lat']):,} cells, sigma {I['sig'][0]:.3f} / {I['sig'][1]:.3f}, annual warming "
            f"{I['w']['near_annual']:.2f} / {I['w']['far_annual']:.2f} K (2030s / 2080s)")
        F = forest(I, z30, chk)
        Mo = shared_mult(I["sig"])[1]
        stores.update({(region, k): v for k, v in soil(I, Mo, psi, 3810).items()})
        dT = regional_path(I["w"])
        for i, q10 in enumerate(m21.Q10S):
            C, S = m21.biochar(np.random.default_rng(3820 + i), dT, q10)
            stores[(region, f"biochar, Q10 = {q10:.1f}")] = store(C, S, psi)
        for k, d in F.items():
            for nc in (1, 20):
                inj, S, tr = beccs(np.random.default_rng(3840 + nc), nc, d["T"].astype(np.int16))
                nm = k.replace("afforestation, ", "")
                stores[(region, f"BECCS, {nc} cell{'s' if nc > 1 else ''}, feedstock {nm}")] = store(inj, S, psi)
            d["P"] = float((d["T"] < H).mean())
            del d["T"]
            stores[(region, k)] = d
        say(f"  {region} done in {time.time() - t0:.0f} s")
    return stores


def pc(x, w=6, d=1):
    return f"{'n/a':>{w}}" if not np.isfinite(x) else f"{100 * x:{w}.{d}f}"


def order(rows):
    g = lambda s: next(i for i, p in enumerate(("afforestation", "soil", "geological", "biochar", "sawnwood",
                                                    "wood panels", "BECCS")) if s.startswith(p))
    rg = {"pilot": 0, "se_australia": 1, "mediterranean": 2, "all": 3}
    return sorted(rows, key=lambda r: (g(r["store"]), r["store"], rg[r["region"]], r["T"]))


def tables(rows):
    L = ["", "Losses in % of the contracted cooling (c) and of the contracted stock at T (m); 'all' = no regional "
         "input; n/a = contract below 1% of its peak at T (21's rule); se = bootstrap standard error of CoaR95",
         f"  {'store':48s} {'region':13s} {'T':>3s} | {'E[c]':>6s} {'CoaR95':>6s} {'se':>4s} {'CoES95':>6s} | "
         f"{'E[m]':>6s} {'CaR95':>6s} {'CVaR95':>6s} | {'Co/Ca':>5s}"]
    for r in order(rows):
        ra = r["CoaR"] / r["CaR"] if np.isfinite(r["CaR"]) and r["CaR"] > 0 else np.nan
        L.append(f"  {r['store']:48s} {r['region']:13s} {r['T']:3d} | {pc(r['Ec'])} {pc(r['CoaR'])} "
                 f"{pc(r['se_CoaR'], 4)} {pc(r['CoES'])} | {pc(r['Em'])} {pc(r['CaR'])} {pc(r['CVaRm'])} | "
                 f"{'  n/a' if not np.isfinite(ra) else f'{ra:5.2f}'}")
    ks = [k for k in ALPHA if k != "0.05"]
    for Hh in HOR:
        L += ["", f"Buffer schedule, T = {Hh} yr: Phi* = CoaR at alpha = 1 - c_b/c_u (% of contracted cooling); "
              "carbon = Phi* x b_T, tonnes held without reversal per tonne credited; mass = mass-unit buffer at the same "
              "alpha, CaR_alpha x C_T / Cmax, also in tonnes per tonne credited",
              f"  {'store':48s} {'region':13s} {'b_T':>5s} | " + " ".join(f"{'Phi ' + k:>11s}" for k in ks) + " | "
              + " ".join(f"{'C ' + k:>9s}" for k in ks) + " | " + " ".join(f"{'M ' + k:>9s}" for k in ks)]
        for r in order([r for r in rows if r["T"] == Hh]):
            L.append(f"  {r['store']:48s} {r['region']:13s} {r['b']:5.3f} | "
                     + " ".join(pc(r[f'phi|{k}'], 11) for k in ks) + " | "
                     + " ".join(f"{r[f'carbon|{k}']:9.3f}" for k in ks) + " | "
                     + " ".join(f"{r[f'mass|{k}']:9.3f}" for k in ks))
    return L


def main():
    t0 = time.time()
    say(__doc__.split("\n")[0])
    say("")
    chk = []
    psi = cc.psi_grid(m21.TMAX)
    md, m90, _ = cc.pilot()
    binf, dl = forest_cooling(m90, H)
    e = max(abs(binf - md.binf), float(np.max(np.abs(dl - md.dl))))
    chk.append((f"(1) forest_cooling(T = 100) vs CDR 90 dl and binf: max |difference| {e:.1e}", e == 0.0))
    p_phi0 = check_21(psi, chk)
    ssc_rows = check_alcalde(chk)
    stores = compute(psi, chk)
    check_12(stores, chk)
    rows = [r for (region, name), d in stores.items() for r in summarize(region, name, d)]
    L = tables(rows)
    L += ["", "Afforestation: share of cells reversed within 100 yr (mean over realisations)"]
    L += [f"  {name:48s} {region:13s} {d['P']:.3f}" for (region, name), d in stores.items() if "P" in d]
    L += [f"  21's BECCS feedstock file engine_t_phi0.npz (pilot): {p_phi0:.3f}",
          "", "Soil carbon: share of cells whose practice is kept for 100 yr"]
    L += [f"  {name:48s} {region:13s} {d['kept']:.3f}" for (region, name), d in stores.items() if "kept" in d]
    L += ["", "SSC port rows reproduced from 12 (cumulative leakage %, P50 / upper 5%):"] + ssc_rows
    for s in L:
        say(s)
    say("")
    say("Checks")
    for s, ok in chk:
        say(f"  {s} -> {'PASS' if ok else 'FAIL'}")
    nf = sum(not ok for _, ok in chk)
    say(f"all checks PASS ({len(chk)})" if nf == 0 else f"{nf} of {len(chk)} checks FAIL -- do not use")
    say(f"run time {time.time() - t0:.0f} s")
    open(os.path.join(OUT, f"38_tech_regions{TAG}.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
    np.save(os.path.join(OUT, f"38_tech_regions{TAG}.npy"), np.array(rows, dtype=object), allow_pickle=True)
    smp = {f"{u}|{region}|{name}|{Hh}": np.asarray(d[u][Hh], np.float32)
           for (region, name), d in stores.items() for Hh in HOR for u in ("c", "m")}
    np.savez_compressed(os.path.join(OUT, f"38_tech_regions{TAG}.npz"), **smp)


if __name__ == "__main__":
    main()
