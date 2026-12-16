"""07 - Multi-technology portfolio programme of RP(7) Sec. 7: least-cost deployment under a CoES budget, the
cooling-unit buffer, the Euler allocation of the risk, and what the endogenous climate coupling does to convexity
and to the Euler identity.

Decision set (one unit = one unit of final contracted stock, capacity 1 per variable)
  forest      afforestation in each of the 1,803 pilot cells; reversal by the main engine model of script 131 (t copula,
              independent years, shared multipliers xi_f, xi_o, SSP3-7.0, Cox + LANDFIRE floor), stand-replacing;
              stock A(s) = 1 - exp(-s/28)
  soil        soil carbon in each pilot cell; maintained store of script 02 (relaxation 20/3 yr); drought loss rate
              (m_d,m(t) M e^eta_t - 1)_+ / 25 with the cell's drought multiplier path, the shared other-disturbance
              multiplier M = exp(sigma_o xi_o - sigma_o^2/2) of the forest engine (cross-technology climate driver)
              and a regional year shock eta_t ~ N(-0.045, 0.3^2); practice reversal 1 %/yr per cell, independent
  geological  DACCS sites under two regulatory regimes (SSC of Lee et al. 2026: offshore well regulated, onshore
              poorly regulated), M/4 sites each; all sites of a regime share the SSC draw (regime dependence)
Cooling in permanent-tonne equivalents (pte): cooling at T = 100 yr of a stock path divided by Psi(T), the cooling
of one tonne removed at t = 0 and held to T. Loss of a variable = contracted minus realised cooling (discrete form
of RP(7) Eqs. 2-8; year s weighted by Psi(T-s) - Psi(T-s-1)).
Programme: Eq. 18 plus the delivery constraint it lacks (without it u = 0 is optimal):
  min sum_j f_j(u_j)  s.t.  sum_j u_j (b_j - E l_j) >= B_E,  CoES_0.95(L(u)) <= C_bar,  0 <= u_j <= 1
  f_j(u) = c_j r (u/r)^g / g, r = 0.5, g = 1.6 (CDR article); c = 120 forest, 27.5 soil (IPCC AR6 midpoints as in the
  CDR article), 200 DACCS (AR6 WGIII SPM C.11.1: 100-300 USD/tCO2); B_E = 0.25 M b_forest (CDR article).
  Column generation of script 96 (12 k-means clusters of the cells, one cluster per DACCS regime).
Frontier: C_bar = fractions of the CoES of the cost-only portfolio. Shadow price of the budget by finite
differences = the buffer cost c_b (USD per pte) at which the penalised form min f + c_b CoES gives the same
portfolio (Prop. 7.1: G(Phi*) = c_b CoES).
Euler allocation at the central budget (C_bar = 0.5 x cost-only CoES): d CoES / d u_j = sum_k w_k l_kj with the
Rockafellar-Uryasev tail weights w (atom split); buffer rate of project j = that / b_j, against the flat rate.
Coupling (the planner's problem: the global fleet has the composition of u; one unit = s0 GtCO2, s0 such that the
central portfolio is S GtCO2; the fleet realisation is the portfolio's own, i.e. comonotone, an upper bound):
dTg(t) = kappa sum_s AGTP(t-s) R(s), R = increments of the fleet shortfall; hazards x exp(b dTg), soil drought loss
x exp(b_o dTg) (dTg < 0 treated as 0; negative process sensitivities set to 0). Exact on common random numbers: the
engine stores every cell-year with E/q in [1, G_MAX) before the first event; with tilt g >= 1 an event occurs iff
E/q < g.
  (a) CoES of the central portfolio coupled vs exogenous (violation of the budget)
  (b) Euler identity: sum_j u_j dCoES/du_j = d CoES(s u)/ds at s = 1 (central differences +-5%), excess over CoES
  (c) sequential convex approximation: re-solve with the loss matrix at the warming of the previous solution
  (d) convexity along the segment between the cost-only and the tightest frontier portfolios
Output: out/07_portfolio{COAR_TAG}.txt, .npz (COAR_TAG empty by default)
"""
import importlib.util
import os
import sys
import time
import numpy as np
from scipy import sparse
from scipy.cluster.vq import kmeans2
from scipy.optimize import linprog
from scipy.special import stdtr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coar_core as cc

K, SEED, H, BETA = int(os.environ.get("COAR_K", 3000)), 2027, 100, 0.95
TAU_G, TAU_S, TA, HP = 28.0, 25.0, 20 / 3, 0.01
COST = {"forest": 120.0, "soil": 27.5, "geo": 200.0}
G_MAX = float(os.environ.get("COAR_GMAX", 6.0))
GAM, BIGM = 1.6, 1e5
FRONT = (1.0, 0.7, 0.5, 0.3, 0.15, 0.05)               # C_bar = CoES_min + f (CoES_cost-only - CoES_min)
TECHS = ("forest", "soil", "offshore", "onshore")
N_GEO = 450
CB_LIST = (10 / 185, 0.10, 30 / 185)                  # c_b / c_u of the CDR article
SENS_OBS = (float(__import__("json").load(open(os.path.join(cc.OUT, "m1_b.json")))["f"]), 0.29)  # fire (04d), other (process) per K global
SCEN = [("process", 1, 100.0), ("observed", 1, 100.0), ("observed", 1, 500.0), ("observed", 30, 100.0)]
FD = 0.10
THETA = np.linspace(0, 1, 9)


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def forest_engine(md, m90, m131, K, seed, dT=None, B=None):
    """Main engine model of script 131 (as in 05). Exogenous (dT None): first-event years T0 (K, M), the shared
    multipliers, and the candidates (t, k, m, j, E/q) with 1 <= E/q < G_MAX before the first event. With a prescribed
    warming dT (H, K) and sensitivities B (2, M): direct simulation, hazards x exp(B dT) (test of the candidates)."""
    Hh, M = md.Hf.shape[0], md.M
    D = m90.m88.gc_dist(md.c["lat"], md.c["lon"])
    f = m131.fitted()
    nu = f["nu"]
    Lc = np.linalg.cholesky(m131.corr_matrix(D, f["t"]) + 1e-9 * np.eye(M))
    dH = [np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0) for Hc in (md.Hf, md.Ho)]
    rng = np.random.default_rng(seed)
    mult = [np.exp(s * rng.standard_normal(K) - s * s / 2) for s in (md.sig_f, md.sig_o)]
    alive = np.ones((K, M), bool)
    T = np.full((K, M), Hh, np.int16)
    cand = []
    for t in range(Hh):
        for j in (0, 1):
            Z = (Lc @ rng.standard_normal((M, K))).T
            E = -np.log(stdtr(nu, Z / np.sqrt(rng.chisquare(nu, K) / nu)[:, None]))     # event: U > exp(-q)
            q = mult[j][:, None] * dH[j][t][None, :]
            if dT is not None:
                q = q * np.exp(B[j][None, :] * np.maximum(dT[t], 0)[:, None])
            ev = alive & (E < q)
            if dT is None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = E / q
                kk, mm = np.nonzero(alive & ~ev & (r < G_MAX))
                cand.append((np.full(len(kk), t, np.int16), kk.astype(np.int16), mm.astype(np.int16),
                             np.full(len(kk), j, np.int8), r[kk, mm].astype(np.float32)))
            T[ev] = t
            alive &= ~ev
        if t % 25 == 0:
            print(f"  forest engine year {t}", flush=True)
    if dT is not None:
        return T
    cand = [np.concatenate([c[i] for c in cand]) for i in range(5)]
    return T, mult, cand


class World:
    pass


def build():
    """Exogenous engine, soil and geological inputs, sensitivities; all random numbers drawn here (common to all runs)."""
    W = World()
    md, m90, m131 = cc.pilot()
    m03 = load("m03", os.path.join(HERE, "03_coupled_simulator.py"))
    M = W.M = md.M
    T0, mult, cand = forest_engine(md, m90, m131, K, SEED)
    o = np.argsort(cand[0], kind="stable")
    W.T0, W.cand = T0, [c[o] for c in cand]
    W.cstart = np.searchsorted(W.cand[0], np.arange(H + 1))
    W.Mo = mult[1]
    rng = np.random.default_rng(SEED + 1)
    on, of = m90.mult_other(md.c, "ssp370")
    W.mdp = np.stack([np.interp(m90.YM, [2011, 2035, 2085], [1.0, a, b]) for a, b in zip(on, of)], 1).astype(np.float32)
    W.eta = np.exp(0.3 * rng.standard_normal((H, K)) - 0.045)
    W.Ts = np.minimum(rng.geometric(HP, (K, M)) - 1, H).astype(np.int16)
    psi = cc.psi_grid(H)
    W.w = cc.weights(psi, H).astype(np.float32)
    W.psiH = psi[H]
    W.Cs = (1 - (1 - 1 / TA) ** (np.arange(H) + 1)).astype(np.float32)
    short, contract, W.geo_loss = [], [], np.zeros((K, 2))
    for i, scen in enumerate(("offshore", "onshore")):
        inj, cum, _ = cc.ssc_paths(cc.ssc_params(rng, K, scen), H)
        short.append(cum / inj[-1])
        contract.append(inj[:, 0] / inj[-1, 0])
        W.geo_loss[:, i] = (short[-1] * W.w[:, None]).sum(0) / W.psiH
    W.geo_short = np.stack(short, 2)                                         # (H, K, 2)
    W.A = 1 - np.exp(-(np.arange(H) + 0.5) / TAU_G)
    W.dl, W.psiH_f = md.dl, m90.Psi(H)
    b_f, b_s = md.binf / W.psiH_f, float((W.Cs * W.w).sum() / W.psiH)
    b_g = [float((c * W.w).sum() / W.psiH) for c in contract]
    W.b = np.r_[np.full(M, b_f), np.full(M, b_s), b_g]
    W.cvec = np.r_[np.full(M, COST["forest"]), np.full(M, COST["soil"]), COST["geo"], COST["geo"]]
    W.cap = np.r_[np.ones(2 * M), N_GEO, N_GEO]
    W.rvec = 0.5 * W.cap
    W.tech = np.r_[np.zeros(M, int), np.ones(M, int), 2, 3]
    xy = np.c_[md.c["lat"], md.c["lon"] * np.cos(np.deg2rad(md.c["lat"]))]
    _, lab = kmeans2(xy, 12, minit="++", seed=96)
    W.labels = np.r_[lab, lab, 12, 13]
    dTg_far = m03.global_warming_far()
    fn, ff = m90.m88.multipliers(md.c, "fire", "ssp370")
    bp = [np.clip(np.log(np.maximum(x, 1e-6)) / dTg_far, 0, None) for x in (ff, of)]
    W.B = {"process": np.vstack(bp), "observed": np.vstack([np.full(M, SENS_OBS[0]), np.full(M, SENS_OBS[1])])}
    W.bo = {"process": float(np.median(bp[1])), "observed": SENS_OBS[1]}
    W.agtp = cc.agtp_per_gt(H)
    W.ncand = len(W.cand[0])
    return W


def simulate(W, u, scen=None, s0=0.0, dT_fixed=None):
    """Per-unit cooling losses (K, n) in pte, the warming path (H, K) and the largest hazard tilt.
    scen = (sensitivity kind, kappa, S): coupled, the fleet = s0 u (GtCO2), each realisation its own warming;
    dT_fixed (H, K): prescribed warming instead (the loss matrix is then linear in u)."""
    M = W.M
    Tn = W.T0.copy()
    S = np.zeros((K, M), np.float32)
    ls = np.zeros((K, M), np.float32)
    R = np.zeros((K, H))
    dT = np.zeros((H, K)) if dT_fixed is None else dT_fixed
    if u is None:
        u = np.zeros(len(W.b))
    uf, us, ug = u[:M].astype(np.float32), u[M:2 * M].astype(np.float32), u[2 * M:]
    prev, gmax = np.zeros(K), 1.0
    kind, kap = (scen[0], scen[1]) if scen else (None, 0.0)
    for t in range(H):
        if scen and t > 0 and dT_fixed is None:
            dT[t] = kap * (R[:, :t] @ W.agtp[t - np.arange(t)])
        d = np.maximum(dT[t], 0)
        if scen:
            a, b = W.cstart[t], W.cstart[t + 1]
            ck, cm, cj, cr = W.cand[1][a:b], W.cand[2][a:b], W.cand[3][a:b], W.cand[4][a:b]
            g = np.exp(W.B[kind][cj, cm] * d[ck])
            if len(g):
                gmax = max(gmax, float(g.max()))
            hit = (cr < g) & (Tn[ck, cm] > t)
            Tn[ck[hit], cm[hit]] = t
        sf = W.A[t] * ((Tn <= t) @ uf)
        tilt = np.exp(W.bo[kind] * d) if scen else 1.0
        e = np.maximum(W.mdp[t][None, :] * (W.Mo * W.eta[t] * tilt).astype(np.float32)[:, None] - 1, 0) / TAU_S
        S = np.clip(S + ((t < W.Ts) - S) / TA - e * S, 0, 1)
        gap = W.Cs[t] - S
        ls += gap * W.w[t]
        tot = sf + gap @ us + W.geo_short[t] @ ug
        if scen and dT_fixed is None:
            R[:, t] = s0 * (tot - prev)
        prev = tot
    lf = np.where(Tn < H, W.dl[np.minimum(Tn, H - 1)], 0) / W.psiH_f
    return np.hstack([lf, ls / W.psiH, W.geo_loss]), dT, gmax


def fcost(u, W):
    return float((W.cvec * W.rvec * (np.maximum(u, 0) / W.rvec) ** GAM / GAM).sum())


def price(W, bd, L, pi, mu):
    g = pi * bd - (mu @ L if mu is not None else 0.0)
    u = np.where(g > 0, W.rvec * (np.maximum(g, 0) / W.cvec) ** (1 / (GAM - 1)), 0.0)
    return np.minimum(u, W.cap)


def cost_only(W, L, B_E):
    """min f s.t. delivery: u(pi) closed form, pi by bisection."""
    bd = W.b - L.mean(0)
    lo, hi = 0.0, 1.0
    while (bd @ price(W, bd, L, hi, None)) < B_E:
        hi *= 2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (bd @ price(W, bd, L, mid, None)) < B_E else (lo, mid)
    return price(W, bd, L, hi, None)


def min_coes(W, L, B_E):
    """min CoES s.t. delivery and capacity (LP, HiGHS)."""
    Kk, n = L.shape
    bd = W.b - L.mean(0)
    inv = 1 / ((1 - BETA) * Kk)
    c = np.r_[np.zeros(n), 1.0, np.full(Kk, inv)]
    A = sparse.vstack([sparse.hstack([-sparse.csr_matrix(bd[None]), sparse.csr_matrix((1, 1 + Kk))]),
                       sparse.hstack([sparse.csr_matrix(L), -sparse.csr_matrix(np.ones((Kk, 1))), -sparse.identity(Kk)])],
                      format="csr")
    r = linprog(c, A_ub=A, b_ub=np.r_[-B_E, np.zeros(Kk)],
                bounds=[(0, x) for x in W.cap] + [(None, None)] + [(0, None)] * Kk, method="highs")
    return r.fun, r.x[:n]


def solve(W, L, B_E, C_bar, max_iter=500, tol=1e-7):
    """Column generation of script 96 with per-variable capacities; returns u, cost, CoES dual (USD per pte)."""
    Kk, n = L.shape
    bd = W.b - L.mean(0)
    inv = 1 / ((1 - BETA) * Kk)
    ncl = W.labels.max() + 1
    cols = []
    for c in range(ncl):
        mk = W.labels == c
        for frac in (0.0, 1.0):
            cols.append((c, np.where(mk, frac * W.cap, 0.0)))
    for it in range(max_iter):
        J = len(cols)
        U = np.stack([u for _, u in cols], 1)
        cost = np.array([fcost(u, W) for _, u in cols])
        nv = J + 1 + Kk + 1
        cobj = np.r_[cost, 0.0, np.zeros(Kk), BIGM]
        A_ub = sparse.vstack([sparse.csr_matrix(np.r_[-(bd @ U), 0.0, np.zeros(Kk), 0.0][None]),
                              sparse.csr_matrix(np.r_[np.zeros(J), 1.0, np.full(Kk, inv), -1.0][None]),
                              sparse.hstack([sparse.csr_matrix(L @ U), -sparse.csr_matrix(np.ones((Kk, 1))),
                                             -sparse.identity(Kk), sparse.csr_matrix((Kk, 1))])], format="csr")
        A_eq = sparse.csr_matrix((np.ones(J), ([c for c, _ in cols], np.arange(J))), shape=(ncl, nv))
        r = linprog(cobj, A_ub=A_ub, b_ub=np.r_[-B_E, C_bar, np.zeros(Kk)], A_eq=A_eq, b_eq=np.ones(ncl),
                    bounds=[(0, None)] * J + [(None, None)] + [(0, None)] * Kk + [(0, None)], method="highs")
        if not r.success:
            return dict(ok=False, msg=r.message)
        y = -r.ineqlin.marginals
        pi, lam, mu = y[0], y[1], y[2:]
        eta = r.eqlin.marginals
        u_new = price(W, bd, L, pi, mu)
        added = 0
        for c in range(ncl):
            uc = np.where(W.labels == c, u_new, 0.0)
            red = fcost(uc, W) - pi * (bd @ uc) + mu @ (L @ uc) - eta[c]
            if red < -tol * max(1.0, abs(r.fun)):
                cols.append((c, uc))
                added += 1
        if added == 0:
            break
    u = U @ r.x[:J]
    return dict(ok=r.x[-1] < 1e-6, u=u, cost=fcost(u, W), lam=float(lam), pi=float(pi), iters=it + 1, slack=r.x[-1])


def coes(x):
    n = int(round((1 - BETA) * len(x)))
    return float(np.sort(x)[-n:].mean())


def euler(L, u):
    """d CoES / d u_j: mean of l_j over the (1 - BETA) K largest portfolio losses (Rockafellar-Uryasev weights)."""
    n = int(round((1 - BETA) * L.shape[0]))
    top = np.argsort(L @ u)[-n:]
    return L[top].mean(0)
def mix(W, u, L):
    """Share of the expected delivered cooling by technology."""
    d = u * (W.b - L.mean(0))
    return [d[W.tech == i].sum() / d.sum() for i in range(4)]


def main():
    t0 = time.time()
    W = build()
    M, n = W.M, len(W.b)
    L0, _, _ = simulate(W, None)
    B_E = 0.25 * M * W.b[0]
    print(f"setup + exogenous losses {time.time() - t0:.0f} s; candidates {W.ncand:,}", flush=True)
    A = W.A
    bf_alt = float((A * W.w).sum() / W.psiH)
    X = [__doc__.split("\n")[0], "",
         f"K = {K}, H = {H} yr, SSP3-7.0; variables {n} (forest {M}, soil {M}, geological 2 x {N_GEO} units)",
         f"contracted cooling per unit b (pte): forest {W.b[0]:.3f} (cipo kernel {bf_alt:.3f}), soil {W.b[M]:.3f}, "
         f"offshore {W.b[-2]:.3f}, onshore {W.b[-1]:.3f}; delivery B_E = {B_E:.1f} pte", "",
         "Stand-alone technology portfolios (all variables of the technology at capacity), loss in % of contracted cooling:",
         f"  {'technology':11s} {'E[L]':>6s} {'CoaR95':>7s} {'CoES95':>7s}"]
    for i, nm in enumerate(TECHS):
        x = L0[:, W.tech == i] @ W.cap[W.tech == i] / (W.b[W.tech == i] @ W.cap[W.tech == i])
        X.append(f"  {nm:11s} {100 * x.mean():6.2f} {100 * np.quantile(x, BETA):7.2f} {100 * coes(x):7.2f}")

    # frontier
    u_c = cost_only(W, L0, B_E)
    C_hi = coes(L0 @ u_c)
    t1 = time.time()
    C_lo, u_lo = min_coes(W, L0, B_E)
    print(f"min CoES LP {time.time() - t1:.0f} s", flush=True)
    X += ["", f"Frontier (C_bar = CoES_min + f (CoES_cost-only - CoES_min); CoES_min {C_lo:.2f}, cost-only {C_hi:.2f} pte):",
          f"  {'f':>5s} {'C_bar':>7s} {'cost':>9s} {'CoES':>7s} {'CoES/b':>7s} {'lambda':>8s} | delivered cooling share: "
          f"{'forest':>6s} {'soil':>6s} {'offsh':>6s} {'onsh':>6s} | iters"]
    sols = {}
    for f in FRONT:
        Cb = C_lo + f * (C_hi - C_lo)
        s = solve(W, L0, B_E, Cb)
        if not s.get("ok"):
            X.append(f"  {f:5.2f} {Cb:7.2f} not solved: {s.get('msg', s.get('slack'))}")
            continue
        s["Cb"] = Cb
        sols[f] = s
        sh = mix(W, s["u"], L0)
        X.append(f"  {f:5.2f} {Cb:7.2f} {s['cost']:9.1f} {coes(L0 @ s['u']):7.2f} "
                 f"{coes(L0 @ s['u']) / (s['u'] @ W.b):7.3f} {s['lam']:8.2f} | {'':25s}"
                 + " ".join(f"{100 * x:5.1f}%" for x in sh) + f" | {s['iters']}")
        print(X[-1], flush=True)
    fs = sorted(sols)
    if len(fs) >= 3:
        k = fs.index(0.5) if 0.5 in fs else len(fs) // 2
        a, b = sols[fs[k - 1]], sols[fs[k + 1]]
        X.append(f"  shadow price check at f = {fs[k]}: LP dual {sols[fs[k]]['lam']:.2f}, finite difference "
                 f"{(a['cost'] - b['cost']) / (b['Cb'] - a['Cb']):.2f} USD per pte of CoES")
    fc = 0.5 if 0.5 in sols else fs[len(fs) // 2]
    u0 = sols[fc]["u"]
    Cb = sols[fc]["Cb"]
    Lp = L0 @ u0
    g = euler(L0, u0)
    tot_b = u0 @ W.b
    X += ["", f"Euler allocation at f = {fc} (C_bar {Cb:.2f} pte): sum u dCoES/du = {u0 @ g:.3f}, CoES {coes(Lp):.3f}",
          f"  buffer rate = dCoES/du_j / b_j (pte of buffer per pte contracted); flat rate CoES / sum u b = "
          f"{coes(Lp) / tot_b:.4f}",
          f"  {'technology':11s} {'deployed':>9s} {'mean':>7s} {'p10':>7s} {'p90':>7s} {'share of CoES':>13s} "
          f"{'share of contracted':>19s}"]
    rate = g / W.b
    for i, nm in enumerate(TECHS):
        k = (W.tech == i) & (u0 > 1e-4)
        if not k.any():
            X.append(f"  {nm:11s} {0:9.1f}")
            continue
        wq = u0[k] * W.b[k]
        X.append(f"  {nm:11s} {u0[k].sum():9.1f} {(rate[k] * wq).sum() / wq.sum():7.4f} {np.quantile(rate[k], .1):7.4f} "
                 f"{np.quantile(rate[k], .9):7.4f} {100 * (u0[k] @ g[k]) / (u0 @ g):12.1f}% {100 * wq.sum() / tot_b:18.1f}%")
    X += ["", "Cooling-unit buffer (Prop. 7.1; c_u = 1, alpha = 1 - c_b): Phi* = CoaR_alpha, G(Phi*) = c_b CoES_alpha",
          f"  {'c_b/c_u':>8s} {'alpha':>6s} {'Phi* (pte)':>10s} {'Phi*/contracted':>15s} {'G(Phi*)':>9s} "
          f"{'c_b CoES':>9s} {'min G on grid':>13s}"]
    for c in CB_LIST:
        al = 1 - c
        phi = np.quantile(Lp, al)
        G = lambda p: c * p + np.maximum(Lp - p, 0).mean()
        grid = np.linspace(0, Lp.max(), 2001)
        X.append(f"  {c:8.3f} {al:6.3f} {phi:10.2f} {phi / tot_b:15.4f} {G(phi):9.3f} {c * cc.cvar(Lp, al):9.3f} "
                 f"{min(G(p) for p in grid):13.3f}")
    # coupling
    X += ["", "Endogenous coupling (fleet with the composition of u, own realisation = comonotone upper bound):",
          f"  scenario: sensitivities, kappa, S (GtCO2 of the central portfolio); tilt check: largest hazard tilt vs "
          f"G_MAX = {G_MAX}",
          f"  {'scenario':22s} {'dT2120':>7s} {'p95':>6s} {'tilt':>5s} | {'CoES ex':>7s} {'CoES cp':>7s} {'viol %':>7s} | "
          f"{'Euler sum':>9s} {'dCoES/ds':>8s} {'excess %':>8s} | {'SCA cost':>9s} {'cost +%':>7s} {'SCA CoES':>8s} "
          f"{'iters':>5s}"]
    res = {}
    Cex = coes(Lp)
    stock = lambda u: u[:M].sum() * W.A[-1] + u[M:2 * M].sum() * W.Cs[-1] + u[2 * M:].sum()   # contracted stock at T
    for kind, kap, S in SCEN:
        s0 = S / stock(u0)                                   # GtCO2 per unit of contracted stock
        nm = f"{kind} k{kap} S{S:g}"
        Lc, dT, gm = simulate(W, u0, (kind, kap, S), s0)
        Cc = coes(Lc @ u0)
        ge = euler(Lc, u0)
        Cp = coes(simulate(W, u0 * (1 + FD), (kind, kap, S), s0)[0] @ (u0 * (1 + FD)))
        Cm = coes(simulate(W, u0 * (1 - FD), (kind, kap, S), s0)[0] @ (u0 * (1 - FD)))
        dds = (Cp - Cm) / (2 * FD)
        # sequential convex approximation: loss matrix at the warming of the previous solution
        u, it, dTk, hist = u0, 0, dT, []
        for it in range(1, 5):
            Lk, _, _ = simulate(W, None, (kind, kap, S), s0, dT_fixed=dTk)
            sk = solve(W, Lk, B_E, Cb)
            if not sk.get("ok"):
                break
            un = sk["u"]
            Lr, dTk, _ = simulate(W, un, (kind, kap, S), s0)
            hist.append((sk["cost"], coes(Lr @ un), np.abs(un - u).max()))
            if np.abs(un - u).max() < 1e-3:
                u = un
                break
            u = un
        sca_cost, sca_coes = hist[-1][:2] if hist else (np.nan, np.nan)
        res[nm] = dict(dT=dT[-1], u=u, Lc=Lc @ u0, hist=hist, viol=Cc / Cb - 1, exc=dds / (u0 @ ge) - 1)
        X.append(f"  {nm:22s} {dT[-1].mean():7.4f} {np.quantile(dT[-1], .95):6.3f} {gm:5.2f} | {Cex:7.2f} {Cc:7.2f} "
                 f"{100 * (Cc / Cex - 1):+7.2f} | {u0 @ ge:9.3f} {dds:8.3f} {100 * res[nm]['exc']:+8.2f} | "
                 f"{sca_cost:9.1f} {100 * (sca_cost / sols[fc]['cost'] - 1):+7.2f} {sca_coes:8.2f} {len(hist):5d}")
        print(X[-1], flush=True)
        if gm >= G_MAX:
            X.append(f"    WARNING: tilt {gm:.2f} >= G_MAX, events with E/q >= {G_MAX} are missed")

    # convexity of the coupled CoES along the segment between the cost-only and the tightest frontier portfolio
    kind, kap, S = SCEN[-1]
    s0 = S / stock(u0)
    ua, ub = u_c, sols[fs[-1]]["u"]
    cv_ex, cv_cp = [], []
    for th in THETA:
        ut = (1 - th) * ua + th * ub
        cv_ex.append(coes(L0 @ ut))
        cv_cp.append(coes(simulate(W, ut, (kind, kap, S), s0)[0] @ ut))
    cv_ex, cv_cp = np.array(cv_ex), np.array(cv_cp)
    chord = lambda y: y - ((1 - THETA) * y[0] + THETA * y[-1])
    sec = lambda y: np.diff(y, 2)
    X += ["", f"Convexity along u(theta) = (1 - theta) u_cost-only + theta u_tightest ({kind}, kappa {kap}, S {S:g}): "
          "CoES minus the chord (> 0 = above the chord, violates convexity), second differences",
          "  theta     " + " ".join(f"{x:7.3f}" for x in THETA),
          "  exogenous " + " ".join(f"{x:+7.3f}" for x in chord(cv_ex)),
          "  coupled   " + " ".join(f"{x:+7.3f}" for x in chord(cv_cp)),
          f"  min second difference: exogenous {sec(cv_ex).min():+.4f}, coupled {sec(cv_cp).min():+.4f}"]
    X += ["", f"run time {time.time() - t0:.0f} s"]
    txt = "\n".join(X)
    print(txt)
    tag = os.environ.get("COAR_TAG", "")
    open(os.path.join(cc.OUT, f"07_portfolio{tag}.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.savez_compressed(os.path.join(cc.OUT, f"07_portfolio{tag}.npz"), b=W.b, tech=W.tech, u_cost=u_c,
                        **{f"Cb_f{f}": s["Cb"] for f, s in sols.items()},
                        **{f"u_f{f}": s["u"] for f, s in sols.items()}, cv_ex=cv_ex, cv_cp=cv_cp,
                        **{f"u_sca_{k.replace(' ', '_')}": v["u"] for k, v in res.items()})


if __name__ == "__main__":
    main()
