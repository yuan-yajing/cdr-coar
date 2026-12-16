"""39 - Pair-copula families for the tail dependence of annual natural disturbance: the plan's M2 asks for the t,
Clayton and Gumbel families to be compared by likelihood and an information criterion. Pilot, south-east Australia
and the Mediterranean.

The estimate is CDR script 130's pairwise composite likelihood (through 29_tail_dependence_region.py): ordinal
categories of the annual loss share (<0.1, 0.1-1, 1-5, >=5% of the canopy), margins shrunk towards the state
(pilot) or regional mean with 5 pseudo-years, 500 sampled pairs per distance bin (130's pairs, stored in 130's and
29's npz), the two-scale correlation rho(d) = a1 exp(-d/l1) + a2 exp(-d/l2) with 130's parameterization. Only the
bivariate copula of a pair changes. Every family is given the same correlation function on the scale of Kendall's
tau, tau(d) = (2/pi) arcsin rho(d), which is the t's and the Gaussian's own relation, so all families have the
same four dependence parameters:
  gauss        130's fit at nu = inf (polished)
  t            130's / 29's fit at the best nu of the grid (polished); nu chosen on 130's grid
  clayton      theta = 2 tau / (1 - tau); lower-tail dependence (joint absence of loss)
  gumbel       theta = 1 / (1 - tau); upper-tail dependence (joint loss)
  s-clayton    survival Clayton, C(u, v) = u + v - 1 + C_clayton(1 - u, 1 - v); upper-tail dependence
  s-gumbel     survival Gumbel; lower-tail dependence
A loss is the latent variable above the cell's threshold, so joint losses lie in the upper tail of the copula.
Criteria
  logCL        maximized composite log-likelihood (Nelder-Mead as 130, from 130's three starts and the t's fit,
               then restarts from the best point with tolerances 1e-4 in theta and 1e-3 in logCL until a
               restart gains less than 0.01, at most 8; the gain of the last restart is reported)
               History: in run 2 one restart at 130's tolerances was used; for the survival Gumbel of the
               Mediterranean it gained 0.27 and left a score component of 6.4, so check (4) failed; the
               repeated tight restarts were added after that run and all regions were rerun.
  CLAIC        -2 logCL + 2 tr(J H^-1) (Varin and Vidoni 2005): H the negative Hessian of logCL, J the sum over
               years of the outer products of the yearly scores (years independent, pairs within a year not);
               by central differences. The margins are plugged in, as in 130. The trace is taken on the
               directions of H with an eigenvalue above 1e-6 of the largest (a flat direction of the composite
               likelihood carries neither information nor penalty); the number kept is reported.
               History: in run 1 (pilot) H was not positive definite for five of the six families, its smallest
               eigenvalue being zero to the printed precision, so tr(J H^-1) was undefined and printed as nan;
               the restriction to the identified directions was added after that run.
  bootstrap    130's year bootstrap (B = 60, seeds 1000 + b; margins and counts recomputed on the resampled years,
               parameters held at the full-data fits): how often each family has the highest logCL
  joint loss   observed and fitted probability that both cells of a pair are in category >= 2 (>= 1% lost) and
               >= 3 (>= 5%), by distance class; tail-dependence coefficients at 16 km
Checks (they can fail): (1) logCL of the t and the Gaussian at the stored parameters equals the stored profile
(130's / 29's) to 1e-6 relative; (2) the bootstrap logCL of the t at the best nu and of the Gaussian equals the
stored bootstrap to 1e-6 relative, replicate by replicate; (3) each copula is a distribution function on the
category grid: every pair's probabilities are >= -1e-12 and sum to 1 within 1e-9 at the fitted parameters;
(4) the polished fits are at a maximum: no restart raises logCL by more than 0.5, and the largest score
component is below 1 (logCL units per unit of the transformed parameter).
Usage: python -E -P 39_copula_families.py pilot | se_australia | mediterranean | table
Output: out/39_copula_<region>.txt, .npz; out/39_copula_families.txt (table)
"""
import importlib.util as ilu
import os
import sys
import time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.stats import t as tdist

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = r"D:\download\CoaR\out"
AN = r"C:\Users\DELL\Desktop\MSD-data\analysis"


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


m29 = _load("m29", os.path.join(HERE, "29_tail_dependence_region.py"))
m130 = m29.m130
ARCH = ("clayton", "gumbel", "s-clayton", "s-gumbel")
FAMS = ("gauss", "t") + ARCH
STARTS = [np.array([0.0, 0.8, np.log(15.0), np.log(300.0)]), np.array([1.0, 0.0, np.log(30.0), np.log(800.0)]),
          np.array([-0.5, 1.5, np.log(8.0), np.log(150.0)])]          # 130 main()
NM = dict(maxiter=2000, xatol=2e-3, fatol=5e-2)                       # 130's tolerances, more iterations
POLISH = dict(maxiter=4000, xatol=1e-4, fatol=1e-3)                   # restarts from the best point
CLASSES = ((15, 50), (50, 150), (150, 500), (500, 1500))


def clayton(u, v, th):
    a = np.expm1(-th * np.log(u)) + np.expm1(-th * np.log(v))       # u^-th - 1 + v^-th - 1, stable as th -> 0
    return np.exp(-np.log1p(a) / th)


def gumbel(u, v, th):
    return np.exp(-((-np.log(u)) ** th + (-np.log(v)) ** th) ** (1 / th))


def tau_of(r):
    return np.clip(2 / np.pi * np.arcsin(r), 1e-6, 0.99)


def arch(fam, u, v, r):
    """Archimedean copula C(u, v) with Kendall's tau = (2/pi) arcsin r."""
    tau = tau_of(r)
    if fam == "clayton":
        return clayton(u, v, 2 * tau / (1 - tau))
    if fam == "gumbel":
        return gumbel(u, v, 1 / (1 - tau))
    if fam == "s-clayton":
        return u + v - 1 + clayton(1 - u, 1 - v, 2 * tau / (1 - tau))
    if fam == "s-gumbel":
        return u + v - 1 + gumbel(1 - u, 1 - v, 1 / (1 - tau))
    raise ValueError(fam)


class CLA(m130.CL):
    """130's composite likelihood with an Archimedean pair copula (same margins, counts, rho(d) and clipping)."""

    def __init__(self, fam, I, J, d, counts, q):
        super().__init__(np.inf, I, J, d, counts, q)
        self.fam = fam

    def raw(self, r):
        P = len(r)
        C = np.zeros((P, 5, 5))
        C[:, 4, 1:4] = self.uj
        C[:, 1:4, 4] = self.ui
        C[:, 4, 4] = 1.0
        for a in range(3):
            C[:, a + 1, 1:4] = arch(self.fam, self.ui[:, a][:, None], self.uj, r[:, None])
        return C[:, 1:, 1:] - C[:, :-1, 1:] - C[:, 1:, :-1] + C[:, :-1, :-1]

    def joint(self, r):
        return np.clip(self.raw(r), 1e-12, None)


def raw_elliptical(cl, r):
    """Unclipped category probabilities of 130's CL (t or Gaussian), for check (3)."""
    P = len(r)
    C = np.zeros((P, 5, 5))
    C[:, 4, 1:4] = cl.uj
    C[:, 1:4, 4] = cl.ui
    C[:, 4, 4] = 1.0
    for a in range(3):
        C[:, a + 1, 1:4] = m130.biv_cdf(cl.zi[:, a][:, None], cl.zj, r[:, None], cl.nu)
    return C[:, 1:, 1:] - C[:, :-1, 1:] - C[:, 1:, :-1] + C[:, :-1, :-1]


def make(fam, nu, I, J, d, counts, q):
    return m130.CL(nu if fam == "t" else np.inf, I, J, d, counts, q) if fam in ("gauss", "t") \
        else CLA(fam, I, J, d, counts, q)


def lam(fam, r, nu):
    """Upper and lower tail-dependence coefficients at correlation r."""
    tau = float(tau_of(np.asarray(r)))
    if fam == "t":
        v = 2 * tdist.cdf(-np.sqrt((nu + 1) * (1 - r) / (1 + r)), nu + 1)
        return v, v
    if fam == "gauss":
        return 0.0, 0.0
    if fam in ("gumbel", "s-gumbel"):
        v = 2 - 2 ** (1 - tau)                                           # 2 - 2^(1/theta), theta = 1/(1 - tau)
        return (v, 0.0) if fam == "gumbel" else (0.0, v)
    v = 2 ** (-(1 - tau) / (2 * tau))                                    # 2^(-1/theta), theta = 2 tau/(1 - tau)
    return (0.0, v) if fam == "clayton" else (v, 0.0)


def fit_family(args):
    """Nelder-Mead from each start, then tight restarts from the best point; returns (fam, logCL, theta, last restart gain)."""
    fam, nu, I, J, d, counts, q, starts = args
    os.environ["OMP_NUM_THREADS"] = "1"
    cl = make(fam, nu, I, J, d, counts, q)
    f = lambda th: -cl.value(th)
    best = None
    for s in starts:
        res = minimize(f, s, method="Nelder-Mead", options=NM)
        if best is None or res.fun < best.fun:
            best = res
    for _ in range(8):                                                  # polish until a restart gains < 0.01
        again = minimize(f, best.x, method="Nelder-Mead", options=POLISH)
        gain = best.fun - again.fun
        if again.fun < best.fun:
            best = again
        if gain < 0.01:
            break
    return fam, -best.fun, best.x, gain


def yearly(cl, th, ci, cj):
    """Composite log-likelihood of each year (T,) at theta; its sum is cl.value(theta)."""
    r, _ = m130.rho_of(th, cl.d)
    lp = np.log(cl.joint(np.clip(r, 0, 0.995)))
    return lp[np.arange(len(r))[None, :], ci, cj].sum(1)


def godambe_job(args):
    """Penalty tr(J H^-1) of CLAIC, the total score and the eigenvalues of H, by central differences."""
    fam, nu, I, J, d, counts, q, th, ci, cj, h = args
    os.environ["OMP_NUM_THREADS"] = "1"
    cl = make(fam, nu, I, J, d, counts, q)
    k = len(th)
    E = np.eye(k) * h
    f0 = yearly(cl, th, ci, cj)
    S, fp = np.empty((len(f0), k)), []
    for i in range(k):
        a, b = yearly(cl, th + E[i], ci, cj), yearly(cl, th - E[i], ci, cj)
        S[:, i] = (a - b) / (2 * h)
        fp.append((a.sum(), b.sum()))
    H = np.empty((k, k))
    for i in range(k):
        H[i, i] = -(fp[i][0] - 2 * f0.sum() + fp[i][1]) / h ** 2
        for j in range(i + 1, k):
            v = [yearly(cl, th + si * E[i] + sj * E[j], ci, cj).sum() for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
            H[i, j] = H[j, i] = -(v[0] - v[1] - v[2] + v[3]) / (4 * h ** 2)
    Jm = S.T @ S
    ev, V = np.linalg.eigh(H)
    keep = ev > 1e-6 * ev.max()
    pen = float(np.trace(Jm @ ((V[:, keep] / ev[keep]) @ V[:, keep].T)))
    return fam, pen, S.sum(0), ev, float(f0.sum()), int(keep.sum())


def boot_job(args):
    """130's boot_one for a list of (family, nu, theta): same resampled years (seed 1000 + b)."""
    b, cat, st, I, J, d, specs = args
    os.environ["OMP_NUM_THREADS"] = "1"
    rng = np.random.default_rng(1000 + b)
    yrs = rng.integers(0, cat.shape[0], cat.shape[0])
    q = m130.margins(cat, st, yrs)
    cnt = m130.pair_counts(cat, I, J, yrs)
    return [make(fam, nu, I, J, d, cnt, q).value(th) for fam, nu, th in specs]


def joint_exceed(fam, nu, cl, th, q, I, J, k):
    """Fitted P(cat_i >= k, cat_j >= k) per pair."""
    r, _ = m130.rho_of(th, cl.d)
    r = np.clip(r, 0, 0.995)
    ui, uj = 1 - q[k - 1, I], 1 - q[k - 1, J]
    if fam in ("gauss", "t"):
        quant = (lambda u: m130.norm.ppf(u)) if fam == "gauss" else (lambda u: tdist.ppf(u, nu))
        c = m130.biv_cdf(quant(ui), quant(uj), r, nu if fam == "t" else np.inf)
    else:
        c = arch(fam, ui, uj, r)
    return 1 - ui - uj + c


def stored(region):
    p = os.path.join(AN, "out", "wu", "tail_dependence_pilot.npz") if region == "pilot" \
        else os.path.join(OUT, f"29_tail_{region}.npz")
    return np.load(p), p


def run(region):
    t0 = time.time()
    z, zp = stored(region)
    lat, lon, cat, st = m29.region_data(region)
    I, J, d = z["I"], z["J"], z["d"]
    q = m130.margins(cat, st)
    counts = m130.pair_counts(cat, I, J)
    nus, prof, TH = z["nus"], z["logcl"], z["theta"]
    kb, kg = int(np.argmax(prof)), int(np.flatnonzero(~np.isfinite(nus))[0])
    nub = float(nus[kb])
    L = [__doc__.split("\n")[0], "", f"region {region}: {len(lat)} cells, {cat.shape[0]} years, {len(I)} pairs; "
         f"stored fits {zp}; best nu of the stored profile {nub:g}"]
    v1 = [m130.CL(nub, I, J, d, counts, q).value(TH[kb]), m130.CL(np.inf, I, J, d, counts, q).value(TH[kg])]
    rel1 = max(abs(v1[0] / prof[kb] - 1), abs(v1[1] / prof[kg] - 1))
    ok = {"1": rel1 < 1e-6}
    jobs = [("gauss", np.inf, I, J, d, counts, q, [TH[kg]]), ("t", nub, I, J, d, counts, q, [TH[kb]])] + \
           [(f, np.inf, I, J, d, counts, q, STARTS + [TH[kb]]) for f in ARCH]
    with Pool(len(jobs)) as pool:
        fits = {f[0]: f for f in pool.map(fit_family, jobs)}
    print(f"{region}: fits done {time.time() - t0:.0f} s", flush=True)
    nu_of = {f: (nub if f == "t" else np.inf) for f in FAMS}
    ci, cj = cat[:, I].astype(int), cat[:, J].astype(int)
    with Pool(len(FAMS)) as pool:
        G = {g[0]: g for g in pool.map(godambe_job, [(f, nu_of[f], I, J, d, counts, q, fits[f][2], ci, cj, 5e-3)
                                                     for f in FAMS])}
    print(f"{region}: Godambe done {time.time() - t0:.0f} s", flush=True)
    specs = [(f, nu_of[f], fits[f][2]) for f in FAMS] + [("t", nub, TH[kb]), ("gauss", np.inf, TH[kg])]
    with Pool(10) as pool:
        boot = np.array(pool.map(boot_job, [(b, cat, st, I, J, d, specs) for b in range(m130.NBOOT)]))
    print(f"{region}: bootstrap done {time.time() - t0:.0f} s", flush=True)
    rel2 = max(np.abs(boot[:, -2] / z["boot"][:, kb] - 1).max(), np.abs(boot[:, -1] / z["boot"][:, kg] - 1).max())
    ok["2"] = rel2 < 1e-6
    wins = np.bincount(np.argmax(boot[:, :len(FAMS)], 1), minlength=len(FAMS))
    worst3 = 0.0
    for f in FAMS:
        cl = make(f, nu_of[f], I, J, d, counts, q)
        r = np.clip(m130.rho_of(fits[f][2], d)[0], 0, 0.995)
        p = raw_elliptical(cl, r) if f in ("gauss", "t") else cl.raw(r)
        worst3 = max(worst3, -p.min(), np.abs(p.sum((1, 2)) - 1).max())
    ok["3"] = worst3 < 1e-9
    gain = max(fits[f][3] for f in FAMS)
    score = max(np.abs(G[f][2]).max() for f in FAMS)
    ysum = max(abs(G[f][4] / fits[f][1] - 1) for f in FAMS)
    ok["4"] = gain < 0.5 and score < 1.0 and ysum < 1e-9
    ll = np.array([fits[f][1] for f in FAMS])
    pen = np.array([G[f][1] for f in FAMS])
    claic = -2 * ll + 2 * pen
    it = FAMS.index("t")
    L += ["", f"  {'family':10s} {'logCL':>11s} {'vs t':>8s} {'tr(JH^-1)':>9s} {'CLAIC':>11s} {'vs t':>8s} "
          f"{'boot wins':>9s} {'rho16':>6s} {'lamU16':>7s} {'lamL16':>7s} {'rho100':>7s} {'rho500':>7s} "
          f"{'restart':>7s} {'|score|':>7s} {'eig H min/max':>13s} {'kept':>4s}"]
    for i, f in enumerate(FAMS):
        r3, _ = m130.rho_of(fits[f][2], np.array([16.0, 100.0, 500.0]))
        lu, lo = lam(f, float(np.clip(r3[0], 0, 0.995)), nu_of[f])
        L.append(f"  {f + (f' {nub:g}' if f == 't' else ''):10s} {ll[i]:11.1f} {ll[i] - ll[it]:+8.1f} {pen[i]:9.1f} "
                 f"{claic[i]:11.1f} {claic[i] - claic[it]:+8.1f} {wins[i]:9d} {r3[0]:6.3f} {lu:7.3f} {lo:7.3f} "
                 f"{r3[1]:7.3f} {r3[2]:7.3f} {fits[f][3]:7.2f} {np.abs(G[f][2]).max():7.3f} {G[f][3].min() / G[f][3].max():13.1e} {G[f][5]:4d}")
    db = boot[:, :len(FAMS)] - boot[:, [it]]
    L += ["", "  year bootstrap of logCL minus the t's (parameters at the full-data fits, B = "
          f"{m130.NBOOT}), 5-95%: " + "; ".join(f"{f} [{np.quantile(db[:, i], .05):+.1f}, {np.quantile(db[:, i], .95):+.1f}]"
                                                 for i, f in enumerate(FAMS) if f != "t")]
    obs, fit = {}, {}
    cls = [(lo_, hi_, (d >= lo_) & (d < hi_)) for lo_, hi_ in CLASSES]
    for k in (2, 3):
        e = ((ci >= k) & (cj >= k)).mean(0)
        obs[k] = np.array([e[m].mean() for _, _, m in cls])
        L += ["", f"  P(both cells of a pair in category >= {k}, i.e. >= {100 * m130.TH[k - 1]:g}% lost), per 1,000 "
              "pair-years, by distance class (km); observed, then fitted / observed"]
        L.append(f"  {'class':>10s} {'pairs':>6s} {'observed':>9s} " + " ".join(f"{f:>9s}" for f in FAMS))
        fit[k] = np.empty((len(FAMS), len(cls)))
        for i, f in enumerate(FAMS):
            cl = make(f, nu_of[f], I, J, d, counts, q)
            p = joint_exceed(f, nu_of[f], cl, fits[f][2], q, I, J, k)
            fit[k][i] = [p[m].mean() for _, _, m in cls]
        for j, (lo_, hi_, m) in enumerate(cls):
            L.append(f"  {f'{lo_}-{hi_}':>10s} {int(m.sum()):6d} {1000 * obs[k][j]:9.2f} "
                     + " ".join(f"{fit[k][i, j] / obs[k][j]:9.2f}" for i in range(len(FAMS))))
    L += ["", "Checks",
          f"  (1) logCL of the t (nu {nub:g}) and the Gaussian at the stored parameters vs the stored profile: max "
          f"relative difference {rel1:.1e}: {'PASS' if ok['1'] else 'FAIL'}",
          f"  (2) bootstrap logCL of the same two vs the stored bootstrap, {m130.NBOOT} replicates: max relative "
          f"difference {rel2:.1e}: {'PASS' if ok['2'] else 'FAIL'}",
          f"  (3) category probabilities at the fitted parameters: worst negative mass or sum error {worst3:.1e}: "
          f"{'PASS' if ok['3'] else 'FAIL'}",
          f"  (4) restart gain at most {gain:.2f} (< 0.5), largest score component {score:.3f} (< 1), yearly sum = "
          f"logCL to {ysum:.1e}: {'PASS' if ok['4'] else 'FAIL'}",
          "all checks PASS" if all(ok.values()) else "CHECKS FAILED", f"run time {time.time() - t0:.0f} s"]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, f"39_copula_{region}.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.savez(os.path.join(OUT, f"39_copula_{region}.npz"), fams=np.array(FAMS), nu_t=nub, logcl=ll, pen=pen,
             claic=claic, theta=np.array([fits[f][2] for f in FAMS]), boot=boot, wins=wins,
             eigH=np.array([G[f][3] for f in FAMS]), kept=np.array([G[f][5] for f in FAMS]),
             obs2=obs[2], fit2=fit[2], obs3=obs[3], fit3=fit[3], classes=np.array(CLASSES), ok=all(ok.values()))
    return all(ok.values())


def table():
    """Summary over the three regions: CLAIC and logCL against the t, bootstrap wins, joint-loss calibration."""
    L = [__doc__.split("\n")[0], "", "CLAIC (lower is better) and logCL relative to the t, year-bootstrap wins of "
         "60, fitted / observed probability that both cells of a pair lose >= 5% (15-50 km and 150-500 km)", ""]
    for region in ("pilot", "se_australia", "mediterranean"):
        z = np.load(os.path.join(OUT, f"39_copula_{region}.npz"))
        if not bool(z["ok"]):
            raise RuntimeError(f"39 {region}: checks failed")
        fams = list(z["fams"])
        it = fams.index("t")
        L.append(f"  {region} (t: nu {float(z['nu_t']):g})")
        for i, f in enumerate(fams):
            L.append(f"    {f:10s} dCLAIC {z['claic'][i] - z['claic'][it]:+9.1f}  dlogCL {z['logcl'][i] - z['logcl'][it]:+8.1f}"
                     f"  wins {int(z['wins'][i]):2d}  joint>=5% fit/obs {z['fit3'][i, 0] / z['obs3'][0]:5.2f} (15-50 km) "
                     f"{z['fit3'][i, 2] / z['obs3'][2]:5.2f} (150-500 km)")
        L.append("")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "39_copula_families.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    arg = sys.argv[1]
    if arg == "table":
        table()
    else:
        assert arg in ("pilot", "se_australia", "mediterranean")
        sys.exit(0 if run(arg) else 1)
