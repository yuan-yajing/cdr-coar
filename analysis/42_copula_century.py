"""42 - The copula families of 39 in the century simulation. 39 compares the t, Gaussian, Clayton, Gumbel
and survival Clayton and Gumbel copulas by composite likelihood; here each is run through the article's century
engine (30b's engine as 34_common.engine_many: year-by-year copula draws, shared climate multipliers, first event
stand-replacing, K = 4000, seed 131) for the pilot, south-east Australia and the Mediterranean.
Why a hierarchy. 39 fits each family as a bivariate copula whose Kendall's tau falls with distance. For the t and
the Gaussian that pairwise model is the bivariate margin of one joint distribution over all cells, the elliptical
copula with correlation matrix rho(d_ij), which the engine samples. For the Clayton and Gumbel families and their
survival forms no joint distribution over ~1,800 cells is known whose bivariate margins are these copulas with a tau
that varies continuously with distance, so the pairwise fit cannot be sampled as it stands. The joint distribution
used instead is the nested (hierarchical) Archimedean copula (Joe 1997; McNeil 2008; Hofert 2011) on a fixed
hierarchy of grid blocks: level k groups the 1/6-deg cells into blocks of 2^k x 2^k cells, block (row >> k,
col >> k) with rows and columns counted from the region's southernmost row and westernmost column, k = 1..R, and
level R is the first that holds every cell. Each pair of cells then has exactly the family's bivariate copula, with
the parameter of the smallest block that contains both; nesting needs tau_1 >= tau_2 >= ... >= tau_R. The R level
parameters are fitted by 39's pairwise composite likelihood on 39's pairs, categories and margins.
Controls on the same hierarchy: the t copula (the region's nu, as in the article) and the Gaussian copula with a
block-constant correlation rho_k (rho_1 >= ... >= rho_R, the correlation of independent block factors, so positive
semi-definite), fitted the same way. Structure effect = t-block minus t (the article's copula); family effect =
family minus t-block (same hierarchy, same fitting). The Gaussian is also run with its distance correlation (39's
polished fit), so its family effect is measured both ways, which tests the decomposition.
Sampling (Marshall-Olkin, nested): root frailty V_R, then each block's frailty given its parent's, then for cell i
in level-1 block b, U_i = psi_1(E_i / V_1b), E_i ~ Exp(1); the engine uses -log U_i (or -log(1 - U_i) for a survival
family), Exp(1) in every cell, and a cell has an event when it is below mult x dH as in engine_many.
  Gumbel    psi(t) = exp(-t^(1/theta)), theta = 1/(1 - tau); V_R positive stable with Laplace transform
            exp(-t^(1/theta_R)); child V = V_parent^(1/a) S_a, a = theta_parent/theta_child, S_a positive stable
            (Kanter 1975); -log U = (E / V_1)^(1/theta_1)
  Clayton   psi(t) = (1 + t)^(-1/theta), theta = 2 tau/(1 - tau); V_R ~ Gamma(1/theta_R, 1); child V exponentially
            tilted stable with Laplace transform exp(-V_parent((1 + s)^a - 1)), a = theta_parent/theta_child,
            sampled exactly as the sum of m = ceil(V_parent) pieces, each a stable variate accepted with
            probability exp(-S) (Hofert 2011); a level with theta < 0.004 (tau < 0.002) is sampled as independence
            and its children as roots; -log U = log(1 + E/V_1)/theta_1
  t, Gauss  Z_i = sum_k sqrt(rho_k - rho_(k+1)) F_k,b(i) + sqrt(1 - rho_1) e_i (rho_(R+1) = 0), divided by
            sqrt(chi2_nu / nu) for the t; -log of the t or normal distribution function
Checks (they can fail): (1) the Kanter and tilted stable variates have their Laplace transforms (|z| < 4 at 9 and 6
points); (2) on a 16 x 16 test grid with 4 levels and 60,000 draws every sampler has Exp(1) margins at two cells
(Kolmogorov distance < 1.95/sqrt(n) = 0.008) and its pair copula at each level equals the analytic one at
u = v = 0.2, 0.5, 0.9 (|z| < 4, 12 tests per family); (3) the article's t copula through this engine gives 30b's stored losses exactly for every case;
(4) the engine's cells are the cells of 39's fits; (5) the block fits are at a maximum (last restart gains < 0.01,
largest score component < 1, as 39).
Usage: python -E -P 42_copula_century.py check | fit <region> | run <region> [copula,copula,...] | table
Output: out/42_check.txt, out/42_fit_<region>.txt/.npz, out/42_run_<region>_<copula>.npz, out/42_copula_century.txt
"""
import importlib.util
import os
import sys
import time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.special import expit, logit, log_ndtr, stdtr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = r"D:\download\CoaR\out"


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


m34 = load("m34", os.path.join(HERE, "34_common.py"))
m39 = load("m39", os.path.join(HERE, "39_copula_families.py"))
m29, m130, cc = m39.m29, m39.m130, m34.cc
REGIONS = ("pilot", "se_australia", "mediterranean")
ARCH = m39.ARCH
ELL = ("t-block", "gauss-block")
BLOCK = ELL + ARCH
RUNS = ("t", "gauss") + BLOCK                     # t = the article's copula (stored fit), gauss = 39's distance fit
K, SEED, NB, SEED_B = 4000, 131, 400, 4242
CLAY_MIN = 0.004
CAP = {"ell": 0.995, "arch": 0.99}
NM, POLISH = m39.NM, m39.POLISH


def grid(lat, lon):
    """Row and column of each 1/6-deg cell from the southernmost row and westernmost column."""
    r, c = (lat - lat.min()) * 6, (lon - lon.min()) * 6
    assert np.abs(r - np.rint(r)).max() < 1e-6 and np.abs(c - np.rint(c)).max() < 1e-6
    return np.rint(r).astype(int), np.rint(c).astype(int)


def hierarchy(r, c):
    """Block index of every cell at levels k = 1..R (blocks of 2^k x 2^k cells); level R holds every cell."""
    R = 1
    while (r >> R).max() > 0 or (c >> R).max() > 0:
        R += 1
    return [np.unique((r >> k) * 1_000_000 + (c >> k), return_inverse=True)[1] for k in range(1, R + 1)]


def pair_level(ids, I, J):
    """Level (1..R) of the smallest block that holds both cells of each pair."""
    lev = np.full(len(I), len(ids))
    for k in range(len(ids), 0, -1):
        lev[ids[k - 1][I] == ids[k - 1][J]] = k
    return lev


def values(x, cap):
    """Unconstrained x (R,) -> v_1 >= ... >= v_R in (0, cap)."""
    v = np.empty(len(x))
    v[-1] = cap * expit(x[-1])
    for k in range(len(x) - 2, -1, -1):
        v[k] = v[k + 1] + (cap - v[k + 1]) * expit(x[k])
    return v


def unvalues(v, cap):
    x = np.empty(len(v))
    x[-1] = logit(v[-1] / cap)
    for k in range(len(v) - 2, -1, -1):
        x[k] = logit((v[k] - v[k + 1]) / (cap - v[k + 1]))
    return x


def kanter(rng, a, size):
    """Positive stable S with E exp(-t S) = exp(-t^a), 0 < a <= 1 (Kanter 1975)."""
    if a >= 1 - 1e-12:
        return np.ones(size)
    U, W = rng.uniform(0, np.pi, size), rng.exponential(1.0, size)
    return np.sin(a * U) / np.sin(U) ** (1 / a) * (np.sin((1 - a) * U) / W) ** ((1 - a) / a)


def tilted(rng, v, a):
    """X with E exp(-s X) = exp(-v((1 + s)^a - 1)) for each v > 0 (array): the sum of m = ceil(v) pieces with
    parameter v/m, each a stable (v/m)^(1/a) S_a accepted with probability exp(-.), Hofert (2011)."""
    v = np.asarray(v, float)
    if a >= 1 - 1e-12:
        return v.copy()
    shape, v = v.shape, v.ravel()
    m = np.maximum(np.ceil(v), 1).astype(np.int64)
    own = np.repeat(np.arange(v.size), m)
    sc = (v / m)[own] ** (1 / a)
    x, todo = np.empty(own.size), np.arange(own.size)
    while todo.size:
        s = sc[todo] * kanter(rng, a, todo.size)
        ok = rng.uniform(size=todo.size) < np.exp(-s)
        x[todo[ok]] = s[ok]
        todo = todo[~ok]
    return np.bincount(own, weights=x, minlength=v.size).reshape(shape)


class NestedArch:
    """Nested Clayton or Gumbel copula (or survival form) on the block hierarchy; tau (R,) by level, decreasing."""

    def __init__(self, fam, tau, ids):
        self.fam, self.base, self.surv = fam, fam.replace("s-", ""), fam.startswith("s-")
        tau = np.asarray(tau, float)
        self.th = 1 / (1 - tau) if self.base == "gumbel" else 2 * tau / (1 - tau)
        self.ids, self.R, self.M = ids, len(ids), len(ids[0])
        self.nb = [int(i.max()) + 1 for i in ids]
        self.par = []                                       # parent block (level k + 1) of each block of level k
        for k in range(self.R - 1):
            p = np.zeros(self.nb[k], int)
            p[ids[k]] = ids[k + 1]
            self.par.append(p)
        if self.base == "clayton":
            ok = np.flatnonzero(self.th >= CLAY_MIN)
            self.top = int(ok.max()) if ok.size else -1         # highest dependent level (0-based); above: independent
        if self.base == "gumbel":
            assert np.all(np.diff(self.th) <= 1e-12)
        else:
            assert np.all(np.diff(self.th) <= 1e-12) or self.top < 0

    def frailty(self, rng, Kc):
        th, V = self.th, [None] * self.R
        if self.base == "gumbel":
            V[-1] = kanter(rng, 1 / th[-1], (Kc, 1))
            for k in range(self.R - 2, -1, -1):
                a = th[k + 1] / th[k]
                V[k] = V[k + 1][:, self.par[k]] ** (1 / a) * kanter(rng, a, (Kc, self.nb[k]))
            return V[0]
        if self.top < 0:
            return None
        V[self.top] = rng.gamma(1 / th[self.top], 1.0, (Kc, self.nb[self.top]))
        for k in range(self.top - 1, -1, -1):
            V[k] = tilted(rng, V[k + 1][:, self.par[k]], th[k + 1] / th[k])
        return V[0]

    def __call__(self, rng, Kc):
        """-log U (or -log(1 - U) for a survival family), (Kc, M)."""
        V1 = self.frailty(rng, Kc)
        E = rng.exponential(1.0, (Kc, self.M))
        if V1 is None:
            L = E
        elif self.base == "gumbel":
            L = (E / V1[:, self.ids[0]]) ** (1 / self.th[0])
        else:
            L = np.log1p(E / V1[:, self.ids[0]]) / self.th[0]
        return -np.log(-np.expm1(-L)) if self.surv else L


class BlockEll:
    """t (nu finite) or Gaussian copula with the block-constant correlation rho (R,) by level, decreasing."""

    def __init__(self, rho, ids, nu):
        rho = np.asarray(rho, float)
        assert np.all(np.diff(rho) <= 1e-12) and rho[-1] >= 0
        self.w = np.sqrt(rho - np.append(rho[1:], 0.0))
        self.e = np.sqrt(1 - rho[0])
        self.ids, self.nu, self.M = ids, nu, len(ids[0])
        self.nb = [int(i.max()) + 1 for i in ids]

    def __call__(self, rng, Kc):
        Z = self.e * rng.standard_normal((Kc, self.M))
        for k, ix in enumerate(self.ids):
            Z += self.w[k] * rng.standard_normal((Kc, self.nb[k]))[:, ix]
        if np.isfinite(self.nu):
            return -np.log(stdtr(self.nu, Z / np.sqrt(rng.chisquare(self.nu, Kc) / self.nu)[:, None]))
        return -log_ndtr(Z)


def dist_sampler(Lc, nu):
    """The article's draw (34_common.engine_many, same generator calls) or its Gaussian form."""
    M = Lc.shape[0]
    if np.isfinite(nu):
        return lambda rng, Kc: -np.log(stdtr(nu, (Lc @ rng.standard_normal((M, Kc))).T
                                             / np.sqrt(rng.chisquare(nu, Kc) / nu)[:, None]))
    return lambda rng, Kc: -log_ndtr((Lc @ rng.standard_normal((M, Kc))).T)


def engine(I, cases, draw, Kc=K, seed=SEED):
    """34_common.engine_many (exact test) with the copula draw as an argument; returns losses, P(rev), T."""
    m90, dl, binf = I["m90"], I["dl"], I["binf"]
    H, M = len(dl), len(I["lat"])
    dH = []
    for rf, ro, a, b in cases:
        Hf, Ho = m90.path(rf, a, b)[0], m90.path(ro, I["on"], I["of"])[0]
        dH.append([np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0) for Hc in (Hf, Ho)])
    rng = np.random.default_rng(seed)
    mult = [np.exp(s * rng.standard_normal(Kc) - s * s / 2) for s in I["sig"]]
    T = [np.full((Kc, M), H, np.uint8) for _ in cases]
    for t in range(H):
        for j in (0, 1):
            E = draw(rng, Kc)
            mj = mult[j][:, None]
            for c in range(len(cases)):
                np.putmask(T[c], (E < mj * dH[c][j][t][None, :]) & (T[c] == H), t)
    out = [(np.where(Tc < H, dl[np.minimum(Tc, H - 1)], 0).mean(1) / binf, float((Tc < H).mean())) for Tc in T]
    return out, T


def setup(region):
    """39's data for a region: cells, categories, margins, stored pairs and counts, the hierarchy, 39's fits."""
    lat, lon, cat, st = m29.region_data(region)
    z, _ = m39.stored(region)
    I, J, d = z["I"], z["J"], z["d"]
    f39 = np.load(os.path.join(OUT, f"39_copula_{region}.npz"))
    if not bool(f39["ok"]):
        raise RuntimeError(f"39 {region}: checks failed")
    ids = hierarchy(*grid(lat, lon))
    return dict(lat=lat, lon=lon, I=I, J=J, d=d, q=m130.margins(cat, st), counts=m130.pair_counts(cat, I, J),
                ids=ids, lev=pair_level(ids, I, J), f39=f39, nu=float(f39["nu_t"]))


def base_of(fam):
    return {"t-block": "t", "gauss-block": "gauss"}.get(fam, fam)


def block_r(fam, x, lev):
    """Correlation argument of 39's pair copula for each pair: rho_k, or r = sin(pi tau_k / 2) (tau = (2/pi) asin r)."""
    if fam in ELL:
        return values(x, CAP["ell"])[lev - 1]
    return np.sin(np.pi / 2 * values(x, CAP["arch"])[lev - 1])


def cl_value(cl, fam, x, lev):
    return float((cl.counts * np.log(cl.joint(np.clip(block_r(fam, x, lev), 0, 0.995)))).sum())


def fit_job(args):
    """Block fit of one family: start at the level means of 39's distance fit of the same family, L-BFGS-B, then
    39's Nelder-Mead and tight restarts until a restart gains < 0.01 (at most 8); score by central differences."""
    region, fam = args
    os.environ["OMP_NUM_THREADS"] = "1"
    S = setup(region)
    b = base_of(fam)
    cl = m39.make(b, S["nu"] if b == "t" else np.inf, S["I"], S["J"], S["d"], S["counts"], S["q"])
    f39 = S["f39"]
    rd = np.clip(m130.rho_of(f39["theta"][list(f39["fams"]).index(b)], S["d"])[0], 0, 0.995)
    v_d = rd if fam in ELL else m39.tau_of(rd)
    R, lev = len(S["ids"]), S["lev"]
    npair = np.bincount(lev, minlength=R + 1)[1:]
    v0 = np.array([v_d[lev == k].mean() if npair[k - 1] else np.nan for k in range(1, R + 1)])
    for k in range(R - 1, -1, -1):                      # empty levels take the level above; then enforce order
        if not np.isfinite(v0[k]):
            v0[k] = v0[k + 1] if k + 1 < R else 1e-3
    v0[-1] = max(v0[-1], 1e-3)
    for k in range(R - 2, -1, -1):
        v0[k] = max(v0[k], v0[k + 1] + 1e-4)
    cap = CAP["ell" if fam in ELL else "arch"]
    f = lambda x: -cl_value(cl, fam, x, lev)
    x0 = unvalues(np.minimum(v0, cap - 1e-3), cap)
    best = minimize(f, x0, method="L-BFGS-B")
    res = minimize(f, best.x, method="Nelder-Mead", options=dict(NM, maxiter=4000))
    if res.fun < best.fun:
        best = res
    for n_rest in range(1, 9):
        again = minimize(f, best.x, method="Nelder-Mead", options=dict(POLISH, maxiter=6000))
        gain = best.fun - again.fun
        if again.fun < best.fun:
            best = again
        if gain < 0.01:
            break
    h, x = 5e-3, best.x
    score = np.array([(f(x - h * e) - f(x + h * e)) / (2 * h) for e in np.eye(R)])
    return dict(region=region, fam=fam, x=x, v=values(x, cap), logcl=-best.fun, gain=gain, restarts=n_rest,
                score=score, npair=npair, v0=v0, logcl0=-f(x0))


def check_stable():
    """(1) Laplace transforms of the Kanter and the tilted stable variates (200,000 draws each)."""
    rng, n, zs = np.random.default_rng(42001), 200_000, []
    for a in (0.3, 0.6, 0.9):
        S = kanter(rng, a, n)
        for t in (0.5, 1.0, 2.0):
            e = np.exp(-t * S)
            zs.append((e.mean() - np.exp(-t ** a)) / (e.std() / np.sqrt(n)))
    for v, a in ((0.7, 0.4), (5.3, 0.7)):
        X = tilted(rng, np.full(n, v), a)
        for s in (0.5, 1.0, 2.0):
            e = np.exp(-s * X)
            zs.append((e.mean() - np.exp(-v * ((1 + s) ** a - 1))) / (e.std() / np.sqrt(n)))
    zs = np.abs(zs)
    return zs.max() < 4, f"(1) Laplace transforms of the stable variates, 15 points: largest |z| {zs.max():.2f} (< 4)"


def check_samplers():
    """(2) Margins and pair copulas of every block sampler on a 16 x 16 grid with 4 levels."""
    r, c = np.divmod(np.arange(256), 16)
    ids = hierarchy(r, c)
    part = np.array([1, 2, 4, 8])                        # cell (0, 2^(k-1)) shares first the level-k block with cell 0
    assert len(ids) == 4 and np.array_equal(pair_level(ids, np.zeros(4, int), part), [1, 2, 3, 4])
    tau, rho, nu, n = np.array([0.6, 0.4, 0.25, 0.1]), np.array([0.8, 0.6, 0.4, 0.2]), 3.0, 60_000
    rng, lines, ok = np.random.default_rng(42002), [], True
    for fam in BLOCK:
        nf = nu if fam == "t-block" else np.inf
        draw = BlockEll(rho, ids, nf) if fam in ELL else NestedArch(fam, tau, ids)
        L = draw(rng, n)
        ks = 0.0
        for i in (0, 255):
            x = np.sort(L[:, i])
            F = -np.expm1(-x)
            ks = max(ks, np.max(np.maximum(np.arange(1, n + 1) / n - F, F - np.arange(n) / n)))
        U, zmax = np.exp(-L), 0.0
        for k, j in enumerate(part):
            for u in (0.2, 0.5, 0.9):
                emp = np.mean((U[:, 0] <= u) & (U[:, j] <= u))
                if fam in ELL:
                    qf = m130.norm.ppf if not np.isfinite(nf) else (lambda p: m39.tdist.ppf(p, nf))
                    tr = float(m130.biv_cdf(qf(u), qf(u), rho[k], nf))
                else:
                    tr = float(m39.arch(fam, np.float64(u), np.float64(u), np.sin(np.pi / 2 * tau[k])))
                zmax = max(zmax, abs(emp - tr) / np.sqrt(tr * (1 - tr) / n))
        good = ks < 1.95 / np.sqrt(n) and zmax < 4
        ok &= good
        lines.append(f"      {fam:12s} Kolmogorov distance {ks:.4f} (< {1.95 / np.sqrt(n):.4f}), pair copula largest "
                     f"|z| {zmax:.2f} (< 4): {'PASS' if good else 'FAIL'}")
    return ok, "(2) block samplers on a 16 x 16 grid, 4 levels, 60,000 draws:\n" + "\n".join(lines)


def check():
    t0 = time.time()
    a, s1 = check_stable()
    b, s2 = check_samplers()
    txt = "\n".join([__doc__.split("\n")[0], "", s1 + f": {'PASS' if a else 'FAIL'}", s2,
                     "all checks PASS" if a and b else "CHECKS FAILED", f"run time {time.time() - t0:.0f} s"])
    print(txt)
    open(os.path.join(OUT, "42_check.txt"), "w", encoding="utf-8").write(txt + "\n")
    return a and b


def fit(region):
    t0 = time.time()
    with Pool(len(BLOCK)) as pool:
        res = {r["fam"]: r for r in pool.map(fit_job, [(region, f) for f in BLOCK])}
    S = setup(region)
    f39 = S["f39"]
    fams39 = list(f39["fams"])
    npair = res[BLOCK[0]]["npair"]
    L = [__doc__.split("\n")[0], "", f"region {region}: {len(S['lat'])} cells, hierarchy of {len(S['ids'])} levels "
         f"(blocks of 2^k x 2^k cells), {len(S['I'])} pairs of 39; pairs by level: "
         + ", ".join(f"{k + 1}: {n}" for k, n in enumerate(npair)), "",
         f"  {'family':12s} {'logCL':>11s} {'vs 39 dist':>10s} {'start':>11s} {'restarts':>8s} {'last gain':>9s} "
         f"{'|score|':>7s}  level values (rho for t and Gauss, tau otherwise), level 1 first"]
    gain = max(r["gain"] for r in res.values())
    score = max(np.abs(r["score"]).max() for r in res.values())
    for fam in BLOCK:
        r = res[fam]
        ld = float(f39["logcl"][fams39.index(base_of(fam))])
        L.append(f"  {fam:12s} {r['logcl']:11.1f} {r['logcl'] - ld:+10.1f} {r['logcl0']:11.1f} {r['restarts']:8d} "
                 f"{r['gain']:9.4f} {np.abs(r['score']).max():7.3f}  " + " ".join(f"{v:.3f}" for v in r["v"]))
    it = BLOCK.index("t-block")
    ll = np.array([res[f]["logcl"] for f in BLOCK])
    L += ["", "  logCL of the block fits relative to the t-block: " + ", ".join(
        f"{f} {ll[i] - ll[it]:+.1f}" for i, f in enumerate(BLOCK) if f != "t-block"),
          "  (39's distance fits, relative to the t: " + ", ".join(
        f"{f} {f39['logcl'][i] - f39['logcl'][fams39.index('t')]:+.1f}" for i, f in enumerate(fams39) if f != "t") + ")"]
    ok = gain < 0.01 and score < 1.0
    L += ["", f"check (5) block fits at a maximum: last restart gain at most {gain:.4f} (< 0.01), largest score "
          f"component {score:.3f} (< 1): {'PASS' if ok else 'FAIL'}", f"run time {time.time() - t0:.0f} s"]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, f"42_fit_{region}.txt"), "w", encoding="utf-8").write(txt + "\n")
    np.savez(os.path.join(OUT, f"42_fit_{region}.npz"), fams=np.array(BLOCK), npair=npair, ok=ok,
             **{f"{k}|{f}": res[f][k] for f in BLOCK for k in ("v", "x", "logcl", "gain", "score", "v0")})
    return ok


def cases_of(I, z30):
    """38's afforestation cases: process and lag interannual, the pilot with and without the LANDFIRE floor."""
    region = I["region"]
    mn, mf = z30[f"mult|{region}|lag_interannual"]
    cases, labs = [], []
    for bn in ([m34.FLOOR, "no floor"] if region == "pilot" else ["no floor"]):
        cases += [(I["base"][bn], I["base_o"], I["fn"], I["ff"]), (I["base"][bn], I["base_o"], mn, mf)]
        labs += [(bn, "-", "process"), (bn, "lag", "interannual")]
    return cases, labs


def run(region, names):
    """Run the copulas `names` (a subset of RUNS) for a region; one npz per copula."""
    t0 = time.time()
    I = m34.inputs(region)
    z30 = np.load(os.path.join(OUT, "30b_century_region.npz"))
    S = setup(region)
    F = np.load(os.path.join(OUT, f"42_fit_{region}.npz"))
    if not bool(F["ok"]):
        raise RuntimeError(f"42 fit {region}: check (5) failed")
    M = len(I["lat"])
    ok4 = M == len(S["lat"]) and np.allclose(I["lat"], S["lat"]) and np.allclose(I["lon"], S["lon"]) \
        and float(I["nu"]) == S["nu"]
    if not ok4:
        raise RuntimeError(f"42 {region}: the engine's cells or nu differ from 39's")
    D = I["m90"].m88.gc_dist(I["lat"], I["lon"])
    chol = lambda par: np.linalg.cholesky(I["m131"].corr_matrix(D, par) + 1e-9 * np.eye(M))
    f39 = S["f39"]
    gpar = dict(zip(("a1", "l1", "a2", "l2"),
                    m130.rho_of(f39["theta"][list(f39["fams"]).index("gauss")], np.array([1.0]))[1]))
    draws = {"t": dist_sampler(chol(I["par"]), I["nu"]), "gauss": dist_sampler(chol(gpar), np.inf)}
    for fam in BLOCK:
        v = F[f"v|{fam}"]
        draws[fam] = BlockEll(v, S["ids"], I["nu"] if fam == "t-block" else np.inf) if fam in ELL \
            else NestedArch(fam, v, S["ids"])
    cases, labs = cases_of(I, z30)
    res, L = {}, [f"42 run {region}: {M} cells, {len(cases)} cases, K = {K}, seed {SEED}"]
    for name in names:
        res[name], _ = engine(I, cases, draws[name])
        L.append(f"  {name:12s} done {time.time() - t0:.0f} s; P(rev) " + ", ".join(f"{p:.3f}" for _, p in res[name]))
        print(L[-1], flush=True)
    ok3 = True
    if "t" in names:
        e3 = max(float(np.max(np.abs(res["t"][c][0] - z30[f"Lc|{region}|{bn}|{cv}|{nm}"])))
                 for c, (bn, cv, nm) in enumerate(labs))
        ok3 = e3 == 0.0
        L.append(f"check (3) the article's t copula through this engine equals 30b's stored losses, {len(cases)} "
                 f"cases: max |difference| {e3:.1e}: {'PASS' if ok3 else 'FAIL'}")
    L += ["check (4) the engine's cells and nu are those of 39's fits: PASS", f"run time {time.time() - t0:.0f} s"]
    print("\n".join(L[-3:] if "t" in names else L[-2:]))
    open(os.path.join(OUT, f"42_run_{region}_{'+'.join(names)}.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    for n in names:
        np.savez(os.path.join(OUT, f"42_run_{region}_{n}.npz"), labs=np.array(["|".join(x) for x in labs]),
                 ok=ok3 if n == "t" else True, **{f"L|{c}": res[n][c][0] for c in range(len(cases))},
                 **{f"P|{c}": res[n][c][1] for c in range(len(cases))})
    return ok3


def boot_rel(a, b, f, rng):
    """f(a)/f(b) - 1 in %, with the standard error from a paired bootstrap over realizations (shared multipliers)."""
    n = len(a)
    ix = rng.integers(0, n, (NB, n))
    d = np.array([f(a[i]) / f(b[i]) - 1 for i in ix])
    return 100 * (f(a) / f(b) - 1), 100 * d.std()


def table():
    coar = lambda x: float(np.quantile(x, cc.BETA))
    rng = np.random.default_rng(SEED_B)
    L = [__doc__.split("\n")[0], "", "100-yr afforestation CoaR95 and CoES95 (% of the contracted cooling) by copula; "
         "changes in % of the reference with paired-bootstrap standard errors (400 resamples of the realizations)", ""]
    for region in REGIONS:
        Z = {n: np.load(os.path.join(OUT, f"42_run_{region}_{n}.npz")) for n in RUNS}
        F = np.load(os.path.join(OUT, f"42_fit_{region}.npz"))
        if not (all(bool(Z[n]["ok"]) for n in RUNS) and bool(F["ok"])):
            raise RuntimeError(f"42 {region}: checks failed")
        assert all(np.array_equal(Z[n]["labs"], Z["t"]["labs"]) for n in RUNS)
        for c, lab in enumerate(Z["t"]["labs"]):
            bn, _, nm = str(lab).split("|")
            L += [f"  {region}, {bn}, {nm}",
                  f"    {'copula':12s} {'P(rev)':>7s} {'mean':>6s} {'CoaR95':>7s} {'CoES95':>7s} | {'CoaR vs t':>14s} "
                  f"{'CoES vs t':>14s} | {'CoaR vs t-block':>15s} {'CoES vs t-block':>15s}"]
            ref, refb = Z["t"][f"L|{c}"], Z["t-block"][f"L|{c}"]
            for n in RUNS:
                x = Z[n][f"L|{c}"]
                s = [boot_rel(x, ref, coar, rng), boot_rel(x, ref, cc.cvar, rng)]
                s += [boot_rel(x, refb, coar, rng), boot_rel(x, refb, cc.cvar, rng)] if n in BLOCK else []
                fmt = lambda p: f"{p[0]:+6.1f} ({p[1]:4.1f})"
                L.append(f"    {n:12s} {float(Z[n][f'P|{c}']):7.3f} {100 * x.mean():6.1f} {100 * coar(x):7.1f} "
                         f"{100 * cc.cvar(x):7.1f} | {fmt(s[0]):>14s} {fmt(s[1]):>14s} | "
                         + (f"{fmt(s[2]):>15s} {fmt(s[3]):>15s}" if n in BLOCK else ""))
            L.append("")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "42_copula_century.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    mode = sys.argv[1]
    if mode == "check":
        sys.exit(0 if check() else 1)
    if mode == "table":
        table()
        sys.exit(0)
    region = sys.argv[2]
    assert region in REGIONS
    if mode == "fit":
        sys.exit(0 if fit(region) else 1)
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else list(RUNS)
    assert all(n in RUNS for n in names)
    sys.exit(0 if run(region, names) else 1)
