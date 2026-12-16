"""34d - The closed forms of the plan's Eqs. (13) and (15) against the simulated century losses.

Engine: 09's / 30b's (CDR 131 main model) through 34_common.engine_many, K = 4000, seed 131: per cell and year an event
when E < xi dH, E ~ Exp(1) marginally (t copula across cells), xi the shared multiplier exp(sigma z - sigma^2 / 2)
drawn once per realization (fire and other independent), first event stand-replacing (phi = 1, so m1 = m2 = 1).
Eq. (13), one cell (stock A(t) = 1{T > t}, Lambda(t) = cumulative hazard through year t, fire + other):
  sigma = 0          E[A(t)] = exp(-Lambda(t)), Cov[A(s), A(t)] = E[A(s)] E[A(t)] (exp(Lambda(s ^ t)) - 1): the plan's
                     form with m1 = m2 = 1
  article's sigma    the same averaged over the shared multipliers: S(t) = E_xi_f[exp(-xi_f Hf)] E_xi_o[exp(-xi_o Ho)]
                     (Gauss-Hermite, 80 nodes), Cov = S(t) - S(s) S(t) for s <= t
  loss l = dl(T) / binf (the linear functional of Eq. 2 on the first-event year): E[l], Var(l) from P(T = t)
Tests (portfolio level, so that the cells' shared draws do not inflate them; z = (simulated - closed) / Monte Carlo
se over the K realizations; pass |z| < 4, fixed before the run: 7 tests x 3 cases x 2 sigma x 3 regions = 126,
and |z| < 3 would fail somewhere with probability up to about 0.3 even if every closed form were right): mean surviving
fraction at t = 25, 50, 100; mean per-cell Cov[A(50), A(100)] and Cov[A(25), A(100)]; E[L]; s^2 = mean per-cell Var(l). Per-cell z are reported only.
Eq. (15): s^2, the mean pairwise loss correlation rho_L (cells with Var > 0), Var(L) = s^2 / M [1 + (M - 1) rho_L]
against the simulated Var(L) (the plan's equal-variance form; the exact identity with the covariance-weighted rho~ is
also computed and must match to 1e-9 relative), the floor s^2 rho_L, M_eff = M / [1 + (M - 1) rho_L], and the normal
approximation E[L] + 1.645 sd(L) of CoaR95 against the simulated quantile (and with rho = 0).
Cases: the pilot (LANDFIRE floor base), south-east Australia and the Mediterranean (no floor); process, interannual cur
and lag (30b's multipliers); each with the article's sigma and with sigma = 0.
Interface check: with the article's sigma the losses equal 30b's Lc exactly.
Output: out/34d_closed_forms.txt
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
c34 = __import__("importlib").import_module("34_common")
OUT = c34.OUT
X, WQ = np.polynomial.hermite_e.hermegauss(80)
WQ = WQ / WQ.sum()
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def surv(Hc, s):
    """E_xi[exp(-xi Hc)], xi = exp(s z - s^2 / 2)."""
    if s == 0:
        return np.exp(-Hc)
    xi = np.exp(s * X - s * s / 2)
    return np.tensordot(WQ, np.exp(-xi[:, None, None] * Hc[None]), 1)


def zt(sim_k, closed):
    """z of the mean of per-realization values sim_k against closed."""
    return (sim_k.mean() - closed) / (sim_k.std(ddof=1) / np.sqrt(len(sim_k)))


def analyse(I, case, sig, T, Lc):
    m90, dl, binf = I["m90"], I["dl"], I["binf"]
    rf, ro, a, b = case
    H, M = len(dl), len(I["lat"])
    z0 = np.zeros((1, M))
    Hf, Ho = np.vstack([z0, m90.path(rf, a, b)[0]]), np.vstack([z0, m90.path(ro, I["on"], I["of"])[0]])
    S = surv(Hf, sig[0]) * surv(Ho, sig[1])                             # S[t] = P(T >= t), t = 0..H
    pT = S[:-1] - S[1:]
    ell = dl / binf
    El, E2 = ell @ pT, (ell ** 2) @ pT
    Vl = E2 - El ** 2
    hit = T < H
    l0 = np.where(hit, dl[np.minimum(T, H - 1)], 0)
    exact = np.array_equal(l0.mean(1) / binf, Lc)
    L = l0 / binf
    r, K = {}, T.shape[0]
    for t in (25, 50, 100):
        r[f"A{t}"] = zt((T >= t).mean(1), S[t].mean())                   # A(t-1) alive after t years
    for s, t in ((50, 100), (25, 100)):
        As, At = (T >= s) - S[s][None], (T >= t) - S[t][None]
        r[f"C{s},{t}"] = zt((As * At).mean(1), (S[t] - S[s] * S[t]).mean())
    r["E[L]"] = zt(L.mean(1), El.mean())
    r["s2"] = zt(((L - El[None]) ** 2).mean(1), Vl.mean())
    zc = (L.mean(0) - El) / np.maximum(L.std(0, ddof=1), 1e-300) * np.sqrt(K)
    pos = L.std(0) > 0
    s2 = L.var(0).mean()
    VL = (L.mean(1)).var()
    rt = (M * M * VL - M * s2) / ((M - 1) * M * s2)                    # covariance-weighted rho~ (exact identity)
    ident = abs(s2 / M * (1 + (M - 1) * rt) / VL - 1)
    Zs = (L[:, pos] - L[:, pos].mean(0)) / L[:, pos].std(0)
    Mp = int(pos.sum())
    rb = ((Zs.sum(1) ** 2).mean() - Mp) / (Mp * (Mp - 1))
    pred = s2 / M * (1 + (M - 1) * rb)
    Lm = L.mean(1)
    q = c34.coar(Lm)
    return dict(exact=exact, z=r, zc=(np.abs(zc[pos]) > 1.96).mean(), zmax=np.abs(zc[pos]).max(), Mp=Mp, s2=s2, VL=VL,
                rb=rb, rt=rt, ident=ident, pred=pred, Meff=M / (1 + (M - 1) * rb), Mefft=M / (1 + (M - 1) * rt),
                floor=s2 * rb, q=q, qn=Lm.mean() + 1.6449 * Lm.std(), qi=Lm.mean() + 1.6449 * np.sqrt(s2 / M), M=M)


def main():
    t0 = time.time()
    say(__doc__.split("\n")[0])
    ok = True
    refs = {"pilot": np.load(os.path.join(OUT, "30b_century_region_pilot.npz")),
            "other": np.load(os.path.join(OUT, "30b_century_region.npz"))}
    for region in ("pilot", "se_australia", "mediterranean"):
        I = c34.inputs(region)
        ref = refs["pilot" if region == "pilot" else "other"]
        bn = c34.FLOOR if region == "pilot" else "no floor"
        rf, ro = I["base"][bn], I["base_o"]
        cases = [(rf, ro, I["fn"], I["ff"])] + [(rf, ro, *ref[f"mult|{region}|{cv}_interannual"]) for cv in ("cur", "lag")]
        names = ["process", "cur interannual", "lag interannual"]
        Lref = [ref[f"Lc|{region}|{bn}|-|process"]] + [ref[f"Lc|{region}|{bn}|{cv}|interannual"] for cv in ("cur", "lag")]
        say("")
        say(f"{region}: {len(I['lat'])} cells, base {bn}, sigma fire {I['sig'][0]:.3f} other {I['sig'][1]:.3f}")
        for sg in (tuple(I["sig"]), (0.0, 0.0)):
            res, kept = c34.engine_many(I, cases, keep=(0, 1, 2), sig=sg)
            for c, nm in enumerate(names):
                a = analyse(I, cases[c], sg, kept[c], res[c][0])
                tag = "article sigma" if sg[0] > 0 else "sigma = 0"
                if sg[0] > 0:
                    ok &= a["exact"] and np.array_equal(res[c][0], Lref[c])
                zs = a["z"]
                ok &= all(abs(v) < 4 for v in zs.values()) and a["ident"] < 1e-9
                say(f"  {nm:16s} {tag:13s} Eq.13 z: " + " ".join(f"{k} {v:+.2f}" for k, v in zs.items())
                    + f" | cells |z|>1.96 {a['zc']:.1%} (max {a['zmax']:.1f})"
                    + ("" if sg[0] == 0 else f" | Lc = 30b's {a['exact'] and np.array_equal(res[c][0], Lref[c])}"))
                say(f"  {'':16s} {'':13s} Eq.15: s2 {a['s2']:.4f}, rho_L {a['rb']:.4f} (rho~ {a['rt']:.4f}, identity "
                    f"err {a['ident']:.1e}), Var(L) sim {a['VL']:.3e} vs Eq.15 {a['pred']:.3e} ({a['pred'] / a['VL']:.3f}), "
                    f"floor share {a['floor'] / a['VL']:.1%}, M_eff {a['Meff']:.1f} (rho~ {a['Mefft']:.1f}) of {a['M']}")
                say(f"  {'':16s} {'':13s} CoaR95 sim {a['q']:.4f}, normal {a['qn']:.4f} ({100 * (a['qn'] / a['q'] - 1):+.1f}%), "
                    f"normal with rho 0 {a['qi']:.4f} ({100 * (a['qi'] / a['q'] - 1):+.1f}%)")
        say(f"  ({time.time() - t0:.0f} s)")
    say("")
    say(f"all checks (Eq. 13 portfolio |z| < 4, Eq. 15 identity, Lc = 30b's): {'PASS' if ok else 'FAIL'}")
    say(f"run time {time.time() - t0:.0f} s")
    with open(os.path.join(OUT, "34d_closed_forms.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
