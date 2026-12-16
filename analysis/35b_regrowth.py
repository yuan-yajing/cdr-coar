"""35b - Post-fire regrowth of the afforestation contract (the plan's Sec. 6 data [29, 30, 32]).
Nothing existing is edited.

The article (methods_a): the reversal is stand-replacing and the forest is not replanted, so a cell's loss is dl(T1),
the cooling lost by its first event. Here the stand regrows after every stand-replacing event, may burn again, and
the delivered cooling is the linear functional of Eq. (2) on the whole stock path:
  S(s) = A(s) U(s - s_k) between event k (at s_k, mid-year) and the next one, A(s) = 1 - exp(-s / 28) the contract,
  U the recovered fraction (0 at the event, 1 = back on the contract path). This is the convention of the article's
  own benchmark of Lee et al. (afforestation C_s = A(s), S_s = A(s) U_s; methods_a eq. for U_t).
  loss of a cell = dl(T1) - sum_k J(s_k, s_k+1), J(s0, e) = int_s0^e Psi(H - s) dS(s) - S(e) Psi(H - e) (e < H), the
  cooling regained by one regrowth segment; tabulated on a 0.01-yr grid.
Recovered fraction U(a):
  Lee r      U = 1 - (1 - r)^a, Lee's recursion after a stand-replacing loss; r = 2.0%/yr is Lee's California value
             (used in the article's benchmark), 1% and 4% bracket it (swept, not estimated)
  Zang NA    ref. 29's North American (montane cordillera) equations: height H(a) = 14.23 - 10.70 exp(-0.0885 a) m,
             AGB = 0.1372 H^1.5512 (Table 1); U = (AGB(a) - AGB(0)) / (AGB_ref - AGB(0)), capped at 1, AGB_ref at the
             10 m reference height of the authors' code (github JinlongZang/FireRecovery, MappingRegrowthTypeRatioRate:
             'height_1983_reference = 10', mean of undisturbed North American forest 9.64 m). AGB(0) is removed because
             a stand-replacing reversal releases the stand. Caveat: the reference is a North American mean, lower than
             the Pacific forests, so this U recovers fast (full at about 10.5 yr) - the optimistic end.
  failure    Lee 2%, and at every event the stand fails to regenerate with probability 0.5 (then stays bare); swept,
             not estimated (ref. 29's regrowth-type map would give it but its files were not reachable, figshare 403)
Responses (lag, the article's convention; 09's inputs, LANDFIRE floor base, SSP3-7.0): process; space-for-time;
interannual unbounded; detrended / interannual / trend-implied under ceiling A (10's sat() with the all-fire cap).
Engine: 34_common.engine_many's random numbers in the same order (seed 131, K 4000), every event kept, not only the
first. Checks: (1) the grid reproduces the article's dl (quad) within 1e-4 relative; (2) with no regrowth the losses
equal 30b's Lc exactly (process, interannual); (3) with instant recovery (U = 1 at once) every loss is 0 within 1e-3
of the contracted cooling.
Run 1 (2026-12-14) failed check (3), max |L| 3.7e-3: the instant variant valued its jump A(s0) at the first grid
step's midpoint, Psi(H - s0 - 0.005), not at Psi(H - s0); that is at most 7.8e-5 of binf per event and 2.3-3.5e-3
over the 45 events per cell of the interannual case, which accounts for the failure. Fixed (jump valued at s0); the
regrowth variants have U(0) = 0, no jump, and are not changed by the fix.
Output: out/35b_regrowth.txt, .npz
"""
import os
import sys
import time
import numpy as np
from scipy.special import stdtr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
imp = __import__("importlib").import_module
c34 = imp("34_common")
m30, OUT = c34.m30, c34.OUT
m10 = c34.load("m10", os.path.join(os.path.dirname(os.path.abspath(__file__)), "10_saturating.py"))
TAU, HG = 28.0, 0.01
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def U_lee(r):
    return lambda a: 1 - (1 - r) ** a


def U_zang(a):
    h = lambda t: 14.23 - 10.70 * np.exp(-0.0885 * t)
    agb = lambda t: 0.1372 * h(t) ** 1.5512
    return np.clip((agb(a) - agb(0)) / (0.1372 * 10 ** 1.5512 - agb(0)), 0, 1)


def tables(Ufs, H, Psi):
    """J[v][t1, t2] for t1 < t2 <= H - 1, and J[v][t1, H] (to the horizon); and the grid's dl."""
    N = int(round(H / HG))
    s = np.arange(N + 1) * HG
    psim = np.array([Psi(H - (k + 0.5) * HG) for k in range(N)])
    A = 1 - np.exp(-s / TAU)
    psie = np.array([Psi(H - t2 - 0.5) for t2 in range(H)])
    out = {}
    for nm, U in Ufs.items():
        J = np.zeros((H, H + 1))
        for t1 in range(H):
            i0 = int(round((t1 + 0.5) / HG))
            a = s[i0:] - s[i0]
            S = A[i0:] * (np.ones_like(a) if U is None else U(a))
            C = np.concatenate([[0.0], np.cumsum(psim[i0:] * np.diff(S))])
            if U is None:                                                      # instant recovery: the jump A(s0) at
                C = C + A[i0] * Psi(H - s[i0])                                 # s0 itself, valued at Psi(H - s0)
            for t2 in range(t1 + 1, H):
                ie = int(round((t2 + 0.5) / HG)) - i0
                J[t1, t2] = C[ie] - S[ie] * psie[t2]
            J[t1, H] = C[-1]
        out[nm] = J
    dl = np.empty(H)
    for t in range(H):
        i0 = int(round((t + 0.5) / HG))
        dl[t] = float(np.sum(psim[i0:] * np.diff(A[i0:]))) + A[i0] * psie[t]
    return out, dl


def engine(I, cases, J, fail, Kc=4000, seed=131, fseed=1351):
    """engine_many's draws; per case the first-event loss and, per regrowth variant, the regained cooling."""
    t0 = time.time()
    m90, m131 = I["m90"], I["m131"]
    dl, binf, nu = I["dl"], I["binf"], I["nu"]
    H, M = len(dl), len(I["lat"])
    D = m90.m88.gc_dist(I["lat"], I["lon"])
    Lc = np.linalg.cholesky(m131.corr_matrix(D, I["par"]) + 1e-9 * np.eye(M))
    dH = []
    for rf, ro, a, b in cases:
        Hf, Ho = m90.path(rf, a, b)[0], m90.path(ro, I["on"], I["of"])[0]
        dH.append([np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0) for Hc in (Hf, Ho)])
    rng, rf_ = np.random.default_rng(seed), np.random.default_rng(fseed)
    mult = [np.exp(s * rng.standard_normal(Kc) - s * s / 2) for s in I["sig"]]
    NONE = 255
    T1 = [np.full((Kc, M), H, np.uint8) for _ in cases]
    last = [np.full((Kc, M), NONE, np.uint8) for _ in cases]
    bare = [{v: np.zeros((Kc, M), bool) for v in J if fail[v] > 0} for _ in cases]
    gain = [{v: np.zeros(Kc) for v in J} for _ in cases]
    nev = [np.zeros(Kc) for _ in cases]
    rows = np.arange(Kc)[:, None].repeat(M, 1)
    for t in range(H):
        hit = [np.zeros((Kc, M), bool) for _ in cases]
        for j in (0, 1):
            Z = (Lc @ rng.standard_normal((M, Kc))).T
            E = -np.log(stdtr(nu, Z / np.sqrt(rng.chisquare(nu, Kc) / nu)[:, None]))
            mj = mult[j][:, None]
            for c in range(len(cases)):
                hit[c] |= E < mj * dH[c][j][t][None, :]
        u = rf_.random((Kc, M)) if any(f > 0 for f in fail.values()) else None
        for c in range(len(cases)):
            h = hit[c]
            again = h & (last[c] != NONE)
            np.putmask(T1[c], h & (T1[c] == H), t)
            nev[c] += h.sum(1)
            if again.any():
                lp = last[c][again].astype(int)
                kr = rows[again]
                for v, Jv in J.items():
                    g = Jv[lp, t]
                    if fail[v] > 0:
                        g = np.where(bare[c][v][again], 0.0, g)
                    gain[c][v] += np.bincount(kr, weights=g, minlength=Kc)
            for v in bare[c]:
                bare[c][v] |= h & (u < fail[v])
            np.putmask(last[c], h, t)
        if t % 25 == 0:
            say(f"    engine year {t} ({len(cases)} cases, {time.time() - t0:.0f} s)")
    out = []
    for c in range(len(cases)):
        hit1 = T1[c] < H
        l0 = np.where(hit1, dl[np.minimum(T1[c], H - 1)], 0)
        ev = last[c] != NONE
        lp = np.where(ev, last[c], 0).astype(int)
        res = {"none": l0.mean(1) / binf}
        for v, Jv in J.items():
            g = np.where(ev, Jv[lp, H], 0.0)
            if fail[v] > 0:
                g = np.where(bare[c][v], 0.0, g)
            res[v] = (l0.sum(1) - gain[c][v] - g.sum(1)) / M / binf
        out.append((res, float(hit1.mean()), nev[c] / M))
    return out


def main():
    t0 = time.time()
    say(__doc__.split("\n")[0])
    I = c34.inputs("pilot")
    H = len(I["dl"])
    Psi = I["m90"].Psi
    Ufs = {"Lee r 1%": U_lee(0.01), "Lee r 2%": U_lee(0.02), "Lee r 4%": U_lee(0.04), "Zang NA": U_zang,
           "Lee r 2%, failure 0.5": U_lee(0.02), "instant (check)": None}
    fail = {v: (0.5 if "failure" in v else 0.0) for v in Ufs}
    J, dl_grid = tables(Ufs, H, Psi)
    d1 = float(np.max(np.abs(dl_grid / I["dl"] - 1)))
    ok1 = d1 < 1e-4
    say(f"check (1) grid dl vs the article's (quad): max relative difference {d1:.1e} -> {'PASS' if ok1 else 'FAIL'}")
    for v, U in Ufs.items():
        if U is not None:
            say(f"  U {v:22s}: a = 5 / 10 / 28 / 50 yr: " + " / ".join(f"{float(U(np.array(a))):.2f}" for a in (5, 10, 28, 50)))
    ref = np.load(os.path.join(OUT, "30b_century_region_pilot.npz"))
    cap = np.load(os.path.join(OUT, "10_landfire_rates.npz"))["allfire"]
    rb, ro = I["base"][c34.FLOOR], I["base_o"]
    w = I["w"]
    mu = {nm: ref[f"mult|pilot|lag_{nm}"] for nm in ("interannual", "detrended", "trend-implied", "space-for-time")}
    resp = [("process", (I["fn"], I["ff"])), ("space-for-time", tuple(mu["space-for-time"])),
            ("interannual", tuple(mu["interannual"]))]
    for nm in ("detrended", "interannual", "trend-implied"):
        b = np.log(np.maximum(mu[nm][1], 1e-9)) / w["far"]
        resp.append((f"{nm}, ceiling A", tuple(m10.sat(rb, b, w[k], cap) / rb for k in ("near", "far"))))
    cases = [(rb, ro, a, b) for _, (a, b) in resp]
    out = engine(I, cases, J, fail)
    ok2 = (np.array_equal(out[0][0]["none"], ref[f"Lc|pilot|{c34.FLOOR}|-|process"])
           and np.array_equal(out[2][0]["none"], ref[f"Lc|pilot|{c34.FLOOR}|lag|interannual"]))
    d3 = max(float(np.max(np.abs(o[0]["instant (check)"]))) for o in out)
    ok3 = d3 < 1e-3
    say("")
    say(f"  {'response (lag)':28s} {'P(rev)':>6s} {'events/cell':>11s} | CoaR95 by regrowth: " + " | ".join(
        ["none"] + [v for v in Ufs if v != "instant (check)"]))
    tab = {}
    for (nm, _), (res, p, ne) in zip(resp, out):
        q = {v: c34.coar(x) for v, x in res.items()}
        tab[nm] = q
        say(f"  {nm:28s} {p:6.3f} {ne.mean():11.2f} | {q['none']:.4f} | " + " | ".join(
            f"{q[v]:.4f} ({100 * (q[v] / q['none'] - 1):+.1f}%)" for v in Ufs if v != "instant (check)"))
    say("")
    say("  E[L] by regrowth: " + "; ".join(f"{nm}: " + ", ".join(f"{v} {res[v].mean():.3f}" for v in ["none", "Lee r 2%", "Zang NA"])
                                        for (nm, _), (res, _, _) in zip(resp, out)))
    say("")
    say(f"check (2) no regrowth reproduces 30b's Lc (process, lag interannual) exactly: {'PASS' if ok2 else 'FAIL'}")
    say(f"check (3) instant recovery leaves no loss: max |L| {d3:.1e} -> {'PASS' if ok3 else 'FAIL'}")
    say(f"run time {time.time() - t0:.0f} s")
    np.savez(os.path.join(OUT, "35b_regrowth.npz"), **{f"Lc|{nm}|{v}": x for (nm, _), (res, _, _) in zip(resp, out)
                                                       for v, x in res.items()})
    with open(os.path.join(OUT, "35b_regrowth.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")
    return 0 if (ok1 and ok2 and ok3) else 1


if __name__ == "__main__":
    sys.exit(main())
