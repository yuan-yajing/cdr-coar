"""07b - Does the endogenous coupling break convexity, homogeneity or subadditivity of CoES in the deployment?
(07 tested only a segment between two portfolios of equal delivery, where CoES is almost linear.)
Coupled CoES rho_c(u) = CoES_0.95 of L_c(u) u, fleet = s0 u with s0 = S / contracted stock of the central portfolio
u0 (07, f = 0.5), observed sensitivities, comonotone fleet, as in 07.
  (a) scale direction rho_c(s u0), s = 0 .. 2: homogeneity (rho_c(s u0) / (s rho(u0))) and second differences
  (b) segments between u0 and single-technology portfolios of equal expected delivery (forest uniform, soil uniform,
      offshore geological): these differ in contracted stock, so the warming changes along the segment
  (c) subadditivity: rho_c(u0) against rho_c(forest part) + rho_c(the rest), each part with its own fleet
Convexity on a grid: second differences >= 0 (tolerance: Monte Carlo noise is common to all points, so small).
Output: out/07b_convexity.txt
"""
import importlib.util
import os
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("COAR_GMAX", "20")        # kappa 30: tilts ~9 at 1.15 per K, ~14 at 1.30 per K
s = importlib.util.spec_from_file_location("m07", os.path.join(HERE, "07_portfolio.py"))
m07 = importlib.util.module_from_spec(s)
s.loader.exec_module(m07)
cc = m07.cc
KAPS = (1, 30)          # kappa 100 needs hazard tilts ~1e3 (several K of extra warming): outside the exact range
S_GT = 100.0
SGRID = np.linspace(0, 2, 9)
THETA = np.linspace(0, 1, 9)
flag = lambda g: f"   [max tilt {g:.1f}" + (", INEXACT: events with E/q >= G_MAX missed]" if g >= m07.G_MAX else "]")


def main():
    t0 = time.time()
    W = m07.build()
    M = W.M
    z = np.load(os.path.join(cc.OUT, "07_portfolio.npz"))
    u0 = z["u_f0.5"]
    L0, _, _ = m07.simulate(W, None)
    bd = W.b - L0.mean(0)
    stock = lambda u: u[:M].sum() * W.A[-1] + u[M:2 * M].sum() * W.Cs[-1] + u[2 * M:].sum()
    s0 = S_GT / stock(u0)
    D0 = bd @ u0
    single = {}
    for nm, k in (("forest", W.tech == 0), ("soil", W.tech == 1), ("offshore", W.tech == 2)):
        v = np.where(k, W.cap, 0.0)
        single[nm] = v * D0 / (bd @ v)
    rho = lambda u, kap: m07.simulate(W, u, ("observed", kap, S_GT), s0)
    X = [__doc__.split("\n")[0], "", f"K = {m07.K}; S = {S_GT:g} GtCO2 for u0 (s0 = {s0:.3f} GtCO2 per unit); "
         f"exogenous CoES(u0) = {m07.coes(L0 @ u0):.2f} pte; contracted stock: u0 {stock(u0):.0f}, "
         + ", ".join(f"{k} {stock(v):.0f}" for k, v in single.items()) + " units", ""]
    gtop = 1.0
    X.append("(a) scale direction: rho_c(s u0) / (s rho_ex(u0))  [second differences of rho_c, pte]")
    X.append("  s        " + " ".join(f"{x:7.2f}" for x in SGRID))
    cex = m07.coes(L0 @ u0)
    for kap in KAPS:
        y, gr = [], 1.0
        for sg in SGRID:
            if sg == 0:
                y.append(0.0)
                continue
            Lc, _, gm = rho(sg * u0, kap)
            gtop, gr = max(gtop, gm), max(gr, gm)
            y.append(m07.coes(Lc @ (sg * u0)))
        y = np.array(y)
        rel = [np.nan] + list(y[1:] / (SGRID[1:] * cex))
        X.append(f"  kappa {kap:3d} " + " ".join(f"{x:7.4f}" for x in rel) + flag(gr))
        X.append(f"   2nd diff " + "        " + " ".join(f"{x:+7.3f}" for x in np.diff(y, 2)))
        print(X[-2], flush=True)
    X += ["", "(b) segments u(theta) = (1 - theta) u0 + theta u_single (equal expected delivery): rho_c minus the chord "
          "(> 0 violates convexity) and the minimum second difference", "  theta              " + " ".join(f"{x:7.3f}" for x in THETA)]
    for nm, v in single.items():
        for kap in (0,) + KAPS[1:]:
            y, gr = [], 1.0
            for th in THETA:
                ut = (1 - th) * u0 + th * v
                if kap == 0:
                    y.append(m07.coes(L0 @ ut))
                else:
                    Lc, _, gm = rho(ut, kap)
                    gtop, gr = max(gtop, gm), max(gr, gm)
                    y.append(m07.coes(Lc @ ut))
            y = np.array(y)
            ch = y - ((1 - THETA) * y[0] + THETA * y[-1])
            X.append(f"  {nm:8s} kappa {kap:3d} " + " ".join(f"{x:+7.2f}" for x in ch)
                     + f"   min 2nd diff {np.diff(y, 2).min():+.3f} (CoES {y[0]:.1f} -> {y[-1]:.1f})" + flag(gr))
            print(X[-1], flush=True)
    X += ["", "(c) subadditivity: forest part uF and the rest uR of u0, each with its own fleet (s0 per unit)",
          f"  {'kappa':>5s} {'rho(uF)':>8s} {'rho(uR)':>8s} {'sum':>8s} {'rho(u0)':>8s} {'rho(u0) - sum':>13s}"]
    uF = np.where(W.tech == 0, u0, 0.0)
    uR = u0 - uF
    for kap in (0,) + KAPS:
        r, gr = [], 1.0
        for u in (uF, uR, u0):
            if kap == 0:
                Lc = L0
            else:
                Lc, _, gm = rho(u, kap)
                gr = max(gr, gm)
            r.append(m07.coes(Lc @ u))
        X.append(f"  {kap:5d} {r[0]:8.2f} {r[1]:8.2f} {r[0] + r[1]:8.2f} {r[2]:8.2f} {r[2] - r[0] - r[1]:+13.2f}" + flag(gr))
    X += ["", f"largest hazard tilt {gtop:.2f} (exact while < G_MAX = {m07.G_MAX})", f"run time {time.time() - t0:.0f} s"]
    txt = "\n".join(X)
    print(txt)
    open(os.path.join(cc.OUT, "07b_convexity.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
