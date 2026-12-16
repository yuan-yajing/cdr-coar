"""11 - The portfolio programme of 07 under the temperature responses of 09/10: does the optimal mix, the Euler buffer
rate or the cooling-unit buffer change with the fire hazard's response to warming?

For each response the forest reversal years are re-simulated with the main engine model of 07 (same random
numbers: the process case reproduces 07 exactly); soil and geological inputs are unchanged (soil drought keeps the
process multipliers). Fire multipliers at 2035/2085 as in 10 (article base rate r0, logistic saturation).
Per response:
  stand-alone forest E[L], CoaR95, CoES95 (share of contracted cooling)
  cost-only portfolio; least-cost portfolios at the absolute CoES budgets of 07 (f = 0.5: 189.24 pte, f = 0.15:
  56.95 pte) with cost, dual price, delivered-cooling mix, Euler buffer rates by technology and the buffer Phi* at
  c_b/c_u = 0.10
  regret: the 07 portfolio (designed under the process response, f = 0.5) evaluated under the response: CoES
  against its budget, expected delivery against B_E
Output: out/11_portfolio_warming{COAR_TAG}.txt (budgets from the 07 run of the same tag: f = 0.5, 0.15)
"""
import importlib.util
import os
import time
import numpy as np

os.environ.setdefault("COAR_GMAX", "1.0")        # no coupling here: no candidate events needed
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m07 = load("m07", os.path.join(HERE, "07_portfolio.py"))
m10 = load("m10", os.path.join(HERE, "10_saturating.py"))
cc = m07.cc
BUDGETS = (189.24, 56.95)
CASES = [("process (article)", None, None), ("space-for-time", "space-for-time", None),
         ("detrended, ceiling A", "detrended", "A"), ("interannual, ceiling A", "interannual", "A"),
         ("trend-implied, ceiling A", "trend-implied", "A"), ("interannual, ceiling B", "interannual", "B")]


def multipliers(md, m90):
    import pandas as pd
    import xarray as xr
    c = md.c
    lf = m10.landfire_rates()
    rall = lf["FRI_ALLFIR"]
    tclim = pd.read_csv(os.path.join(cc.OUT, "m1_cells.csv")).sort_values("cell").tclim.values
    w = cc.pilot_warming(c)                     # fire-season warming (14_fire_season_ratio.py)
    dT = {"near": w["near"], "far": w["far"]}
    z9 = np.load(os.path.join(cc.OUT, "09_warming_hazard.npz"))
    r0 = np.load(os.path.join(m10.WU, "cox_hazard.npz"))["Cox_floor_fire"]
    cap = {"A": {k: rall for k in dT}, "B": {k: m10.analog_ceiling(tclim, rall, v) for k, v in dT.items()}}
    out = {}
    for name, resp, ce in CASES:
        if resp is None:
            out[name] = m90.m88.multipliers(c, "fire", "ssp370")
        elif ce is None:
            out[name] = tuple(z9[f"mult_{resp}"])
        else:
            b = np.log(np.maximum(z9[f"mult_{resp}"][1], 1e-9)) / dT["far"]
            out[name] = tuple(m10.sat(r0, b, dT[k], cap[ce][k]) / r0 for k in ("near", "far"))
    return r0, out
def main():
    t0 = time.time()
    W = m07.build()
    md, m90, m131 = cc.pilot()
    M, H, K = W.M, m07.H, m07.K
    r0, mult = multipliers(md, m90)
    B_E = 0.25 * M * W.b[0]
    tag = os.environ.get("COAR_TAG", "")
    z7 = np.load(os.path.join(cc.OUT, f"07_portfolio{tag}.npz"))
    bud = tuple(round(float(z7[f"Cb_f{f}"]), 2) for f in (0.5, 0.15)) if "Cb_f0.5" in z7.files else BUDGETS
    u07 = z7["u_f0.5"]
    fw = W.tech == 0
    L = [__doc__.split("\n")[0], "", f"K = {K}; B_E = {B_E:.1f} pte; budgets {bud} pte (07, f = 0.5 and 0.15)", ""]
    T_proc = W.T0.copy()
    rows = []
    for name, _, _ in CASES:
        mn, mf = mult[name]
        md.Hf = m90.path(r0, mn, mf)[0]
        T = m07.forest_engine(md, m90, m131, K, m07.SEED, dT=np.zeros((H, K)), B=np.zeros((2, M)))
        if name.startswith("process"):
            L.append(f"check: process case reproduces the reversal years of 07: {bool(np.array_equal(T, T_proc))}")
        W.T0 = T
        L0, _, _ = m07.simulate(W, None)
        bd = W.b - L0.mean(0)
        xf = L0[:, fw] @ W.cap[fw] / (W.b[fw] @ W.cap[fw])
        uc = m07.cost_only(W, L0, B_E)
        Cmin, _ = m07.min_coes(W, L0, B_E)
        r = dict(name=name, far=float(np.median(mf)), fE=xf.mean(), fQ=np.quantile(xf, .95), fS=m07.coes(xf),
                 cc=m07.fcost(uc, W), cC=m07.coes(L0 @ uc), cmix=m07.mix(W, uc, L0), Cmin=Cmin,
                 reg_C=m07.coes(L0 @ u07), reg_D=bd @ u07, sol={})
        for Cb in bud:
            if Cmin > Cb:
                r["sol"][Cb] = None
                continue
            s = m07.solve(W, L0, B_E, Cb)
            u = s["u"]
            g = m07.euler(L0, u)
            rate = [((g / W.b)[(W.tech == i) & (u > 1e-4)] * (u * W.b)[(W.tech == i) & (u > 1e-4)]).sum()
                    / max((u * W.b)[(W.tech == i) & (u > 1e-4)].sum(), 1e-12) for i in range(4)]
            r["sol"][Cb] = dict(ok=s["ok"], cost=s["cost"], lam=s["lam"], mix=m07.mix(W, u, L0), rate=rate,
                                flat=m07.coes(L0 @ u) / (u @ W.b), phi=np.quantile(L0 @ u, 0.90) / (u @ W.b))
        rows.append(r)
        print(name, f"{time.time() - t0:.0f} s", flush=True)
    tl = ("forest", "soil", "offsh", "onsh")
    L += ["", "1 Stand-alone forest (all cells at capacity; share of contracted cooling) and the cost-only portfolio",
          f"  {'response':26s} {'far mult':>8s} {'E[L]':>6s} {'CoaR95':>7s} {'CoES95':>7s} | {'cost-only':>9s} {'CoES':>7s} "
          + " ".join(f"{t:>6s}" for t in tl) + f" | {'min CoES':>8s}"]
    for r in rows:
        L.append(f"  {r['name']:26s} {r['far']:8.2f} {100 * r['fE']:5.1f}% {100 * r['fQ']:6.1f}% {100 * r['fS']:6.1f}% | "
                 f"{r['cc']:9.0f} {r['cC']:7.1f} " + " ".join(f"{100 * x:5.1f}%" for x in r["cmix"]) + f" | {r['Cmin']:8.2f}")
    for Cb in bud:
        L += ["", f"2 Least-cost portfolio at CoES <= {Cb} pte: cost, CoES dual (USD/pte), delivered-cooling mix, Euler buffer "
              "rates (pte per pte contracted; mean over deployed projects), flat rate, Phi*(c_b/c_u = 0.10) / contracted",
              f"  {'response':26s} {'cost':>7s} {'+% vs proc':>10s} {'lambda':>7s} | " + " ".join(f"{t:>6s}" for t in tl)
              + " | " + " ".join(f"{'r_' + t:>8s}" for t in tl) + f" {'flat':>6s} {'Phi*':>6s}"]
        base = rows[0]["sol"][Cb]
        for r in rows:
            s = r["sol"][Cb]
            if s is None:
                L.append(f"  {r['name']:26s} infeasible: minimum CoES {r['Cmin']:.2f} > budget")
                continue
            L.append(f"  {r['name']:26s} {s['cost']:7.0f} {100 * (s['cost'] / base['cost'] - 1):+9.1f}% {s['lam']:7.1f} | "
                     + " ".join(f"{100 * x:5.1f}%" for x in s["mix"]) + " | "
                     + " ".join(f"{x:8.4f}" for x in s["rate"]) + f" {s['flat']:6.3f} {s['phi']:6.3f}")
    L += ["", f"3 Regret of the 07 portfolio (process response, CoES budget {bud[0]} pte, delivery {B_E:.1f} pte) "
          "under each response", f"  {'response':26s} {'CoES':>8s} {'vs budget':>9s} {'delivery':>9s} {'vs B_E':>7s}"]
    for r in rows:
        L.append(f"  {r['name']:26s} {r['reg_C']:8.2f} {100 * (r['reg_C'] / bud[0] - 1):+8.1f}% {r['reg_D']:9.1f} "
                 f"{100 * (r['reg_D'] / B_E - 1):+6.1f}%")
    L += ["", f"run time {time.time() - t0:.0f} s"]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(cc.OUT, f"11_portfolio_warming{tag}.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
