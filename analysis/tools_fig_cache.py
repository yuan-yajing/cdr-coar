"""Arrays for the figures that the analysis scripts printed but did not save (Fig. 5e,f and Extended Data Fig. 4c).
Recomputed from the functions of 07, 12 and 13 with their seeds (K = 3000, seed 2027; evidence draws 1201/1211), so
the numbers are those of out/07_portfolio_evidence.txt and out/12_soil_geo.txt (checked below).
  base      07 inputs (soil S1, geological G1): stand-alone loss shares of soil carbon and onshore storage (PR)
  evidence  13 inputs (soil S2, geological G2): stand-alone loss shares, and the Euler gradient of the least-cost
            portfolio at the central budget (u of out/07_portfolio_evidence.npz, f = 0.5) for every variable
Check: the pilot cells of the model are those of inla_pacific_cells.csv in the same order (lat, lon).
Output: out/fig_cache/portfolio_cells.npz
Usage: python -E -P tools_fig_cache.py
"""
import importlib.util
import os
import sys
import time
import numpy as np

os.environ["COAR_GMAX"] = "1.0"                    # no coupling candidates (exogenous losses only)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def standalone(W, L0, i):
    k = W.tech == i
    return L0[:, k] @ W.cap[k] / (W.b[k] @ W.cap[k])


def main():
    t0 = time.time()
    m12 = load("m12", os.path.join(HERE, "12_soil_geo_evidence.py"))
    m07 = m12.m07
    import fig_coar_map as MP
    W = m07.build()
    md, _, _ = m07.cc.pilot()
    lat, lon = MP.cells()
    print("cell order check: max |dlat|, |dlon| =", np.abs(md.c["lat"] - lat).max(), np.abs(md.c["lon"] - lon).max())
    L0, _, _ = m07.simulate(W, None)
    out = dict(b=W.b, tech=W.tech, soil_S1=standalone(W, L0, 1), onshore_PR=standalone(W, L0, 3),
               offshore=standalone(W, L0, 2), forest=standalone(W, L0, 0))
    W.Ts = m12.soil_exit(W, seed=1201, **m12.SOIL["S2"])
    W.geo_short, W.geo_loss = m12.geo_inputs(W, "onshore WR", True, 1211)
    L0, _, _ = m07.simulate(W, None)
    out.update(soil_S2=standalone(W, L0, 1), onshore_WR=standalone(W, L0, 3))
    z = np.load(os.path.join(m07.cc.OUT, "07_portfolio_evidence.npz"))
    u = z["u_f0.5"]
    g = m07.euler(L0, u)
    out.update(u=u, grad=g, rate=g / W.b, coes=m07.coes(L0 @ u), euler_sum=float(u @ g))
    for nm in ("soil_S1", "soil_S2", "onshore_PR", "onshore_WR", "forest"):
        x = out[nm]
        print(f"  {nm:11s} E {100 * x.mean():5.1f}  CoaR95 {100 * np.quantile(x, .95):5.1f}  CoES95 {100 * m07.coes(x):5.1f}")
    print(f"evidence f 0.5: CoES {out['coes']:.2f} pte (07: 267.19), Euler sum {out['euler_sum']:.2f}; forest rate "
          f"over deployed cells mean {np.average(out['rate'][:W.M], weights=u[:W.M] * W.b[:W.M]):.4f}")
    os.makedirs(os.path.join(m07.cc.OUT, "fig_cache"), exist_ok=True)
    np.savez_compressed(os.path.join(m07.cc.OUT, "fig_cache", "portfolio_cells.npz"), **out)
    print(f"run time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
