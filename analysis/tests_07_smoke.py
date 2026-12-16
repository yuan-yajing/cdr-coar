"""Smoke test of 07_portfolio.py at K = 300: (1) the candidate method of simulate() gives exactly the reversal years
of a direct simulation with the same random numbers and a prescribed warming; (2) the solver runs and the frontier
end points are consistent; (3) the Euler sum equals CoES for the exogenous (linear) losses."""
import importlib.util
import os
import time
import numpy as np

os.environ["COAR_K"] = "300"
HERE = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("m07", os.path.join(HERE, "07_portfolio.py"))
m07 = importlib.util.module_from_spec(s)
s.loader.exec_module(m07)


def main():
    t0 = time.time()
    W = m07.build()
    M, K, H = W.M, m07.K, m07.H
    print(f"build {time.time() - t0:.0f} s, candidates {W.ncand:,}")
    rng = np.random.default_rng(1)
    dT = np.outer(np.linspace(0, 0.5, H), np.exp(0.3 * rng.standard_normal(K)))        # up to ~1 K extra warming
    for kind in ("process", "observed"):
        L, _, gm = m07.simulate(W, None, (kind, 1, 100.0), 0.0, dT_fixed=dT)
        md, m90, m131 = m07.cc.pilot()
        T = m07.forest_engine(md, m90, m131, K, m07.SEED, dT=dT, B=W.B[kind])
        lf = np.where(T < H, W.dl[np.minimum(T, H - 1)], 0) / W.psiH_f
        print(f"{kind}: max tilt {gm:.2f}, max |forest loss candidate - direct| {np.abs(L[:, :M] - lf).max():.2e}, "
              f"reversed share {np.mean(T < H):.3f} (exogenous {np.mean(W.T0 < H):.3f})")
        assert gm < m07.G_MAX and np.abs(L[:, :M] - lf).max() < 1e-6
    L0, _, _ = m07.simulate(W, None)
    B_E = 0.25 * M * W.b[0]
    uc = m07.cost_only(W, L0, B_E)
    Chi = m07.coes(L0 @ uc)
    t1 = time.time()
    Clo, _ = m07.min_coes(W, L0, B_E)
    print(f"cost-only cost {m07.fcost(uc, W):.1f}, CoES {Chi:.2f}; min CoES {Clo:.2f} ({time.time() - t1:.0f} s)")
    for f in (1.0, 0.5):
        t1 = time.time()
        r = m07.solve(W, L0, B_E, Clo + f * (Chi - Clo))
        u = r["u"]
        print(f"f {f}: ok {r['ok']}, cost {r['cost']:.1f}, CoES {m07.coes(L0 @ u):.3f} (budget {Clo + f * (Chi - Clo):.3f}), "
              f"lambda {r['lam']:.2f}, delivery {(W.b - L0.mean(0)) @ u:.1f} >= {B_E:.1f}, iters {r['iters']}, "
              f"{time.time() - t1:.0f} s; Euler sum - CoES {u @ m07.euler(L0, u) - m07.coes(L0 @ u):.1e}; "
              f"mix {np.round(m07.mix(W, u, L0), 3)}")
    t1 = time.time()
    m07.simulate(W, u, ("observed", 1, 100.0), 100.0 / u.sum())
    print(f"one coupled simulate {time.time() - t1:.1f} s; total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
