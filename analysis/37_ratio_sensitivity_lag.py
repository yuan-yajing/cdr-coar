"""37 - 22_ratio_sensitivity.py under the fire-temperature convention lag (22 stays the cur version and is
not edited). 22 is loaded and run unchanged with 33_lag_chain.redirect: its reads of out/m1_b.json go to
out/m1_b_lag.json (fire sensitivity 1.7910 per K global = the lag regional elasticity 1.2129 x ratio_rg), and every
write gets '_lag'. The exogenous portfolio (07_portfolio.npz) is the same under both conventions, so it
is read as it is. The cases of 22 are at kappa = 1, where the largest tilt stays far below 07's G_MAX.
Usage: python -E -P 37_ratio_sensitivity_lag.py
Output: out/22_ratio_sensitivity_lag.txt, .npz
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    m33 = load("m33", os.path.join(HERE, "33_lag_chain.py"))
    m22 = load("m22", os.path.join(HERE, "22_ratio_sensitivity.py"))
    m33.redirect(m22, {"m1_b.json": "m1_b_lag.json"})
    m22.main()
