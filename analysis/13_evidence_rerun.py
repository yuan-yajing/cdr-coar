"""13 - Section 7 (07) and its temperature-response extension (11) under the evidence-based inputs of 12:
soil practice reversal S2 (1 %/yr during a 20-yr contract, then 12 %/yr, Census exit rate) and geological storage G2
(offshore well regulated + onshore well regulated, leakage-physics inputs shared between the regimes). The draws are
those of 12 (seeds 1201 and 1211), so the cost-only portfolio reproduces 12's 'evidence S2 + G2' case.
07 and 11 are run unchanged except that their build() is wrapped to replace the soil and geological inputs; outputs
carry the tag '_evidence'. 07 is run with COAR_GMAX = 6 (exact coupling), 11 with COAR_GMAX = 1 (no coupling).
Usage: python 13_evidence_rerun.py 07 | 11
Output: out/07_portfolio_evidence.txt, .npz; out/11_portfolio_warming_evidence.txt
"""
import importlib.util
import os
import sys

PART = sys.argv[1]
os.environ["COAR_TAG"] = "_evidence"
os.environ["COAR_GMAX"] = "6.0" if PART == "07" else "1.0"
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m12 = load("m12", os.path.join(HERE, "12_soil_geo_evidence.py"))


def wrap(mod07):
    orig = mod07.build

    def build():
        W = orig()
        W.Ts = m12.soil_exit(W, seed=1201, **m12.SOIL["S2"])
        W.geo_short, W.geo_loss = m12.geo_inputs(W, "onshore WR", True, 1211)
        print("evidence inputs: soil S2, geological G2", flush=True)
        return W
    mod07.build = build


if __name__ == "__main__":
    if PART == "07":
        m = load("m07", os.path.join(HERE, "07_portfolio.py"))
        wrap(m)
    else:
        m = load("m11", os.path.join(HERE, "11_portfolio_warming.py"))
        wrap(m.m07)
    m.main()
