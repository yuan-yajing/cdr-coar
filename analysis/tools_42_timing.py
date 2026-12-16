"""Time one draw (K = 4000) of each 42 sampler on the pilot hierarchy with trial level values.
Usage: python -E -P tools_42_timing.py"""
import importlib.util, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
s = importlib.util.spec_from_file_location("m42", os.path.join(HERE, "42_copula_century.py"))
m42 = importlib.util.module_from_spec(s); sys.modules["m42"] = m42; s.loader.exec_module(m42)
lat, lon, cat, st = m42.m29.region_data("pilot")
ids = m42.hierarchy(*m42.grid(lat, lon))
print("levels", len(ids), "blocks", [int(i.max()) + 1 for i in ids])
tau = np.array([0.30, 0.15, 0.08, 0.05, 0.04, 0.03, 0.02])
rho = np.sin(np.pi / 2 * tau)
rng = np.random.default_rng(1)
for fam in m42.BLOCK:
    d = m42.BlockEll(rho, ids, 3.0 if fam == "t-block" else np.inf) if fam in m42.ELL else m42.NestedArch(fam, tau, ids)
    t0 = time.time(); L = d(rng, 4000); print(f"{fam:12s} {time.time() - t0:.2f} s per draw, mean {L.mean():.3f}")
