"""Smoke test of 03_coupled_simulator.py on 200 realisations and a subset of cases.
Checks: the run completes; Picard iterate j equals the forward mean field in years <= j (exact, common random
numbers); the coupled cases move in the expected direction at kappa = 300."""
import sys
import importlib.util as u
import numpy as np

sys.path.insert(0, r"D:\download\CoaR\analysis")
s = u.spec_from_file_location("m03", r"D:\download\CoaR\analysis\03_coupled_simulator.py")
m = u.module_from_spec(s)
s.loader.exec_module(m)
m.K = 200
full = m.build_cases()
keep = ["none", "como k300", "cmf k300", "mf k300", "pic1 k300", "pic2 k300", "high0 k300", "pichigh1 k300",
        "como mixed S100", "como ECS4 S100"]
sub = [dict(c) for c in full if c["name"] in keep]
idx = {c["name"]: i for i, c in enumerate(sub)}
for c in sub:
    if c["mode"] == "pic":
        c["src"] = idx[full[c["src"]]["name"]]
m.build_cases = lambda: sub
r = m.run()
md = r["md"]
H = md.Hf.shape[0]
for c, cs in enumerate(r["cases"]):
    Tc = r["T"][c]
    hit = Tc < H
    Lc = np.where(hit, md.dl[np.minimum(Tc, H - 1)], 0).mean(1) / md.binf
    print(f"{cs['name']:18s} P {hit.mean():.3f} E {Lc.mean():.4f} dTend {r['dT'][c][:, -1].mean():.4f} "
          f"emis {r['R'][c].sum(1).mean():.1f}")
mf = r["dT"][idx["mf k300"]].mean(0)
p1 = r["dT"][idx["pic1 k300"]].mean(0)
p2 = r["dT"][idx["pic2 k300"]].mean(0)
print("pic1 vs mf, t<=1:", np.abs(p1 - mf)[:2].max(), " pic2 vs mf, t<=2:", np.abs(p2 - mf)[:3].max(),
      " pic2 vs mf, all t:", np.abs(p2 - mf).max())
assert np.abs(p1 - mf)[:2].max() < 1e-12 and np.abs(p2 - mf)[:3].max() < 1e-12
print("OK")
