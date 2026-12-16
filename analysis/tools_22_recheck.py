"""Re-run 22's check() on the saved results, without re-running the simulation.

Why: the wording of 22_ratio_sensitivity.check() was corrected after the full-K run had already started, so
out/22_ratio_sensitivity.txt carries the old summary while the numbers in the .npz are the full-K ones. This
rebuilds the table and the checks from the .npz and rewrites the .txt, so the two cannot disagree.
Usage: python -E -P tools_22_recheck.py
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("COAR_GMAX", "6.0")

spec = importlib.util.spec_from_file_location("m22", os.path.join(HERE, "22_ratio_sensitivity.py"))
m22 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m22)                      # defines check() and loads 07 without running main()
cc = m22.cc

z = np.load(os.path.join(cc.OUT, "22_ratio_sensitivity.npz"))
keys = ("S", "ratio", "b_fire", "dT", "dT95", "CoES_ex", "CoES_cp", "viol", "euler", "excess")
recs = [{k: float(z[k][i]) for k in keys} for i in range(len(z["S"]))]
labels = [lab for _, lab in m22.RATIOS]
for i, r in enumerate(recs):
    r["label"] = labels[i % len(labels)]
    r["tilt"] = np.nan                             # filled from the table text below; never faked to a pass
base = {r["S"]: r["CoES_cp"] for r in recs if r["label"] == "article"}
Cb = 189.24

old = open(os.path.join(cc.OUT, "22_ratio_sensitivity.txt"), encoding="utf-8").read().split("\nChecks")[0]
# The tilt is printed in the table but not stored in the .npz, so read it back from the run's own table rather
# than assuming it passed: column order is  case ratio b_fire | S dT2120 p95 tilt | ...
tilts = [float(ln.split("|")[1].split()[3]) for ln in old.split("\n")
         if ln.startswith("  ") and "|" in ln and any(ln.strip().startswith(l) for l in labels)]
if len(tilts) != len(recs):
    raise SystemExit(f"read {len(tilts)} tilt values for {len(recs)} records; refusing to guess")
for r, t in zip(recs, tilts):
    r["tilt"] = t
out = old.rstrip("\n") + "\n" + "\n".join(m22.check(recs, base, Cb)) + "\n"
open(os.path.join(cc.OUT, "22_ratio_sensitivity.txt"), "w", encoding="utf-8").write(out)
print(out[out.index("Checks"):])
