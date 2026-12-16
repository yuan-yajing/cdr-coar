"""44d - Post-fire regrowth of the afforestation contract in south-east Australia and the Mediterranean: 35b's method
on the two other fire regions, convention lag. Nothing existing is edited; 35b's tables() and
engine() are used unchanged.

Recovered fractions U(a) (35b's, with ref. 29's regional curves in place of the North American one):
  Lee r 1%, 2%, 4%   U = 1 - (1 - r)^a (swept, not estimated; 2% is Lee's California value)
  Lee r 2%, failure 0.5   regeneration fails at half of the events (swept)
  Zang <region>      ref. 29, Table 1: Australia (broadleaf evergreen) H = 18.01 - 15.58 exp(-0.1498 a) m,
                     AGB = 0.0353 H^2.1506; Europe (used for every Mediterranean cell; the vegetation type of the
                     Europe row of Table 1 is 'Boreal (west)', so a boreal curve stands in) H = 35.88 - 32.60
                     exp(-0.0183 a) m, AGB = 0.3538 H^1.2103. U = (AGB(a) - AGB(0)) / (AGB_ref - AGB(0)), capped at 1,
                     AGB_ref at the pooled mean canopy height of 2000 of the region's tree pixels (44c), the region-wide
                     counterpart of the authors' per-pixel reference (the 2000 forest height). The age-height curves
                     were fitted on stands up to 20 years old; their values beyond that are extrapolations.
Responses (lag; 30b's regional inputs, no bound, SSP3-7.0): process, space-for-time, interannual, detrended,
trend-implied. Engine: 35b's (every event kept; 34_common.engine_many's random numbers, seed 131, K 4000).
Checks (35b's): (1) the grid reproduces the contract's dl within 1e-4 relative; (2) without regrowth the losses equal
30b's exactly (process, interannual); (3) with instant recovery every loss is 0 within 1e-3 of the contracted cooling;
and (4) 44c's check passed.
Usage: python -E -P 44d_region_regrowth.py <region>
Output: out/44d_regrowth_<region>.txt, .npz
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
b35 = __import__("importlib").import_module("35b_regrowth")
c34, OUT = b35.c34, b35.OUT
CURVE = {"se_australia": ("Zang Australia", 18.01, 15.58, 0.1498, 0.0353, 2.1506),
         "mediterranean": ("Zang Europe", 35.88, 32.60, 0.0183, 0.3538, 1.2103)}
RESP = ("space-for-time", "interannual", "detrended", "trend-implied")
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def U_zang(region, href):
    _, hinf, dh, k, c, e = CURVE[region]
    h = lambda t: hinf - dh * np.exp(-k * t)
    agb = lambda x: c * x ** e
    return lambda a: np.clip((agb(h(a)) - agb(h(0))) / (agb(href) - agb(h(0))), 0, 1)


def main():
    t0 = time.time()
    region = sys.argv[1]
    say(__doc__.split("\n")[0])
    t44 = open(os.path.join(OUT, "44c_glclu_height.txt"), encoding="utf-8").read()
    ok4 = "\ncheck: PASS\n" in t44
    z = np.load(os.path.join(OUT, "44c_glclu_height.npz"))
    href = float(z[f"{region}|h_sum"].sum() / z[f"{region}|n_tree"].sum())
    zn = CURVE[region][0]
    I = c34.inputs(region)
    H = len(I["dl"])
    Psi = I["m90"].Psi
    Ufs = {"Lee r 1%": b35.U_lee(0.01), "Lee r 2%": b35.U_lee(0.02), "Lee r 4%": b35.U_lee(0.04),
           zn: U_zang(region, href), "Lee r 2%, failure 0.5": b35.U_lee(0.02), "instant (check)": None}
    fail = {v: (0.5 if "failure" in v else 0.0) for v in Ufs}
    J, dl_grid = b35.tables(Ufs, H, Psi)
    d1 = float(np.max(np.abs(dl_grid / I["dl"] - 1)))
    ok1 = d1 < 1e-4
    say(f"{region}: {len(I['lat']):,} cells; reference height (44c, pooled 2000 canopy height) {href:.2f} m; "
        f"44c check passed {ok4}")
    say(f"check (1) grid dl vs the contract's: max relative difference {d1:.1e} -> {'PASS' if ok1 else 'FAIL'}")
    for v, U in Ufs.items():
        if U is not None:
            say(f"  U {v:22s}: a = 5 / 10 / 20 / 28 / 50 yr: "
                + " / ".join(f"{float(U(np.array(a))):.2f}" for a in (5, 10, 20, 28, 50)))
    ref = np.load(os.path.join(OUT, "30b_century_region.npz"))
    rb, ro = I["base"]["no floor"], I["base_o"]
    resp = [("process", (I["fn"], I["ff"]))] + [(nm, tuple(ref[f"mult|{region}|lag_{nm}"])) for nm in RESP]
    cases = [(rb, ro, a, b) for _, (a, b) in resp]
    out = b35.engine(I, cases, J, fail)
    ok2 = (np.array_equal(out[0][0]["none"], ref[f"Lc|{region}|no floor|-|process"])
           and np.array_equal(out[2][0]["none"], ref[f"Lc|{region}|no floor|lag|interannual"]))
    d3 = max(float(np.max(np.abs(o[0]["instant (check)"]))) for o in out)
    ok3 = d3 < 1e-3
    say("")
    say(f"  {'response (lag)':28s} {'P(rev)':>6s} {'events/cell':>11s} | CoaR95 by regrowth: " + " | ".join(
        ["none"] + [v for v in Ufs if v != "instant (check)"]))
    for (nm, _), (res, p, ne) in zip(resp, out):
        q = {v: c34.coar(x) for v, x in res.items()}
        say(f"  {nm:28s} {p:6.3f} {ne.mean():11.2f} | {q['none']:.4f} | " + " | ".join(
            f"{q[v]:.4f} ({100 * (q[v] / q['none'] - 1):+.1f}%)" for v in Ufs if v != "instant (check)"))
    say("")
    say("  E[L] by regrowth: " + "; ".join(f"{nm}: " + ", ".join(f"{v} {res[v].mean():.3f}" for v in ["none", "Lee r 2%", zn])
                                        for (nm, _), (res, _, _) in zip(resp, out)))
    say("")
    say(f"check (2) no regrowth reproduces 30b's Lc (process, lag interannual) exactly: {'PASS' if ok2 else 'FAIL'}")
    say(f"check (3) instant recovery leaves no loss: max |L| {d3:.1e} -> {'PASS' if ok3 else 'FAIL'}")
    say(f"check (4) 44c's check: {'PASS' if ok4 else 'FAIL'}")
    ok = ok1 and ok2 and ok3 and ok4
    say("checks: " + ("PASS" if ok else "FAIL -- do not use"))
    say(f"run time {time.time() - t0:.0f} s")
    np.savez(os.path.join(OUT, f"44d_regrowth_{region}.npz"), href=href,
             **{f"Lc|{nm}|{v}": x for (nm, _), (res, _, _) in zip(resp, out) for v, x in res.items()})
    with open(os.path.join(OUT, f"44d_regrowth_{region}.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
