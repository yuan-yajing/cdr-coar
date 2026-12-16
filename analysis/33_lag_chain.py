"""33 - The article's fire chain under the lag (booking-weighted) temperature convention: a trial run.
Nothing existing is edited and no existing output is overwritten.

Why. 25b measured from dated fire perimeters that 31.1% of the pilot's fire loss booked in GFC year G comes from
the fire season that ended in G-1; the article's M1 (04b-04d) uses only the season ending in G ('cur'). The
decision of 2026-12-14 (written before any M1 result) makes the booking-weighted temperature ('lag') the
main convention for fire; other disturbance keeps cur (no dated records exist to measure its booking).

Where the convention enters, and what replaces it here (nothing else changes):
  per K global fire sensitivity  04d m1_b.json f, f_detr -> the 26c pilot lag fits (total, detrended), times the
                                 same ratio_rg; o (other disturbance) unchanged
  coupling                       04e (03 with COAR_B) and 07, 07b (SENS_OBS) -> lag f, f_detr
  century multipliers            09 mult_*, Lc_* -> 30b pilot lag (30a fits, 09's engine, seeds and floor)
  fuel ceilings                  10 (reads 09's multipliers) -> lag multipliers
  portfolio under warming        11 (reads 09's multipliers, 07's budgets) -> lag
  retrospective test             09 part A -> 32b (already run; 2011-2022 only, no 2023-25 holdout)
How. Each original script is loaded and run unchanged. The wrapper only (a) replaces 07's SENS_OBS, (b) redirects
the reads of 09_warming_hazard.npz (and 07b's 07_portfolio.npz) to the lag files, and (c) redirects every write to
a name containing '_lag', so no existing output can be overwritten.
G_MAX (07's candidate-event bound; exact while the largest hazard tilt stays below it) is raised because the lag
sensitivity tilts the hazard more: 07 from 6 to 10, 07b from 20 to 50. The scripts print a WARNING if it is
still exceeded. Raising it stores more candidates from the same draws, so results below the bound are unchanged
(checked in mode compare: the process rows must equal the cur run's).
Interface checks (mode inputs): (1) the cur elasticities recomputed from the 26c pilot cur fits equal m1_b.json's
f and f_detr within 0.05 posterior sd (26c refits the article's data on the article's mesh; 0.05 sd is the
INLA reproducibility bound of 30b); (2) 30b's pilot process case equals 09's Lc_process exactly.
Usage: python -E -P 33_lag_chain.py inputs | 07 | 07e | 07b | 10 | 11e | 11   (11 = illustrative inputs, added after
the first runs because the article also quotes its regret)
Output: out/m1_b_lag.json, out/09_warming_hazard_lag.npz, out/33_lag_inputs.txt; and the original scripts' outputs
with '_lag' in the name. 04e's coupling runs are in 33_lag_coupling.ps1.
"""
import builtins
import importlib.util
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                      # python -E -P drops the script directory from sys.path
OUT = r"D:\download\CoaR\out"
LAG_B = os.path.join(OUT, "m1_b_lag.json")
LAG_09 = "09_warming_hazard_lag.npz"
GMAX = {"07": "10", "07e": "10", "07b": "50", "10": "1.0", "11e": "1.0", "11": "1.0"}
TAG = {"07": "_lag", "07e": "_evidence_lag", "11e": "_evidence_lag", "11": "_lag"}
TOL_SD = 0.05
FLOOR = "LANDFIRE floor (article)"
CENT = ("interannual", "detrended", "trend-implied", "space-for-time")


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def _write_path(path):
    d, base = os.path.split(os.path.abspath(path))
    if os.path.normcase(d) != os.path.normcase(OUT):
        raise RuntimeError(f"33: write outside {OUT} refused: {path}")
    root, ext = os.path.splitext(base)
    return os.path.join(OUT, base if "_lag" in root else root + "_lag" + ext)


def redirect(mod, reads):
    """Route mod's open() and np.load/np.savez* through the lag rules: reads in `reads` (basename -> basename)
    go to the lag file, every write goes to a '_lag' name."""
    def ropen(path, mode="r", *a, **kw):
        if isinstance(path, (str, os.PathLike)):
            base = os.path.basename(path)
            if any(c in mode for c in "wax+"):
                path = _write_path(path)
            elif base in reads:
                path = os.path.join(OUT, reads[base])
        return builtins.open(path, mode, *a, **kw)

    class NP:
        def __getattr__(self, k):
            v = getattr(np, k)
            setattr(self, k, v)               # cache: later lookups bypass __getattr__
            return v

        def load(self, path, *a, **kw):
            base = os.path.basename(path)
            return np.load(os.path.join(OUT, reads[base]) if base in reads else path, *a, **kw)

        def savez_compressed(self, path, *a, **kw):
            return np.savez_compressed(_write_path(path), *a, **kw)

        def savez(self, path, *a, **kw):
            return np.savez(_write_path(path), *a, **kw)

        def save(self, path, *a, **kw):
            return np.save(_write_path(path), *a, **kw)
    mod.open, mod.np = ropen, NP()
    mod.__doc__ = "[lag convention for fire: 33_lag_chain.py] " + (mod.__doc__ or "")


def lag_b():
    return json.load(open(LAG_B, encoding="utf-8"))


def inputs():
    """m1_b_lag.json (04d's numbers under lag) and 09_warming_hazard_lag.npz (09's century keys from 30b)."""
    import pandas as pd
    import coar_core as cc
    L = [__doc__.split("\n")[0], "", "mode inputs"]
    RF = cc.fire_season()["ratio_rg"]
    b = json.load(open(os.path.join(OUT, "m1_b.json"), encoding="utf-8"))
    d = pd.read_csv(os.path.join(OUT, "m1_pacific.csv"))
    p = d.ev_fire.mean()
    lam = -np.log(1 - p)
    g = lam * (1 - p) / p                     # 04d's frequency-to-rate factor

    def el(conv, spec):
        f = lambda r: pd.read_csv(os.path.join(OUT, f"m1r_pilot_{conv}_{r}_fire_{spec}_fixed.csv")).set_index("name").loc["treg"]
        bf, bs = f("ev"), f("sev")
        return bf["mean"] * g + bs["mean"], float(np.hypot(bf["sd"] * g, bs["sd"]))

    E = {(c, s): el(c, s) for c in ("cur", "lag") for s in ("total", "detrended")}
    ok1 = True
    L.append(f"  ratio_rg {RF:.4f} (m1_b.json {b['ratio_rg']:.4f}); fire event frequency p = {p:.3f}, factor g = {g:.3f}")
    L.append(f"  {'conv':4s} {'spec':9s} {'per K regional':>15s} {'sd':>6s} {'per K global':>12s} | check vs m1_b.json")
    for (c, s), (e, sd) in E.items():
        line = f"  {c:4s} {s:9s} {e:+15.4f} {sd:6.3f} {RF * e:+12.4f}"
        if c == "cur":
            art = b["f" if s == "total" else "f_detr"] / b["ratio_rg"]
            dev = abs(e - art) / sd
            ok1 &= dev <= TOL_SD
            line += f" | article {art:+.4f}, difference {dev:.3f} sd"
        L.append(line)
    L.append(f"  (1) cur elasticities of the 26c refits vs the article's 04d: {'PASS' if ok1 else 'FAIL'} (tolerance {TOL_SD} sd)")
    nb = {"f": RF * E[("lag", "total")][0], "o": b["o"], "f_detr": RF * E[("lag", "detrended")][0], "ratio_rg": RF,
          "convention": "fire lag (25b booking weights, 26c pilot fits); other cur (unchanged from m1_b.json)"}
    json.dump(nb, open(LAG_B, "w", encoding="utf-8"))
    L.append(f"  written m1_b_lag.json: fire {nb['f']:.4f} (cur {b['f']:.4f}), fire detrended {nb['f_detr']:.4f} "
             f"(cur {b['f_detr']:.4f}), other {nb['o']:.4f} (unchanged)")

    z = np.load(os.path.join(OUT, "30b_century_region.npz"))
    z9 = np.load(os.path.join(OUT, "09_warming_hazard.npz"))
    proc = z[f"Lc|pilot|{FLOOR}|-|process"]
    ok2 = bool(np.array_equal(proc, z9["Lc_process"]))
    L.append(f"  (2) 30b pilot process case vs 09's Lc_process: {'PASS (identical)' if ok2 else 'FAIL'}")
    out = {"Lc_process": proc}
    L += ["", f"  century, LANDFIRE floor (article): 2080s fire multiplier median and CoaR95",
          f"  {'response':16s} {'09 (article)':>22s} {'30b cur':>22s} {'30b lag':>22s}"]
    q = lambda x: float(np.quantile(x, 0.95))
    for nm in CENT:
        out[f"mult_{nm}"] = z[f"mult|pilot|lag_{nm}"]
        out[f"Lc_{nm}"] = z[f"Lc|pilot|{FLOOR}|lag|{nm}"]
        cells = [(np.median(z9[f"mult_{nm}"][1]), q(z9[f"Lc_{nm}"])),
                 (np.median(z[f"mult|pilot|cur_{nm}"][1]), q(z[f"Lc|pilot|{FLOOR}|cur|{nm}"])),
                 (np.median(out[f"mult_{nm}"][1]), q(out[f"Lc_{nm}"]))]
        L.append(f"  {nm:16s} " + " ".join(f"{m:10.2f} {c:10.4f} " for m, c in cells))
    L.append(f"  process          {'':10s} {q(proc):10.4f}")
    np.savez_compressed(os.path.join(OUT, LAG_09), **out)
    L.append(f"  written {LAG_09}: mult_* and Lc_* of 09's century part under lag (no retrospective Q_*: see 32b)")
    L.append("  interface checks: " + ("PASS" if ok1 and ok2 else "FAIL"))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "33_lag_inputs.txt"), "w", encoding="utf-8").write(txt + "\n")
    if not (ok1 and ok2):
        sys.exit(1)


def wrap_evidence(m07, here):
    """13_evidence_rerun.wrap, restated: replace the soil and geological inputs of 07's build() (seeds of 12)."""
    m12 = load("m12", os.path.join(here, "12_soil_geo_evidence.py"))
    orig = m07.build

    def build():
        W = orig()
        W.Ts = m12.soil_exit(W, seed=1201, **m12.SOIL["S2"])
        W.geo_short, W.geo_loss = m12.geo_inputs(W, "onshore WR", True, 1211)
        print("evidence inputs: soil S2, geological G2", flush=True)
        return W
    m07.build = build


def run(part):
    os.environ["COAR_GMAX"] = GMAX[part]
    if part in TAG:
        os.environ["COAR_TAG"] = TAG[part]
    else:
        os.environ.pop("COAR_TAG", None)
    sens = (float(lag_b()["f"]), 0.29)        # 07's SENS_OBS: fire (lag), other (process), per K global
    reads = {"09_warming_hazard.npz": LAG_09}
    if part in ("07", "07e"):
        m = load("m07", os.path.join(HERE, "07_portfolio.py"))
        if part == "07e":
            wrap_evidence(m, HERE)
        m07 = m
    elif part == "07b":
        m = load("m07b", os.path.join(HERE, "07b_convexity.py"))
        reads["07_portfolio.npz"] = "07_portfolio_lag.npz"
        m07 = m.m07
    elif part == "10":
        m = load("m10", os.path.join(HERE, "10_saturating.py"))
        m07 = None
    elif part in ("11e", "11"):
        m = load("m11", os.path.join(HERE, "11_portfolio_warming.py"))
        if part == "11e":
            wrap_evidence(m.m07, HERE)
        m07 = m.m07
        redirect(m.m10, reads)
    else:
        raise SystemExit(__doc__)
    if m07 is not None:
        m07.SENS_OBS = sens
        if m07 is not m:
            redirect(m07, reads)
        print(f"33 {part}: SENS_OBS = {sens}, G_MAX = {m07.G_MAX}, COAR_TAG = {os.environ.get('COAR_TAG', '')!r}", flush=True)
    redirect(m, reads)
    m.main()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    inputs() if sys.argv[1] == "inputs" else run(sys.argv[1])
