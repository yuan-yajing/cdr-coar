"""08c - The retrospective buffer test of 08a with the history versions (cox_hist) under the fire-temperature
convention lag, the article's convention since 2026-12-14. 08a_retro_buffer.py is loaded and run
unchanged except for the hazard of cox_hist fire:
  fits      out/m1lag_<ev_fire|sev_fire>_hist[_<last>] (36_cox_hist_fit_lag.R; rolling refits 2010-2021 by
            08c_fits_lag.ps1, 2015 and 2022 from 36), in place of 05b's m1_<resp>_hist[_<last>]
  data      fire's tclim, treg, tloc are the booking-weighted columns tclim_L, treg_L, tloc_L of
            out/m1_pacific_hist_lag.csv (36 prepare): tclim_L as the cell's static value, treg_L and tloc_L as the
            replayed weather of the training years
  other     other disturbance of cox_hist, and every other hazard model, as in 08a (cur)
The draws are 08a's (seed 808, drawn in the same order; the hazards consume no random numbers).
Checks (they can fail): (1) tclim_L is constant within each cell, and the cur columns treg, tloc of
m1_pacific_hist_lag.csv equal 08a's replay weather (m1_pacific.csv) for every cell and year; (2) every line of the
output that does not involve cox_hist equals 08a's out/08a_retro_buffer.txt: the score rows of all other versions in
the three blocks, the other columns of the predicted-mean and buffer tables, the header lines (the first line and the
run time excepted).
Usage: python -E -P 08c_retro_hist_lag.py   (after 08c_fits_lag.ps1)
Output: out/08c_retro_hist_lag.txt, .npz
"""
import builtins
import importlib.util
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = r"D:\download\CoaR\out"
WRITES = {"08a_retro_buffer.txt": "08c_retro_hist_lag.txt", "08a_retro_buffer.npz": "08c_retro_hist_lag.npz"}


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


m08 = load("m08", os.path.join(HERE, "08a_retro_buffer.py"))
m05 = m08.m05


def lag_inputs():
    """tclim_L per cell, treg_L and tloc_L as (cell, year) arrays; check (1)."""
    d = pd.read_csv(os.path.join(OUT, "m1_pacific_hist_lag.csv"), float_precision="round_trip")
    g = d.groupby("cell")["tclim_L"]
    if not np.all(g.max() == g.min()):
        raise RuntimeError("check (1): tclim_L varies within a cell")
    cur = pd.read_csv(os.path.join(OUT, "m1_pacific.csv"), float_precision="round_trip")
    WL = {}
    for v in ("treg", "tloc"):
        a = cur.pivot(index="cell", columns="year", values=v).sort_index()
        b = d.pivot(index="cell", columns="year", values=v).sort_index()
        if not (a.index.equals(b.index) and a.columns.equals(b.columns) and np.array_equal(a.values, b.values)):
            raise RuntimeError(f"check (1): cur {v} of m1_pacific_hist_lag.csv differs from m1_pacific.csv")
        WL[v] = d.pivot(index="cell", columns="year", values=v + "_L").sort_index().values
    return g.first().sort_index(), WL


TCL, WL = lag_inputs()
BASE_TERMS, BASE_HAZARDS = m08.terms, m08.hazards
LAGFIRE = [False]
USED = set()


def terms(model, resp, last):
    """08a's terms; for cox_hist fire inside the lag pass, the lag fit (36_cox_hist_fit_lag.R)."""
    if not (LAGFIRE[0] and model == "cox_hist" and resp.endswith("_fire")):
        return BASE_TERMS(model, resp, last)
    t = os.path.join(OUT, f"m1lag_{resp}_hist" + ("" if last == 2022 else f"_{last}"))
    fx = pd.read_csv(t + "_fixed.csv").set_index("name")
    u = pd.read_csv(t + "_u.csv").sort_values("cell").u.values
    ye = pd.read_csv(t + "_year.csv").set_index("year").y
    beta = {v: fx.loc[v, "mean"] for v in fx.index if v in m05.STATIC + m05.WEATHER + m08.ZH}
    shape = fx.loc["Precision-parameter for the Gamma observations", "mean"] if resp.startswith("sev") else np.nan
    USED.add(os.path.basename(t))
    return (fx.loc["b0", "mean"], u, beta, ye), float(shape)


def hazards(model, d, Y, last, W, slope=0.0):
    """08a's hazards; cox_hist fire recomputed with the lag fits, tclim_L and the replayed treg_L, tloc_L."""
    out = BASE_HAZARDS(model, d, Y, last, W, slope)
    if model == "cox_hist":
        dl = d.copy()
        dl["tclim"] = TCL.loc[dl.cell].values
        Wl = dict(W, treg=WL["treg"], tloc=WL["tloc"])
        LAGFIRE[0] = True
        try:
            out["fire"] = BASE_HAZARDS(model, dl, Y, last, Wl, slope)["fire"]
        finally:
            LAGFIRE[0] = False
    return out


def write_path(path):
    base = os.path.basename(path)
    if base not in WRITES:
        raise RuntimeError(f"unexpected write {path}")
    return os.path.join(OUT, WRITES[base])


def ropen(path, mode="r", *a, **kw):
    if isinstance(path, (str, os.PathLike)) and any(c in mode for c in "wax+"):
        path = write_path(path)
    return builtins.open(path, mode, *a, **kw)


class NP:
    def __getattr__(self, k):
        v = getattr(np, k)
        setattr(self, k, v)
        return v

    def savez_compressed(self, path, *a, **kw):
        return np.savez_compressed(write_path(path), *a, **kw)


def compare():
    """Check (2): lines without cox_hist equal 08a's."""
    a = open(os.path.join(OUT, "08a_retro_buffer.txt"), encoding="utf-8").read().split("\n")
    b = open(os.path.join(OUT, "08c_retro_hist_lag.txt"), encoding="utf-8").read().split("\n")
    if len(a) != len(b):
        raise RuntimeError(f"check (2): {len(a)} vs {len(b)} lines")
    hist_cols = [2 + i for i, v in enumerate(m08.VARIANTS) if v[1] == "cox_hist"]
    sec, bad, n = None, [], 0
    for i, (x, y) in enumerate(zip(a, b)):
        if x.startswith("  year  observed"):
            sec = "mean"
        elif x.startswith("95% buffers by year"):
            sec = "buf"
        elif not x.startswith("  "):
            sec = None
        if i == 0 or x.startswith("run time"):
            continue
        u, w = x.split(), y.split()
        if x.startswith("  hist "):
            continue
        if sec == "mean" and u and u[0].isdigit():
            u, w = u[:4] + u[5:], w[:4] + w[5:]
        elif sec == "buf" and u and u[0].isdigit():
            u = [t for k, t in enumerate(u) if k not in hist_cols]
            w = [t for k, t in enumerate(w) if k not in hist_cols]
        n += 1
        if u != w:
            bad.append((i + 1, x, y))
    return n, bad


def main():
    m08.terms, m08.hazards = terms, hazards
    m08.open, m08.np = ropen, NP()
    m08.__doc__ = ("08c - 08a's retrospective buffer test with the history versions (cox_hist fire) under the "
                   "lag convention\n" + m08.__doc__)
    m08.main()
    exp = {f"m1lag_{r}_hist" + ("" if y == 2022 else f"_{y}") for r in ("ev_fire", "sev_fire") for y in range(2010, 2023)}
    L = [f"lag fits used: {len(USED)} (expected {len(exp)}, missing {sorted(exp - USED)}, other {sorted(USED - exp)})"]
    n, bad = compare()
    L.append("check (1) tclim_L constant per cell; cur treg, tloc of m1_pacific_hist_lag.csv = m1_pacific.csv: PASS")
    L.append(f"check (2) {n} lines without cox_hist equal 08a's: " + ("PASS" if not bad and USED == exp else
                                                                       f"FAIL ({len(bad)} lines differ)"))
    for i, x, y in bad[:10]:
        L += [f"  line {i}:", "    08a " + x, "    08c " + y]
    L += ["", "history versions, cur (08a) and lag (08c), first block (test 2011-2022):"]
    b = [l.rstrip("\n") for l in open(os.path.join(OUT, "08c_retro_hist_lag.txt"), encoding="utf-8")]
    for name in [v[0] for v in m08.VARIANTS if v[1] == "cox_hist"]:
        L.append("  cur " + next(l for l in open(os.path.join(OUT, "08a_retro_buffer.txt"), encoding="utf-8")
                                 if l.startswith(f"  {name} ")).rstrip("\n"))
        L.append("  lag " + next(l for l in b if l.startswith(f"  {name} ")))
    txt = "\n".join(L)
    print(txt)
    with builtins.open(os.path.join(OUT, "08c_retro_hist_lag.txt"), "a", encoding="utf-8") as f:
        f.write("\n" + txt + "\n")
    if bad or USED != exp:
        sys.exit(1)


if __name__ == "__main__":
    main()
