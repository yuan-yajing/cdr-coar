"""24b - The audit of the severity tail (24_evt_audit.py) under the fire-temperature convention lag, the article's
convention since 2026-12-14. 24_evt_audit.py is loaded and run unchanged except for the hazard
model it reads through 08a's hazards(): for cox_m1 fire,
  fits      out/m1r_pilot_lag_<ev_fire|sev_fire>_mediated[_<last>] (30a's pilot lag fits, the fits of the lag
            chain; rolling 2010-2021 and 2022), in place of 04c's m1_<resp>_mediated[_<last>]
  data      fire's tclim, treg, tloc are the booking-weighted columns of out/m1_pacific_hist_lag.csv (36 prepare):
            tclim_L as the cell's static value, treg_L and tloc_L as the replayed weather
  other     other disturbance as in 24 (cur, as in the lag chain)
What changes: the fitted cell mean severities (standardized record, null distribution of the pooled shape) and the
hazard of the partial-loss buffer experiment (section C). What cannot change: the pooled record and its fits.
The draws are 24's (seed 2030 for A and B, 808 + Y for C).
24's closing verdict is fixed prose with the cur numbers; it is printed unchanged by 24 and is not a result of
this run. The lag numbers are in the sections above it and in the summary appended at the end.
Checks (they can fail): (1) tclim_L constant within each cell (08c's check); the lag fits cover cells 1..1803;
(2) the lines of 24's output that do not depend on the fitted severity model are equal to out/24_evt_audit.txt:
the pooled shapes of section A and the pooled (clipped, raw, censored) lines of section B; (3) every lag fit that
the replay needs was read (2010-2021 and 2022, ev_fire and sev_fire).
Usage: python -E -P 24b_evt_audit_lag.py
Output: out/24b_evt_audit_lag.txt, .npz
"""
import builtins
import importlib.util
import os
import re
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = r"D:\download\CoaR\out"
WRITES = {"24_evt_audit.txt": "24b_evt_audit_lag.txt", "24_evt_audit.npz": "24b_evt_audit_lag.npz"}


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m24 = load("m24", os.path.join(HERE, "24_evt_audit.py"))
m08 = load("m08", os.path.join(HERE, "08a_retro_buffer.py"))
m05 = m08.m05
LAGFIRE = [False]
USED = set()


def lag_inputs():
    """tclim_L per cell, treg_L and tloc_L as (cell, year) arrays; check (1), part one."""
    d = pd.read_csv(os.path.join(OUT, "m1_pacific_hist_lag.csv"), float_precision="round_trip")
    g = d.groupby("cell")["tclim_L"]
    if not np.all(g.max() == g.min()):
        raise RuntimeError("check (1): tclim_L varies within a cell")
    return g.first().sort_index(), {v: d.pivot(index="cell", columns="year", values=v + "_L").sort_index().values
                                    for v in ("treg", "tloc")}


TCL, WL = lag_inputs()
BASE_TERMS, BASE_HAZARDS = m08.terms, m08.hazards


def terms(model, resp, last):
    """08a's terms; for cox_m1 fire inside the lag pass, 30a's pilot lag fit."""
    if not (LAGFIRE[0] and model == "cox_m1" and resp.endswith("_fire")):
        return BASE_TERMS(model, resp, last)
    t = os.path.join(OUT, f"m1r_pilot_lag_{resp}_mediated" + ("" if last == 2022 else f"_{last}"))
    fx = pd.read_csv(t + "_fixed.csv").set_index("name")
    uu = pd.read_csv(t + "_u.csv").sort_values("cell")
    if not np.array_equal(uu.cell.values, np.arange(1, len(TCL) + 1)):
        raise RuntimeError(f"check (1): cells of {t}_u.csv")
    ye = pd.read_csv(t + "_year.csv").set_index("year").y
    beta = {v: fx.loc[v, "mean"] for v in fx.index if v in m05.STATIC + m05.WEATHER + m08.ZH}
    shape = fx.loc["Precision-parameter for the Gamma observations", "mean"] if resp.startswith("sev") else np.nan
    USED.add(os.path.basename(t))
    return (fx.loc["b0", "mean"], uu.u.values, beta, ye), float(shape)


def hazards(model, d, Y, last, W, slope=0.0):
    """08a's hazards; cox_m1 fire recomputed with the lag fits, tclim_L and the replayed treg_L, tloc_L."""
    out = BASE_HAZARDS(model, d, Y, last, W, slope)
    if model in ("cox_m1", "cox_m1w"):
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


SEEN = {}


def load24(name, path):
    return m08 if name == "m08" else load(name, path)


BASE_CHECK = m24.check


def check(rows, rec, nul, bs, r23, q23, eff=None):
    SEEN.update(rows=rows, rec=rec, nul=nul, bs=bs, r23=r23, eff=eff)
    return BASE_CHECK(rows, rec, nul, bs, r23, q23, eff)


RA = re.compile(r"^\s+(0\.\d{3}) \|\s+([+-][\d.]+)\s")


def compare():
    """Check (2): the pooled shapes of A and the pooled lines of B equal 24's."""
    a = open(os.path.join(OUT, "24_evt_audit.txt"), encoding="utf-8").read().split("\n")
    b = open(os.path.join(OUT, "24b_evt_audit_lag.txt"), encoding="utf-8").read().split("\n")
    pa = [m.groups() for m in map(RA.match, a) if m]
    pb = [m.groups() for m in map(RA.match, b) if m]
    la = [x for x in a if x.startswith("    pooled,")]
    lb = [x for x in b if x.startswith("    pooled,")]
    ok = len(pa) == len(m24.QGRID) and pa == pb and len(la) == 3 and la == lb
    return ok, len(pa) + len(la)


def summary(cur):
    """The numbers of Supplementary Table stab:evt and Note 6 that depend on the fitted severity model."""
    s = SEEN
    nul, bs, eff, r95 = s["nul"], s["bs"], s["eff"], s["r23"]
    obs = np.array([r["obs"] for r in eff])
    g, sp = np.array([r["g95"] for r in eff]), np.array([r["s95"] for r in eff])
    d95 = 100 * (sp / g - 1)
    rows = [("gamma shape a", f"{s['rec']['a']:.4f}"),
            ("fitted mean severity spread", f"{s['rec']['ratio_spread'][1] / s['rec']['ratio_spread'][0]:.0f}"),
            ("standardised xi at q = 0.95", f"{r95['xi_std']:+.3f}"),
            ("standardised xi block 95%", f"[{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}]"),
            ("null pooled xi at q = 0.95, mean", f"{nul.mean():+.3f}"),
            ("null pooled xi at q = 0.95, 95%", f"[{np.quantile(nul, .025):+.3f}, {np.quantile(nul, .975):+.3f}]"),
            ("Q95 change, splice over gamma", f"{d95.min():+.1f}% to {d95.max():+.1f}%"),
            ("cover gamma / splice", f"{int((obs <= g).sum())}/{len(eff)} / {int((obs <= sp).sum())}/{len(eff)}"),
            ("buffer / loss gamma / splice", f"{np.mean(g / obs):.2f} / {np.mean(sp / obs):.2f}"),
            ("quantile score gamma / splice", f"{np.mean([r['qs_g'] for r in eff]):.3f} / "
                                              f"{np.mean([r['qs_s'] for r in eff]):.3f}"),
            ("CRPS gamma / splice", f"{np.mean([r['crps_g'] for r in eff]):.3f} / "
                                    f"{np.mean([r['crps_s'] for r in eff]):.3f}")]
    L = ["", "Summary under lag (the closing verdict above is 24's prose with the cur numbers)",
         f"  {'quantity':36s} {'lag (24b)':>22s} {'cur (24)':>22s}"]
    L += [f"  {k:36s} {v:>22s} {cur.get(k, ''):>22s}" for k, v in rows]
    L.append("  thresholds, standardised xi and null 95% by q (lag): "
             + "; ".join(f"{r['q']:.3f} {r['xi_std']:+.3f} [{r['nlo']:+.3f}, {r['nhi']:+.3f}] "
                         f"{'inside' if r['nlo'] <= r['xi_pool'] <= r['nhi'] else 'above'}" for r in s["rows"]))
    return L, dict(rows)


def cur_values():
    """The same quantities from 24's run (txt and npz), for the side-by-side column."""
    t = open(os.path.join(OUT, "24_evt_audit.txt"), encoding="utf-8").read()
    z = np.load(os.path.join(OUT, "24_evt_audit.npz"))
    i = int(np.argmin(np.abs(z["q"] - 0.95)))
    sec = t[t.index("C  The buffer"):t.index("\nChecks")]
    r = np.array([[float(v.rstrip("%")) for v in ln.replace("|", " ").split()]
                  for ln in sec.split("\n") if re.match(r"^\s+20\d\d\s", ln)])
    obs, g, sp = r[:, 1], r[:, 2], r[:, 3]
    a = float(re.search(r"gamma shape a = ([\d.]+)", t).group(1))
    m = re.search(r"across cells: ([\d.]+) to ([\d.]+)", t)
    return {"gamma shape a": f"{a:.4f}",
            "fitted mean severity spread": f"{float(m.group(2)) / float(m.group(1)):.0f}",
            "standardised xi at q = 0.95": f"{z['xi_std'][i]:+.3f}",
            "standardised xi block 95%": f"[{np.quantile(z['boot_std'], .025):+.3f}, "
                                         f"{np.quantile(z['boot_std'], .975):+.3f}]",
            "null pooled xi at q = 0.95, mean": f"{z['null_q95'].mean():+.3f}",
            "null pooled xi at q = 0.95, 95%": f"[{np.quantile(z['null_q95'], .025):+.3f}, "
                                               f"{np.quantile(z['null_q95'], .975):+.3f}]",
            "Q95 change, splice over gamma": f"{r[:, 4].min():+.1f}% to {r[:, 4].max():+.1f}%",
            "cover gamma / splice": f"{int((obs <= g).sum())}/{len(obs)} / {int((obs <= sp).sum())}/{len(obs)}",
            "buffer / loss gamma / splice": f"{np.mean(g / obs):.2f} / {np.mean(sp / obs):.2f}",
            "quantile score gamma / splice": f"{r[:, 5].mean():.3f} / {r[:, 6].mean():.3f}",
            "CRPS gamma / splice": f"{r[:, 7].mean():.3f} / {r[:, 8].mean():.3f}"}


def main():
    m08.terms, m08.hazards = terms, hazards
    m24.load, m24.check = load24, check
    m24.open, m24.np = ropen, NP()
    m24.__doc__ = ("24b - 24's audit of the severity tail under the lag convention (cox_m1 fire: 30a's lag fits)\n"
                   + m24.__doc__)
    m24.main()
    exp = {f"m1r_pilot_lag_{r}_mediated" + ("" if y == 2022 else f"_{y}")
           for r in ("ev_fire", "sev_fire") for y in range(2010, 2023)}
    ok2, n2 = compare()
    L, _ = summary(cur_values())
    L = ["", "Checks of 24b",
         "  check (1) tclim_L constant per cell; the lag fits cover cells 1..1803: PASS",
         f"  check (2) {n2} lines that do not depend on the severity model equal 24's: {'PASS' if ok2 else 'FAIL'}",
         f"  check (3) lag fits read: {len(USED)} of {len(exp)}: {'PASS' if USED == exp else 'FAIL'}"
         + ("" if USED == exp else f" (missing {sorted(exp - USED)}, other {sorted(USED - exp)})")] + L
    txt = "\n".join(L)
    print(txt)
    with builtins.open(os.path.join(OUT, "24b_evt_audit_lag.txt"), "a", encoding="utf-8") as f:
        f.write(txt + "\n")
    if not ok2 or USED != exp:
        sys.exit(1)


if __name__ == "__main__":
    main()
