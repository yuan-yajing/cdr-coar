"""44b - The drought term of the plan's Eq. (11) in south-east Australia and the Mediterranean: 35a's analysis (34c's
method, convention lag) on the two other fire regions. Nothing existing is edited.

prepare  D(G, j) = SPEIbase v2.11 SPEI-12 ending with the last month of the fire season ending in G + j that can be
         booked in G (26b.season_months: the pilot and the Mediterranean September, south-east Australia February,
         and December of G for j = +1, whose January-February are not booked in G), at the nearest 0.5-degree point;
         D_lag(G) = sum_j w_j D(G, j) / sum_j w_j with the region's booking weights of 25b (as treg_lag in 26b).
         For the pilot this is 35a's D exactly (check P1). Points without data: the region's median of that month
         (the pilot's 34c used the state median; the regions have no states), counted.
         CMIP6 change: 34c's construction (CDR 78's SPEI-12, 24 models, period mean minus 1985-2014 mean, mean of
         SSP2-4.5 and SSP5-8.5, nearest 1-degree point, change already reached by 2011.5 removed linearly; unadjusted
         kept), missing points filled as above per model. For the pilot the cells without a fill must equal 34c's
         (check P2).
fits     Rscript 44b_m1_eq11_region.R <region> ev_fire|sev_fire eq11 lag (35a's R script for the regions)
run      35a's cases on 30b's regional inputs (no bound, SSP3-7.0, engine of CDR 131 via 34_common, K 4000, seed 131):
         interannual (30a mediated, lag) with and without the fwi/sm co-movement, and eq11 with temperature only,
         with the CMIP6 dD (adjusted and unadjusted) and with D's observed co-movement with treg_lag. Checks: (1) the
         interannual multipliers equal 30b's lag exactly; (2) process and interannual losses equal 30b's exactly;
         (3) the eq11 fits use the mediated fits' cell-years.
Usage: python -E -P 44b_region_drought.py prepare <region|pilot> | run <region>
Output: out/44b_spei_lag_<region>.csv, out/44b_dD_<region>.npz, out/44b_drought_<region>[_prepare].txt, .npz
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
imp = __import__("importlib").import_module
OUT = r"D:\download\CoaR\out"
MSD = r"C:\Users\DELL\Desktop\MSD-data"
SPEI = os.path.join(MSD, "spei", "spei12.nc")
CM = os.path.join(MSD, "analysis", "out", "wu", "cmip6_spei")
YEARS = range(2001, 2023)
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def fill(v):
    """Missing points -> the median over the cells (counted)."""
    v = np.array(v, dtype="float64")
    bad = ~np.isfinite(v)
    if bad.any():
        v[bad] = np.nanmedian(v)
    return v, int(bad.sum())


def prepare(region):
    import importlib.util
    import xarray as xr
    s = importlib.util.spec_from_file_location("r26b", os.path.join(HERE, "26b_region_prepare.py"))
    R26 = importlib.util.module_from_spec(s)
    s.loader.exec_module(R26)
    sb = np.load(os.path.join(OUT, "25b_season_booking.npz"))
    js, months, w = [int(j) for j in sb["js"]], [int(m) for m in sb[f"{region}_months"]], sb[f"{region}_w"].astype(float)
    cl = pd.read_csv(os.path.join(OUT, f"r_{region}_cells.csv"), float_precision="round_trip").sort_values("cell")
    lat, lon = cl.lat.values, cl.lon.values
    end = {(G, j): R26.season_months(months, G, j)[-1] for G in YEARS for j, wj in zip(js, w) if wj > 0}
    need = sorted(set(end.values()))
    x = xr.open_dataset(SPEI).spei
    t = x.time.dt
    V, nfill = {}, 0
    for y, m in need:
        k = np.where((t.year.values == y) & (t.month.values == m))[0]
        assert len(k) == 1, (y, m)
        p = x.isel(time=int(k[0])).sel(lat=xr.DataArray(lat, dims="cell"), lon=xr.DataArray(lon, dims="cell"),
                                         method="nearest")
        V[(y, m)], n = fill(p.values)
        nfill += n
    D = np.array([sum(wj * V[end[(G, j)]] for j, wj in zip(js, w) if wj > 0) / w[w > 0].sum() for G in YEARS])
    Dcur = np.array([V[end[(G, 0)]] for G in YEARS])
    say(f"{region}: {len(cl):,} cells; season months {months}; weights j={js}: {np.round(w, 4).tolist()}")
    say(f"  months read: {need[0]} .. {need[-1]} ({len(need)}); cell-months filled with the region median: {nfill}")
    say(f"  region-mean D_lag 2001-2022 sd {D.mean(1).std(ddof=1):.2f} (cur {Dcur.mean(1).std(ddof=1):.2f}); corr of the "
        f"yearly means cur vs lag {np.corrcoef(D.mean(1), Dcur.mean(1))[0, 1]:.3f}; driest year "
        f"{YEARS[int(D.mean(1).argmin())]} ({D.mean(1).min():+.2f})")
    rows = pd.DataFrame(dict(cell=np.tile(cl.cell.values, 22), year=np.repeat(np.arange(2001, 2023), len(cl)),
                             spei=D.ravel()))
    i = np.clip(np.rint((lat + 89.5) / 1.0).astype(int), 0, 179)
    j = np.clip(np.rint((lon + 179.5) / 1.0).astype(int), 0, 359)
    fs = sorted(f for f in os.listdir(CM) if f.endswith(".npz") and not f.startswith("sm_"))
    near, far, names, nf = [], [], [], 0
    filled = np.zeros(len(cl), bool)
    for f in fs:
        z = np.load(os.path.join(CM, f), allow_pickle=False)
        d = (z["mean"][1:3] - z["ref_mean"][None, None]).mean(0)[:, i, j].astype("float64")
        if not np.isfinite(d).any():
            say(f"  {f}: no values at the cells, left out")
            continue
        filled |= ~np.isfinite(d).all(0)
        a, n1 = fill(d[0])
        b, n2 = fill(d[1])
        near.append(a), far.append(b), names.append(f[:-4])
        nf += n1 + n2
    near, far = np.array(near), np.array(far)
    a_n, a_f = near.mean(0), far.mean(0)
    dD = {"near": a_n - a_n / 3, "far": a_f - a_n / 3, "near_unadj": a_n, "far_unadj": a_f}
    pm = far.mean(1)
    say(f"  CMIP6 SPEI-12 change, {len(names)} models (cell-periods filled {nf}): 2071-2100 vs 1985-2014 multi-model "
        f"mean {pm.mean():+.2f}, range {pm.min():+.2f} .. {pm.max():+.2f}, models drier {int((pm < 0).sum())}/{len(pm)}; "
        f"used 2035 {dD['near'].mean():+.2f}, 2085 {dD['far'].mean():+.2f}")
    return rows, dict(models=np.array(names), near_models=near, far_models=far, **dD), nfill, filled


def do_prepare(region):
    rows, dD, nfill, filled = prepare(region)
    if region != "pilot":
        rows.to_csv(os.path.join(OUT, f"44b_spei_lag_{region}.csv"), index=False)
        np.savez(os.path.join(OUT, f"44b_dD_{region}.npz"), **dD)
        return 0
    ref = pd.read_csv(os.path.join(OUT, "35a_spei_lag_pilot.csv"), float_precision="round_trip")
    m = rows.merge(ref, on=["cell", "year"], suffixes=("", "_35a"))
    ok1 = len(m) == len(rows) == len(ref) and np.array_equal(m.spei.values, m.spei_35a.values) and nfill == 0
    say(f"check P1: pilot D_lag equals 35a's ({len(m):,} cell-years, fills {nfill}) -> {'PASS' if ok1 else 'FAIL'}")
    z = np.load(os.path.join(OUT, "34c_dD.npz"))
    same_models = list(z["models"]) == list(dD["models"])
    d2 = max(float(np.max(np.abs(dD[k][~filled] - z[k][~filled]))) for k in ("near", "far", "near_unadj", "far_unadj"))
    ok2 = same_models and d2 == 0.0
    say(f"check P2: pilot dD vs 34c's on the {int((~filled).sum())} cells without a fill: same models {same_models}, "
        f"max difference {d2:.1e} -> {'PASS' if ok2 else 'FAIL'} ({int(filled.sum())} cells filled; 34c used the state "
        f"median there)")
    return 0 if (ok1 and ok2) else 1



def terms(region, spec, resp, m05, VARS):
    """34c_drought.terms() for a region."""
    t = os.path.join(OUT, f"m1r_{region}_lag_{resp}_{spec}")
    fx = pd.read_csv(t + "_fixed.csv").set_index("name")
    u = pd.read_csv(t + "_u.csv").sort_values("cell").u.values
    ye = pd.read_csv(t + "_year.csv").set_index("year").y
    beta = {v: fx.loc[v, "mean"] for v in fx.index if v in m05.STATIC + VARS + ["trend"]}
    return (fx.loc["b0", "mean"], u, beta, ye), fx


def replay(region, spec, rows, W, add, m05, VARS):
    """34c_drought.replay() for a region: 30b.replay_r with D among the weather columns."""
    te, ts = terms(region, spec, "ev_fire", m05, VARS)[0], terms(region, spec, "sev_fire", m05, VARS)[0]
    ci = rows.cell.values - 1
    Z = rows.copy()
    R = 0.0
    for tau in YEARS:
        for v in VARS:
            Z[v] = W[v][ci, tau - 2001]
        Z["trend"] = (tau - 2011.5) / 10
        Z["tclim"] = rows["tclim"].values
        for v, a in add.items():
            Z[v] = Z[v] + a
        p = m05.inla_eval(te, Z, m05.cll, tau)
        R = R + p * m05.inla_eval(ts, Z, np.exp, tau)
    return R / 22


def run(region):
    t0 = time.time()
    c34, k = imp("34_common"), imp("34c_drought")
    m30, m05 = c34.m30, c34.m05
    VARS = k.VARS
    I = c34.inputs(region)
    w = I["w"]
    rb = I["base"]["no floor"]
    say(__doc__.split("\n")[0])
    say(f"{region}: {len(I['lat']):,} cells; warming 2035 {w['near']:.2f} K, 2085 {w['far']:.2f} K")
    sp = pd.read_csv(os.path.join(OUT, f"44b_spei_lag_{region}.csv"), float_precision="round_trip")
    dD = np.load(os.path.join(OUT, f"44b_dD_{region}.npz"))
    ref = np.load(os.path.join(OUT, "30b_century_region.npz"))
    d = pd.read_csv(os.path.join(OUT, f"r_{region}.csv"), float_precision="round_trip")
    cx = pd.read_csv(os.path.join(OUT, f"cox_{region}.csv"), float_precision="round_trip")
    d = d.merge(cx[["cell", "year", "fwi", "sm"]], on=["cell", "year"]).merge(sp, on=["cell", "year"])
    say("coefficients (posterior mean [95%]), frequency | severity")
    for spec in ("mediated", "eq11"):
        s = []
        for resp in ("ev_fire", "sev_fire"):
            fx = terms(region, spec, resp, m05, VARS)[1]
            s.append("  ".join(f"{v} {fx.loc[v, 'mean']:+.3f} [{fx.loc[v, 'q025']:+.3f},{fx.loc[v, 'q975']:+.3f}]"
                               for v in ("treg", "fwi", "sm", "spei") if v in fx.index))
        say(f"  lag {spec:8s}: {s[0]} | {s[1]}")
    n = [[int(terms(region, sp_, r, m05, VARS)[1].loc["n", "mean"]) for sp_ in ("mediated", "eq11")]
         for r in ("ev_fire", "sev_fire")]
    chk3 = all(a == b for a, b in n)
    yr = d.groupby("year")[["fwi", "sm", "spei", "treg_lag"]].mean().sort_index()
    b = {v: k.ols(yr[v].values, yr["treg_lag"].values, False) for v in ("fwi", "sm", "spei")}
    say("slope of the yearly region mean on treg_lag, per K (HC1 se): "
        + ", ".join(f"{v} {b[v][0]:+.3f} ({b[v][1]:.3f})" for v in b))
    rows, W = m30.panel(region, "lag")
    rows = rows.merge(sp[sp.year == 2022][["cell", "spei"]], on="cell")
    W["spei"] = sp.pivot(index="cell", columns="year", values="spei").sort_index().values
    lst = [("interannual", "mediated", lambda q: {}),
           ("interannual + fwi/sm co-movement", "mediated", lambda q: {"fwi": b["fwi"][0] * w[q], "sm": b["sm"][0] * w[q]}),
           ("eq11: temperature only", "eq11", lambda q: {}),
           ("eq11: + CMIP6 dD", "eq11", lambda q: {"spei": dD[q]}),
           ("eq11: + CMIP6 dD unadjusted", "eq11", lambda q: {"spei": dD[q + "_unadj"]}),
           ("eq11: + D co-movement", "eq11", lambda q: {"spei": b["spei"][0] * w[q]})]
    cases, lab, mults = [(rb, I["base_o"], I["fn"], I["ff"])], ["process"], {}
    for nm, spec, extra in lst:
        r0 = replay(region, spec, rows, W, {}, m05, VARS)
        mn = replay(region, spec, rows, W, {"treg": w["near"], **extra("near")}, m05, VARS) / r0
        mf = replay(region, spec, rows, W, {"treg": w["far"], **extra("far")}, m05, VARS) / r0
        mults[nm] = np.vstack([mn, mf])
        cases.append((rb, I["base_o"], mn, mf))
        lab.append(nm)
    chk1 = np.array_equal(mults["interannual"], ref[f"mult|{region}|lag_interannual"])
    r0 = replay(region, "eq11", rows, W, {}, m05, VARS)
    dz = replay(region, "eq11", rows, W, {"spei": -1.0}, m05, VARS) / r0
    say(f"rate response to 1 z drier D (eq11 replay): median x{np.median(dz):.3f}")
    res, _ = c34.engine_many(I, cases, log=say)
    q = {nm: c34.coar(Lc) for nm, (Lc, _) in zip(lab, res)}
    chk2 = (np.array_equal(res[0][0], ref[f"Lc|{region}|no floor|-|process"])
            and np.array_equal(res[1][0], ref[f"Lc|{region}|no floor|lag|interannual"]))
    say("")
    say(f"  {'case (lag)':36s} {'near med':>8s} {'far med':>8s} {'per K':>6s} {'P(rev)':>7s} {'CoaR95':>7s} {'vs interannual':>14s}")
    for nm, (Lc, p) in zip(lab, res):
        mn, mf = (I["fn"], I["ff"]) if nm == "process" else mults[nm]
        say(f"  {nm:36s} {np.median(mn):8.2f} {np.median(mf):8.2f} {np.log(np.median(mf)) / w['far']:6.3f} {p:7.3f} "
            f"{q[nm]:7.4f} {100 * (q[nm] / q['interannual'] - 1):+13.1f}%")
    say("")
    say(f"check (1) interannual multipliers equal 30b's lag exactly: {'PASS' if chk1 else 'FAIL'}")
    say(f"check (2) process and interannual Lc equal 30b's exactly: {'PASS' if chk2 else 'FAIL'}")
    say(f"check (3) eq11 fits on the mediated fits' cell-years {n}: {'PASS' if chk3 else 'FAIL'}")
    ok = chk1 and chk2 and chk3
    say("checks: " + ("PASS" if ok else "FAIL -- do not use"))
    say(f"run time {time.time() - t0:.0f} s")
    np.savez(os.path.join(OUT, f"44b_drought_{region}.npz"), labels=np.array(lab),
             **{f"mult|{a}": v for a, v in mults.items()}, **{f"Lc|{a}": Lc for a, (Lc, _) in zip(lab, res)})
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    mode, region = sys.argv[1], sys.argv[2]
    rc = do_prepare(region) if mode == "prepare" else run(region)
    with open(os.path.join(OUT, f"44b_drought_{region}{'_prepare' if mode == 'prepare' else ''}.txt"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")
    sys.exit(rc)
