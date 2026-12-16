"""35a - The drought term of the plan's Eq. (11) under the convention lag (34c did it for cur; lag is the article's
convention since 2026-12-14). Nothing existing is edited.

prepare  D_lag(G) = sum_j w_j D(G + j) / sum_j w_j, D(y) = SPEIbase v2.11 SPEI-12 of September of y at the nearest
         0.5-degree point (as 34c_prepare), w_j the pilot booking weights of 25b (j = -2, -1, 0; +1 has weight 0) -
         the same weighting as treg_lag (26b). Needs SPEI for 1999-2022. Writes out/35a_spei_lag_pilot.csv.
         Check: D(y) here equals 34c's D for 2001-2022 exactly (same file, same lookup). History: it failed on the
         first run because 34c's CSV was read with pandas' default float parser (differences <= 4.4e-16); reads are
         round_trip since. That run had already written the CSV, which the rerun reproduced byte for byte (md5
         9da5bf35...), so the eq11 fits made from it stand. 34c_drought.py reads 34c's CSV with the default parser:
         its D differs from what R fitted on by <= 4.4e-16, left as it is.
fits     Rscript 35a_m1_eq11_lag.R pilot ev_fire|sev_fire eq11 lag
run      34c's cases for lag on 09's inputs (LANDFIRE floor, SSP3-7.0, engine of CDR 131 via 34_common, K 4000, seed 131):
         interannual (30a mediated, lag) with and without the fwi/sm co-movement, and eq11 with temperature only,
         with the CMIP6 dD of 34c_prepare (adjusted and unadjusted; a mean shift passes through the normalized weights
         unchanged) and with D's observed co-movement with treg_lag. Checks: the interannual case reproduces 30b's
         lag multipliers and Lc exactly; the eq11 fits use the mediated fits' cell-years.
Usage: python -E -P 35a_drought_lag.py prepare|run
Output: out/35a_spei_lag_pilot.csv, out/35a_drought_lag.txt, .npz
"""
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
imp = __import__("importlib").import_module
OUT = r"D:\download\CoaR\out"
SPEI = r"C:\Users\DELL\Desktop\MSD-data\spei\spei12.nc"
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def prepare():
    import xarray as xr
    sb = np.load(os.path.join(OUT, "25b_season_booking.npz"))
    js, w = [int(j) for j in sb["js"]], sb["pilot_w"].astype(float)
    assert w[js.index(1)] == 0
    cl = pd.read_csv(os.path.join(OUT, "r_pilot_cells.csv"), float_precision="round_trip").sort_values("cell")
    x = xr.open_dataset(SPEI).spei
    t = x.time.dt
    x = x.isel(time=np.where((t.month.values == 9) & (t.year.values >= 1999) & (t.year.values <= 2022))[0])
    yrs = list(x.time.dt.year.values)
    V = x.sel(lat=xr.DataArray(cl.lat.values, dims="cell"), lon=xr.DataArray(cl.lon.values, dims="cell"),
              method="nearest").values.astype("float64")
    assert np.isfinite(V).all()
    ref = pd.read_csv(os.path.join(OUT, "34c_spei_pilot.csv"), float_precision="round_trip").pivot(index="year", columns="cell", values="spei")
    same = np.array_equal(V[2:], ref.loc[2001:2022, cl.cell.values].values)
    rows = []
    for G in range(2001, 2023):
        acc = sum(wj * V[yrs.index(G + j)] for j, wj in zip(js, w) if wj > 0)
        rows.append(acc / w[w > 0].sum())
    D = np.array(rows)
    pd.DataFrame(dict(cell=np.tile(cl.cell.values, 22), year=np.repeat(np.arange(2001, 2023), len(cl)),
                      spei=D.ravel())).to_csv(os.path.join(OUT, "35a_spei_lag_pilot.csv"), index=False)
    say(f"weights j={js}: {np.round(w, 4).tolist()}; D(2001-2022) equals 34c's: {same}")
    say(f"pilot-mean D_lag sd {D.mean(1).std(ddof=1):.2f} (cur {V[2:].mean(1).std(ddof=1):.2f}); corr of the yearly "
        f"means cur vs lag {np.corrcoef(D.mean(1), V[2:].mean(1))[0, 1]:.3f}")
    assert same
    return 0


def run():
    t0 = time.time()
    c34, k = imp("34_common"), imp("34c_drought")
    m30 = c34.m30
    I = c34.inputs("pilot")
    w = I["w"]
    say(__doc__.split("\n")[0])
    sp = pd.read_csv(os.path.join(OUT, "35a_spei_lag_pilot.csv"), float_precision="round_trip")
    dD = np.load(os.path.join(OUT, "34c_dD.npz"))
    ref = np.load(os.path.join(OUT, "30b_century_region_pilot.npz"))
    d = pd.read_csv(os.path.join(OUT, "r_pilot.csv"), float_precision="round_trip").merge(sp, on=["cell", "year"])
    say("coefficients (posterior mean [95%]), frequency | severity")
    for spec in ("mediated", "eq11"):
        s = []
        for resp in ("ev_fire", "sev_fire"):
            fx = k.terms("lag", spec, resp)[1]
            s.append("  ".join(f"{v} {fx.loc[v, 'mean']:+.3f} [{fx.loc[v, 'q025']:+.3f},{fx.loc[v, 'q975']:+.3f}]"
                               for v in ("treg", "fwi", "sm", "spei") if v in fx.index))
        say(f"  lag {spec:8s}: {s[0]} | {s[1]}")
    n = [[int(k.terms("lag", sp_, r)[1].loc["n", "mean"]) for sp_ in ("mediated", "eq11")] for r in ("ev_fire", "sev_fire")]
    chk3 = all(a == b for a, b in n)
    yr = d.groupby("year")[["fwi", "sm", "spei", "treg_lag"]].mean().sort_index()
    b = {v: k.ols(yr[v].values, yr["treg_lag"].values, False) for v in ("fwi", "sm", "spei")}
    say("slope of the yearly pilot mean on treg_lag, per K (HC1 se): "
        + ", ".join(f"{v} {b[v][0]:+.3f} ({b[v][1]:.3f})" for v in b))
    rows, W = m30.panel("pilot", "lag")
    rows = rows.merge(sp[sp.year == 2022][["cell", "spei"]], on="cell")
    W["spei"] = sp.pivot(index="cell", columns="year", values="spei").sort_index().values
    lst = [("interannual", "mediated", lambda q: {}),
           ("interannual + fwi/sm co-movement", "mediated", lambda q: {"fwi": b["fwi"][0] * w[q], "sm": b["sm"][0] * w[q]}),
           ("eq11: temperature only", "eq11", lambda q: {}),
           ("eq11: + CMIP6 dD", "eq11", lambda q: {"spei": dD[q]}),
           ("eq11: + CMIP6 dD unadjusted", "eq11", lambda q: {"spei": dD[q + "_unadj"]}),
           ("eq11: + D co-movement", "eq11", lambda q: {"spei": b["spei"][0] * w[q]})]
    cases, lab, mults = [(I["base"][c34.FLOOR], I["base_o"], I["fn"], I["ff"])], ["process"], {}
    for nm, spec, extra in lst:
        r0 = k.replay("lag", spec, rows, W, {})
        mn = k.replay("lag", spec, rows, W, {"treg": w["near"], **extra("near")}) / r0
        mf = k.replay("lag", spec, rows, W, {"treg": w["far"], **extra("far")}) / r0
        mults[nm] = np.vstack([mn, mf])
        cases.append((I["base"][c34.FLOOR], I["base_o"], mn, mf))
        lab.append(nm)
    chk1 = np.array_equal(mults["interannual"], ref["mult|pilot|lag_interannual"])
    r0 = k.replay("lag", "eq11", rows, W, {})
    dz = k.replay("lag", "eq11", rows, W, {"spei": -1.0}) / r0
    say(f"rate response to 1 z drier D (eq11 replay): median x{np.median(dz):.3f}")
    res, _ = c34.engine_many(I, cases, log=say)
    q = {nm: c34.coar(Lc) for nm, (Lc, _) in zip(lab, res)}
    chk2 = (np.array_equal(res[0][0], ref[f"Lc|pilot|{c34.FLOOR}|-|process"])
            and np.array_equal(res[1][0], ref[f"Lc|pilot|{c34.FLOOR}|lag|interannual"]))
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
    say(f"run time {time.time() - t0:.0f} s")
    np.savez(os.path.join(OUT, "35a_drought_lag.npz"), labels=np.array(lab), **{f"mult|{a}": v for a, v in mults.items()},
             **{f"Lc|{a}": Lc for a, (Lc, _) in zip(lab, res)})
    return 0 if (chk1 and chk2 and chk3) else 1


if __name__ == "__main__":
    mode = sys.argv[1]
    rc = prepare() if mode == "prepare" else run()
    with open(os.path.join(OUT, f"35a_drought_lag{'_prepare' if mode == 'prepare' else ''}.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")
    sys.exit(rc)
