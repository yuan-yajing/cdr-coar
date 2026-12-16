"""40c - The USDA Forest Service Insect and Disease Survey (IDS) against the other-disturbance record and hazard of
the pilot: the plan's disturbance covariates (Sec. 6: "aerial insect and disease surveys").

What could be obtained. The public EDW map service (apps.fs.usda.gov, EDW_InsectandDiseaseSurvey_01, layer 1 'IDS
AREAS') holds survey years 2021-2025 only; the full history (regional geodatabases on www.fs.usda.gov, and the
Washington DNR aerial-survey service) could not be reached from here (HTTP 403 and a time-out, 2026-12-15). Five
years cannot calibrate a covariate of a hazard fitted on 2001-2022, so IDS is used as an external check instead.
Data: damage type 'Mortality' polygons over the pilot box (tools_fetch_ids.py; 2021-2022 and 2023-2025 pages).
Per pilot cell (1/6 deg) and survey year, from 1/288-deg subcells (48 x 48 per cell):
  ids_area   share of the cell inside a mortality polygon (union of the year's polygons)
  ids_mort   share of the cell's trees killed: sum over polygons of percent_mid / 100, capped at 1 per subcell
GFC other loss: the locked holdout record (CDR 141, 2001-2025), cell-year loss share above 1e-4 (as 08a).
Questions
  (a) does the GFC 'other natural disturbance' record see the mortality that IDS maps? Spearman across cells of the
      2021-2025 means, and the share of GFC other loss in cell-years with IDS mortality
  (b) does the fitted other-disturbance hazard rank the cells that IDS finds dying? Spearman across cells of the
      article's rate (out/wu/cox_hazard.npz, Cox_clim_other, fitted on 2001-2022) and of 40b's xgb_rich rate with the
      2021-2025 IDS mortality, with a 1-degree block bootstrap (400, seed 4003)
  (c) would IDS add to the hazard? ev_other(Y) on log rate and z = log10(1 + 1e4 ids_mort(Y - 1)), Y = 2022-2025,
      logistic regression; AUC with and without IDS, block-bootstrap interval of the gain
Checks (they can fail): (1) every polygon has a survey year in 2021-2025 and a percent_mid in (0, 100]; (2) the other-
disturbance losses of the pilot cells 2001-2022 in the holdout record equal the record the hazards were fitted on
(out/m1_pacific.csv: the same event cell-years, losses within 1e-6 relative, the holdout record being float32);
(3) the rasterized union area of each year is at most 1.05 times the summed area of its polygons (the subcells are
1/288 deg, about 0.3 km, and a polygon smaller than a subcell is counted whole when it covers the subcell centre).
Usage: python -I 40c_ids_check.py   (reads downloaded data: run isolated)
Output: out/40c_ids_check.txt, .npz
"""
import glob
import json
import os
import sys

sys.path.append(r"C:\Users\DELL\AppData\Roaming\Python\Python312\site-packages")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rasterio.features import rasterize  # noqa: E402
from rasterio.enums import MergeAlg  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = r"D:\download\CoaR"
AN = r"C:\Users\DELL\Desktop\MSD-data\analysis"
IDS = [os.path.join(ROOT, "data_ext", "ids_pilot"), os.path.join(ROOT, "data_ext", "ids_pilot_2023_2025")]
YEARS = list(range(2021, 2026))
RES, SUB = 1 / 6, 48
NB, SEED = 400, 4003
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def cells():
    c = pd.read_csv(os.path.join(AN, "out", "wu", "inla_pacific_cells.csv")).sort_values("cell")
    return c.cell.values, c.lat.values, c.lon.values


def ids_features():
    out = []
    for d in IDS:
        for p in sorted(glob.glob(os.path.join(d, "ids_mortality_*.geojson"))):
            with open(p, encoding="utf-8") as f:
                out += json.load(f)["features"]
    return out


def rasters(feats, lat, lon):
    left, top = lon.min() - RES / 2, lat.max() + RES / 2
    nx = int(round((lon.max() - lon.min()) / RES)) + 1
    ny = int(round((lat.max() - lat.min()) / RES)) + 1
    tr = from_origin(left, top, RES / SUB, RES / SUB)
    r = np.rint((top - RES / 2 - lat) / RES).astype(int)
    q = np.rint((lon - left - RES / 2) / RES).astype(int)
    A, Mo, ratio = {}, {}, {}
    for y in YEARS:
        fy = [f for f in feats if f["properties"]["survey_year"] == y and f.get("geometry")]
        g = [f["geometry"] for f in fy]
        pm = [float(f["properties"]["percent_mid"]) / 100 for f in fy]
        u = rasterize([(x, 1) for x in g], out_shape=(ny * SUB, nx * SUB), transform=tr, fill=0, dtype="uint8")
        m = rasterize([(x, v) for x, v in zip(g, pm)], out_shape=(ny * SUB, nx * SUB), transform=tr, fill=0,
                      dtype="float32", merge_alg=MergeAlg.add)
        A[y] = u.reshape(ny, SUB, nx, SUB).mean(axis=(1, 3))[r, q]
        Mo[y] = np.minimum(m, 1).reshape(ny, SUB, nx, SUB).mean(axis=(1, 3))[r, q]
        # summed polygon area against the rasterized union, both in deg^2 x cos(lat) over the whole grid
        import shapely
        sg = shapely.from_geojson([json.dumps(x) for x in g])
        cosl = np.cos(np.deg2rad(shapely.get_y(shapely.centroid(sg))))
        rows_lat = top - (np.arange(ny * SUB) + 0.5) * RES / SUB
        ua = float((u.sum(1) * np.cos(np.deg2rad(rows_lat))).sum() * (RES / SUB) ** 2)
        ratio[y] = ua / float((shapely.area(sg) * cosl).sum())
        say(f"  {y}: {len(fy):,} polygons, {sum(float(f['properties']['acres'] or 0) for f in fy) / 1e3:,.0f} k acres "
            f"(attribute); rasterized union / summed polygon area {ratio[y]:.3f}; cells with mortality "
            f"{int((A[y] > 0).sum())} of {len(r)}")
    return A, Mo, ratio


def gfc_other(lat, lon):
    z = np.load(os.path.join(AN, "out", "holdout", "obs", "pacific_fire_other_16km_holdout.npz"))
    i = np.rint((z["lat"][0] - lat) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((lon - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    O = np.nan_to_num(z["other"][:, i, j]).astype(float)
    O = np.where(O > 1e-4, O, 0.0)
    return {int(y): O[k] for k, y in enumerate(z["years"])}


def blocks(lat, lon):
    return (np.floor(lat) * 1000 + np.floor(lon)).astype(int)


def boot_spearman(x, y, blk, rng):
    ub, inv = np.unique(blk, return_inverse=True)
    out = []
    for _ in range(NB):
        pick = rng.integers(0, len(ub), len(ub))
        idx = np.concatenate([np.flatnonzero(inv == b) for b in pick])
        out.append(spearmanr(x[idx], y[idx])[0])
    return np.percentile(out, [5, 95])


def main():
    cell, lat, lon = cells()
    say(__doc__.split("\n")[0])
    say("")
    feats = ids_features()
    yrs = np.array([f["properties"]["survey_year"] for f in feats])
    pm = np.array([float(f["properties"]["percent_mid"] or -1) for f in feats])
    ok = {"1": bool(np.isin(yrs, YEARS).all() and (pm > 0).all() and (pm <= 100).all())}
    say(f"IDS mortality polygons: {len(feats):,}; by year " + ", ".join(f"{y} {int((yrs == y).sum()):,}" for y in YEARS)
        + f"; percent_mid {pm.min():g}-{pm.max():g}")
    A, Mo, ratio = rasters(feats, lat, lon)
    ok["3"] = max(ratio.values()) <= 1.05
    O = gfc_other(lat, lon)
    m1 = pd.read_csv(os.path.join(ROOT, "out", "m1_pacific.csv")).sort_values(["year", "cell"])
    bad = 0
    for y in range(2001, 2023):
        r = m1[m1.year == y]
        if not np.array_equal(r.cell.values, cell):
            bad += 1
            continue
        ev, sv = r.ev_other.values == 1, np.nan_to_num(r.sev_other.values)
        same_ev = np.array_equal(ev, O[y] > 0)
        rel = np.abs(O[y][ev] / sv[ev] - 1).max() if ev.any() else 0.0
        bad += (not same_ev) or rel > 1e-6
    ok["2"] = bad == 0
    say(f"check (2) holdout other loss 2001-2022 = m1_pacific.csv: {'PASS' if ok['2'] else f'FAIL ({bad} years)'}")
    blk = blocks(lat, lon)
    rng = np.random.default_rng(SEED)
    ids_m = np.mean([Mo[y] for y in YEARS], 0)
    ids_a = np.mean([A[y] for y in YEARS], 0)
    gfc = np.mean([O[y] for y in YEARS], 0)
    say("")
    say("(a) GFC other loss against IDS mortality, 2021-2025 (cells; Spearman, 90% block bootstrap over 1-deg blocks)")
    for lab, x in (("IDS mortality share", ids_m), ("IDS affected area", ids_a)):
        rho = spearmanr(x, gfc)[0]
        lo, hi = boot_spearman(x, gfc, blk, rng)
        say(f"  {lab:20s} vs GFC other loss: rho {rho:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    tot = sum(O[y].sum() for y in YEARS)
    inside = sum(O[y][A[y] > 0].sum() for y in YEARS)
    ev_in = sum(int(((O[y] > 0) & (A[y] > 0)).sum()) for y in YEARS)
    ev_all = sum(int((O[y] > 0).sum()) for y in YEARS)
    say(f"  share of the GFC other loss of 2021-2025 in cell-years with IDS mortality: {inside / tot:.1%} "
        f"({ev_in} of {ev_all} event cell-years; cell-years with IDS mortality "
        f"{sum(int((A[y] > 0).sum()) for y in YEARS)} of {len(cell) * len(YEARS)})")
    hz = np.load(os.path.join(AN, "out", "wu", "cox_hazard.npz"))
    z40 = np.load(os.path.join(ROOT, "out", "40b_m1_static_covariates.npz"))
    rates = {"article (Cox_clim_other)": hz["Cox_clim_other"], "xgb_rich (40b)": z40["rate_xgb_rich_other"]}
    say("")
    say("(b) fitted other-disturbance rate (2001-2022 fits) against what 2021-2025 shows (cells; Spearman, 90% block)")
    for lab, rt in rates.items():
        for tgt, x in (("IDS mortality share", ids_m), ("GFC other loss", gfc)):
            rho = spearmanr(rt, x)[0]
            lo, hi = boot_spearman(rt, x, blk, rng)
            say(f"  {lab:24s} vs {tgt:20s}: rho {rho:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    say("")
    say("(c) other-disturbance event in year Y (2022-2025) on the log article rate, with and without "
        "z = log10(1 + 1e4 x IDS mortality share of Y - 1); leave-one-year-out logistic regression")
    Ys = YEARS[1:]
    y_all = np.concatenate([(O[y] > 0).astype(int) for y in Ys])
    x1 = np.tile(np.log(np.maximum(hz["Cox_clim_other"], 1e-12)), len(Ys))
    x2 = np.concatenate([np.log10(1 + 1e4 * Mo[y - 1]) for y in Ys])
    yr = np.repeat(Ys, len(cell))
    p0, p1 = np.zeros(len(y_all)), np.zeros(len(y_all))
    coef = []
    for y in Ys:
        tr, te = yr != y, yr == y
        for X, p in ((x1[:, None], p0), (np.c_[x1, x2], p1)):
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(X[tr], y_all[tr])
            p[te] = lr.predict_proba(X[te])[:, 1]
            if X.shape[1] == 2:
                coef.append(lr.coef_[0][1])
    a0, a1 = roc_auc_score(y_all, p0), roc_auc_score(y_all, p1)
    bb = np.tile(blk, len(Ys))
    ub, inv = np.unique(bb, return_inverse=True)
    gain = []
    for _ in range(NB):
        pick = rng.integers(0, len(ub), len(ub))
        idx = np.concatenate([np.flatnonzero(inv == b) for b in pick])
        if y_all[idx].min() == y_all[idx].max():
            continue
        gain.append(roc_auc_score(y_all[idx], p1[idx]) - roc_auc_score(y_all[idx], p0[idx]))
    say(f"  events {int(y_all.sum())} of {len(y_all)} cell-years; AUC without IDS {a0:.3f}, with IDS {a1:.3f}, gain "
        f"{a1 - a0:+.3f} (90% block bootstrap {np.percentile(gain, 5):+.3f} to {np.percentile(gain, 95):+.3f}); "
        f"IDS coefficient per unit z by left-out year " + ", ".join(f"{c:+.2f}" for c in coef))
    say("")
    say("checks: " + ", ".join(f"({k}) {'PASS' if v else 'FAIL'}" for k, v in sorted(ok.items())))
    say("all checks PASS" if all(ok.values()) else "CHECKS FAILED")
    with open(os.path.join(ROOT, "out", "40c_ids_check.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    np.savez_compressed(os.path.join(ROOT, "out", "40c_ids_check.npz"), cell=cell, years=np.array(YEARS),
                        ids_area=np.array([A[y] for y in YEARS]), ids_mort=np.array([Mo[y] for y in YEARS]),
                        gfc_other=np.array([O[y] for y in YEARS]))
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
