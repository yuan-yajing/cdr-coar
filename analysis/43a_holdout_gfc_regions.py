"""43a - Post hoc holdout record of the two other fire regions: wildfire and other natural loss 2001-2025 on the cells
of south-east Australia and the Mediterranean, from Global Forest Change 2025 v1.13 (data step of 43b).

The 2001-2022 record of these regions (26b, from CDR script 113) is GFC 2022 v1.10 x the Sims et al. v1.3 driver map
(class 5 fire, class 7 other natural disturbance), counted per 1/12 degree by CDR script 62's tile aggregation and
taken to the 1/6-degree cells by 26b's window6 (2x2 blocks on even indices of the 1/12-degree grid that starts at
80 N, 180 W; loss as a share of the canopy where the block canopy of 2000 is above 10%). Here the same aggregation
(CDR 62's agg_tile, loaded unchanged, with 25 loss years) is run on the v1.13 lossyear tiles of the two windows, as CDR
script 141a did for the pilot's four tiles. Tiles: 20S/30S/40S x 140E/150E and 50N/40N x 010W/000E/010E/020E; the
v1.13 release has no tile 40S_150E (it is not in its lossyear.txt list of 280 tiles), so that tile is absent.
Rule fixed before the data were read: 43b scores 2023-2025 with this record and keeps the v1.10 record of the fits for
2001-2022; the two versions are compared on 2001-2022 here and the difference is reported, not used to choose.
Checks (they can fail):
  (1) configuration: the v1.10 tile 30S_140E aggregated with this configuration gives CDR 113's stored counts for
      2001-2022 exactly (D:/GFC_v110/agg_1_12_fire_other) and zero for the years 23-25
  (2) coverage: every 1/12-degree subcell of every region cell lies in a v1.13 tile and has pixels (npix > 0), and the
      cells' canopy blocks equal those of 26b
Reported, not a check: v1.13 against v1.10 on 2001-2022 at the region cells (regional series, cell-years whose event
status at 1e-4 of the canopy differs, largest cell difference).
Usage: python -I 43a_holdout_gfc_regions.py <directory of the v1.13 lossyear tiles>
       (run with -I because it reads downloaded files; the user site is appended explicitly)
Output: out/43a_holdout_<region>.npz (fire, other: (25, cells) share of canopy in the cell order of 26b; lat, lon,
        years), out/43a_holdout_gfc.txt
"""
import importlib.util as ilu
import os
import sys
import time

sys.path.append(r"C:\Users\DELL\AppData\Roaming\Python\Python312\site-packages")
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MSD = r"C:\Users\DELL\Desktop\MSD-data\analysis"
AGG13 = r"D:\download\CoaR\data_ext\gfc_v113_agg_fire_other"
CHK10 = r"D:\download\CoaR\data_ext\gfc_v110_agg_check"
V10_TILE = r"D:/GFC_v110/lossyear/Hansen_GFC-2022-v1.10_lossyear_30S_140E.tif"
V10_AGG = r"D:/GFC_v110/agg_1_12_fire_other/Hansen_GFC-2022-v1.10_lossyear_30S_140E.npz"
NYEARS, REGIONS = 25, ("se_australia", "mediterranean")
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def cdr62():
    """CDR script 62 loaded unchanged (its imports of 58 and 54 are relative to the CDR analysis directory)."""
    cwd = os.getcwd()
    os.chdir(MSD)
    try:
        m62 = load("m62", os.path.join(MSD, "62_gfc_by_driver.py"))
    finally:
        os.chdir(cwd)
    m62.GROUPS = {"fire": (5,), "other": (7,)}            # as gfc_fire_other_worker.py (the module of CDR 113)
    m62.NY_ = NYEARS
    return m62


def check_config(m62):
    for d in (CHK10, AGG13):
        os.makedirs(d, exist_ok=True)
    m62.AGG_DIR = CHK10
    name, st = m62.agg_tile(V10_TILE)
    a = np.load(os.path.join(CHK10, name.replace(".tif", ".npz")))
    b = np.load(V10_AGG)
    ok = (a["loss"].shape == (2, NYEARS, 120, 120) and np.array_equal(a["loss"][:, :22], b["loss"])
          and not a["loss"][:, 22:].any() and np.array_equal(a["npix"], b["npix"]))
    say(f"check (1): v1.10 tile 30S_140E with this configuration ({st}) vs CDR 113's counts: "
        f"years 2001-2022 identical {np.array_equal(a['loss'][:, :22], b['loss'])}, years 23-25 zero "
        f"{not a['loss'][:, 22:].any()}, npix identical {np.array_equal(a['npix'], b['npix'])} -> "
        f"{'PASS' if ok else 'FAIL'}")
    return ok


def aggregate(m62, tiles):
    m62.AGG_DIR = AGG13
    t0 = time.time()
    for f in tiles:
        name, st = m62.agg_tile(f)
        say(f"  {name}: {st}, {time.time() - t0:.0f} s")


def window13(m58, R26, name, tiles):
    """v1.13 loss share of the canopy on the 1/6-degree cells of the region's window, built as 113 + 26b.window6:
    1/12-degree shares stored as float32 (113's netCDF), block nanmean, divided by the block canopy where > 10%."""
    r = R26.REG[name]
    g = xr.open_dataset(os.path.join(R26.WU, "gee_global_8km.nc"))
    assert abs(g.lat.values[0] - (80 - 1 / 24)) < 1e-9 and abs(g.lon.values[0] - (-180 + 1 / 24)) < 1e-9
    lat6_all = 80 - (np.arange(g.sizes["lat"] // 2) + 0.5) / 6
    lon6_all = -180 + (np.arange(g.sizes["lon"] // 2) + 0.5) / 6
    ii = np.where((lat6_all > r["lat"][0]) & (lat6_all < r["lat"][1]))[0]
    jj = np.where((lon6_all > r["lon"][0]) & (lon6_all < r["lon"][1]))[0]
    i0, i1, j0, j1 = ii[0], ii[-1] + 1, jj[0], jj[-1] + 1
    R0, C0, nr, nc = 2 * i0, 2 * j0, 2 * (i1 - i0), 2 * (j1 - j0)
    loss = np.zeros((2, NYEARS, nr, nc), "float32")
    npix = np.zeros((nr, nc), "float32")
    cov = np.zeros((nr, nc), bool)
    for f in tiles:
        n, w = m58.tile_origin(os.path.basename(f))
        z = np.load(os.path.join(AGG13, os.path.basename(f).replace(".tif", ".npz")))
        a0, b0 = round((80 - n) * 12) - R0, round((w + 180) * 12) - C0
        ra, rb = max(a0, 0), min(a0 + 120, nr)
        ca, cb = max(b0, 0), min(b0 + 120, nc)
        if rb <= ra or cb <= ca:
            continue
        loss[..., ra:rb, ca:cb] = z["loss"][..., ra - a0:rb - a0, ca - b0:cb - b0]
        npix[ra:rb, ca:cb] = z["npix"][ra - a0:rb - a0, ca - b0:cb - b0]
        cov[ra:rb, ca:cb] = True
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(npix > 0, loss / npix, np.nan).astype("float32")
    blk = lambda a: np.nanmean(a.reshape(a.shape[:-2] + (i1 - i0, 2, j1 - j0, 2)), axis=(-3, -1))
    sl = (slice(R0, R0 + nr), slice(C0, C0 + nc))
    with np.errstate(invalid="ignore"):
        tcb = blk(g.tc2000_mean.values[sl].astype("float64") / 100.0)
        fr = blk(frac.astype("float64"))
        rate = np.where(tcb[None, None] > R26.TC_MIN, fr / np.where(tcb > 0, tcb, 1)[None, None], np.nan)
    return dict(lat=lat6_all[i0:i1], lon=lon6_all[j0:j1], rate=rate, npix=npix, cov=cov, tc=tcb)


def region(m58, R26, r28, name, tiles):
    lat, lon, F10, O10, _ = r28.cells(name)
    W = window13(m58, R26, name, tiles)
    i = np.rint((W["lat"][0] - lat) * 6).astype(int)
    j = np.rint((lon - W["lon"][0]) * 6).astype(int)
    assert np.allclose(W["lat"][i], lat, atol=1e-9) and np.allclose(W["lon"][j], lon, atol=1e-9)
    sub = [(2 * i + a, 2 * j + b) for a in (0, 1) for b in (0, 1)]
    covered = all(W["cov"][r, c].all() for r, c in sub)
    pix = all((W["npix"][r, c] > 0).all() for r, c in sub)
    W10 = R26.window6(R26.REG[name]["lon"], R26.REG[name]["lat"])
    tc_same = np.array_equal(W10["tc"][i, j], W["tc"][i, j])
    ok = covered and pix and tc_same
    M = len(lat)
    say(f"{name}: {M:,} cells")
    say(f"  check (2): subcells in a v1.13 tile {covered}, all with pixels {pix}, canopy blocks equal 26b's {tc_same} "
        f"-> {'PASS' if ok else 'FAIL'}")
    F13 = np.nan_to_num(W["rate"][0][:, i, j])
    O13 = np.nan_to_num(W["rate"][1][:, i, j])
    say("  v1.13 against v1.10 on 2001-2022 (reported, not a check):")
    say("    year  regional loss v1.10  v1.13  relative difference  (fire + other, % of canopy)")
    for k, Y in enumerate(range(2001, 2023)):
        a, b = 100 * (F10 + O10)[k].mean(), 100 * (F13 + O13)[k].mean()
        say(f"    {Y}  {a:8.4f}  {b:8.4f}  {b / a - 1:+.2e}")
    for lab, A, B in (("fire", F10, F13[:22]), ("other", O10, O13[:22])):
        e10, e13 = A > 1e-4, B > 1e-4
        say(f"    {lab}: events v1.10 {int(e10.sum()):,}, v1.13 {int(e13.sum()):,}, cell-years with different event "
            f"status {int((e10 != e13).sum()):,} of {e10.size:,}; largest cell difference "
            f"{float(np.max(np.abs(A - B))):.2e} (share of canopy)")
    say("    holdout years (v1.13): " + ", ".join(
        f"{Y} fire {100 * F13[k].mean():.2f} + other {100 * O13[k].mean():.2f} = {100 * (F13 + O13)[k].mean():.2f}"
        for k, Y in zip(range(22, 25), (2023, 2024, 2025))))
    np.savez_compressed(os.path.join(R26.OUT, f"43a_holdout_{name}.npz"), fire=F13, other=O13, lat=lat, lon=lon,
                        years=np.arange(2001, 2001 + NYEARS), source=np.array("GFC-2025-v1.13"))
    return ok


def main():
    t0 = time.time()
    src = sys.argv[1]
    tiles = sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith(".tif"))
    say(__doc__.split("\n")[0])
    say(f"{len(tiles)} v1.13 tiles in the tile directory")
    m62 = cdr62()
    ok = check_config(m62)
    aggregate(m62, tiles)
    R26 = load("r26b", os.path.join(HERE, "26b_region_prepare.py"))
    r28 = load("r28a", os.path.join(HERE, "28a_cox_region_prepare.py"))
    for name in REGIONS:
        ok = region(m62.m58, R26, r28, name, tiles) and ok
    say("")
    say("checks: " + ("PASS" if ok else "FAIL -- do not use"))
    say(f"run time {time.time() - t0:.0f} s")
    with open(os.path.join(R26.OUT, "43a_holdout_gfc.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
