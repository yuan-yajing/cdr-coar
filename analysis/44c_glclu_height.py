"""44c - Canopy height in 2000 on the cells of south-east Australia and the Mediterranean (data step of 44d): the
reference height of the regrowth curves of ref. 29 (Zang et al. 2024), whose code (MappingRegrowthTypeRatioRate)
divides the regrowing biomass of the Australian and European secondary forests by that of the GLAD forest height of
2000 at the same pixel. Here the 2000 map of the GLAD global land cover and land use dataset (v2; tools_44_fetch_glclu.sh)
is used: map values 25-48 and 125-148 are tree cover (terra firma, wetland) with canopy height 3, 4, ..., 25 m and
'>25 m' (legend.xlsx); '>25 m' is counted as 26 m, so the means are lower bounds where it is common, and its share is
reported. Each 0.00025-degree pixel goes to the 1/6-degree cell that contains its centre; per cell: tree pixels, the
sum of their heights, pixels above 25 m. The v2 release has no tile 40S_150E (open sea east of Tasmania).
Check (it can fail): every region cell lies in a downloaded tile and contains tree pixels.
Usage: python -I 44c_glclu_height.py <directory of the GLCLU 2000 v2 tiles>
       (-I because it reads downloaded files; the user site is appended explicitly)
Output: out/44c_glclu_height.npz (per region: cell, n_tree, h_sum, n_gt25), out/44c_glclu_height.txt
"""
import os
import sys
import time

sys.path.append(r"C:\Users\DELL\AppData\Roaming\Python\Python312\site-packages")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = r"D:\download\CoaR\out"
REGIONS = ("se_australia", "mediterranean")
STRIP = 400
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def height_lut():
    lut = np.zeros(256, "float64")
    for base in (0, 100):
        for v in range(25, 49):
            lut[base + v] = (v - 22) if v < 48 else 26.0
    return lut


def tile(path, lut):
    """(60, 60) per 1/6-degree cell: tree pixels, height sum, pixels > 25 m; and the tile's north-west corner.
    Per strip a histogram of map values by cell (bincount of cell * 256 + value), then weighted by the height table."""
    import rasterio
    with rasterio.open(path) as s:
        tr = s.transform
        assert s.width == 40000 and s.height == 40000 and abs(tr.a - 0.00025) < 1e-12 and abs(tr.e + 0.00025) < 1e-12
        n, w = round(tr.f), round(tr.c)
        hist = np.zeros((3600, 256))
        col = (np.floor((np.arange(40000) + 0.5) * 0.00025 * 6)).astype(np.int64)
        for r0 in range(0, 40000, STRIP):
            a = s.read(1, window=((r0, r0 + STRIP), (0, 40000))).astype(np.int64)
            row = (np.floor((np.arange(r0, r0 + STRIP) + 0.5) * 0.00025 * 6)).astype(np.int64)
            k = (row[:, None] * 60 + col[None, :]) * 256 + a
            hist += np.bincount(k.ravel(), minlength=3600 * 256).reshape(3600, 256)
    tree = lut > 0
    cnt, hs, g25 = hist[:, tree].sum(1), hist @ lut, hist[:, [48, 148]].sum(1)
    return n, w, cnt.reshape(60, 60), hs.reshape(60, 60), g25.reshape(60, 60)


def main():
    t0 = time.time()
    src = sys.argv[1]
    say(__doc__.split("\n")[0])
    lut = height_lut()
    T = {}
    for f in sorted(os.listdir(src)):
        if f.endswith(".tif"):
            n, w, cnt, hs, g25 = tile(os.path.join(src, f), lut)
            T[(n, w)] = (cnt, hs, g25)
            say(f"  {f}: tree pixels {cnt.sum():,.0f}, mean height {hs.sum() / max(cnt.sum(), 1):.2f} m, "
                f"{time.time() - t0:.0f} s")
    ok, store = True, {}
    for region in REGIONS:
        cl = pd.read_csv(os.path.join(OUT, f"r_{region}_cells.csv"), float_precision="round_trip").sort_values("cell")
        lat, lon = cl.lat.values, cl.lon.values
        n = (np.ceil(lat / 10) * 10).astype(int)
        w = (np.floor(lon / 10) * 10).astype(int)
        have = np.array([(a, b) in T for a, b in zip(n, w)])
        i = np.floor((n - lat) * 6).astype(int)
        j = np.floor((lon - w) * 6).astype(int)
        res = np.zeros((3, len(cl)))
        for c in np.where(have)[0]:
            res[:, c] = [T[(n[c], w[c])][k][i[c], j[c]] for k in range(3)]
        cnt, hs, g25 = res
        ok_r = bool(have.all() and (cnt > 0).all())
        ok &= ok_r
        h = hs / np.maximum(cnt, 1)
        say(f"{region}: {len(cl):,} cells; in a tile {int(have.sum())}, with tree pixels {int((cnt > 0).sum())} -> "
            f"{'PASS' if ok_r else 'FAIL'}")
        say(f"  pooled mean canopy height of tree pixels {hs.sum() / cnt.sum():.2f} m; share > 25 m "
            f"{100 * g25.sum() / cnt.sum():.1f}%; cell means: median {np.median(h):.1f} m, 10-90% "
            f"{np.quantile(h, .1):.1f}-{np.quantile(h, .9):.1f} m")
        store.update({f"{region}|cell": cl.cell.values, f"{region}|n_tree": cnt, f"{region}|h_sum": hs,
                      f"{region}|n_gt25": g25})
    say("")
    say("check: " + ("PASS" if ok else "FAIL -- do not use"))
    say(f"run time {time.time() - t0:.0f} s")
    np.savez(os.path.join(OUT, "44c_glclu_height.npz"), **store)
    with open(os.path.join(OUT, "44c_glclu_height.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
