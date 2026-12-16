"""41 - Fire season and booking of GFC fire loss (25b) with the MODIS burned-area product MCD64A1 C6.1 in place of
the fire perimeters (MTBS, GA, EFFIS): the plan's fire data (Sec. 6) name MCD64A1 beside EFFIS.

25b's functions are used unchanged (region grid and forest mask, burned share of the 1/12-degree cells from 1/96-degree
subcells, the NNLS of GFC fire loss on monthly burned area, the season rule, the booking weights w_j, the block
bootstrap). Only the burned-area record changes:
  MCD64A1   monthly burn-date polygons (500 m pixels) of the windows Win03 (conterminous USA), Win20 (Australia) and
            Win08 (Europe), read from the downloaded archives through GDAL's /vsitar/ (no extraction), clipped to the
            region box; the month of a polygon is the month of its file
  years     the product begins in November 2000, so both records are used from January 2001; with 25's lags
            (GFC year minus ignition year -1..2) the booked GFC years are 2003-2022 for both
Runs per region: (a) perimeters from 2001, (b) MCD64A1 from 2001, same GFC years, same seed (25's 2025, one generator
per run). Check run: the pilot with the perimeters and all years reproduces 25b's season and weights.
Checks (they can fail): (1) the check run reproduces out/25b_season_booking.npz (pilot season months equal, w and the
bootstrap w equal to 1e-12); (2) every window has all 276 monthly files of 2001-2023; (3) the annual forest burned area
of the two records is positively correlated over 2001-2022 in every region.
Usage: python -I 41_mcd64_booking.py   (reads downloaded archives: run isolated; the project's own modules are
       loaded from the analysis directory by path)
Output: out/41_mcd64_booking.txt, .npz
"""
import datetime as dt
import glob
import importlib.util as ilu
import os
import sys

sys.path.append(r"C:\Users\DELL\AppData\Roaming\Python\Python312\site-packages")
import numpy as np  # noqa: E402
import pyogrio  # noqa: E402

HERE = r"D:\download\CoaR\analysis"
SRC = r"D:\download\CoaR\data_ext\mcd64a1_shp"
WIN = dict(pilot="Win03", se_australia="Win20", mediterranean="Win08")
FIRST = 2001


def load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


sys.path.insert(0, HERE)                     # 25 and 25b import nothing else from it; inserted for safety of order
m25b = load("m25b", os.path.join(HERE, "25b_season_booking.py"))
m25 = m25b.m25
say = m25.say
PERIM = dict(m25.READ)


def archives(win):
    out = {}
    for p in glob.glob(os.path.join(SRC, win, "*", "MCD64monthly.A*.tar.gz")):
        b = os.path.basename(p)
        y, doy = int(b[14:18]), int(b[18:21])
        d = dt.date(y, 1, 1) + dt.timedelta(doy - 1)
        out[(d.year, d.month)] = p
    return out


def mcd64_reader(win):
    files = archives(win)

    def read(box):
        import shapely
        dates, area, geoms = [], [], []
        bb = (box["lon"][0], box["lat"][0], box["lon"][1], box["lat"][1])
        for (y, m), p in sorted(files.items()):
            if y < FIRST:
                continue
            v = "/vsitar/" + p.replace("\\", "/") + "/" + os.path.basename(p).replace(".shapefiles.tar.gz", ".shp")
            meta, _, wkb, _ = pyogrio.raw.read(v, bbox=bb, columns=[])
            if wkb is None or len(wkb) == 0:
                continue
            g, ok = m25.to_geojson_4326(wkb, meta["crs"])
            sg = shapely.from_wkb(wkb[ok])
            lat = shapely.get_y(shapely.centroid(sg))
            ha = shapely.area(sg) * np.cos(np.deg2rad(lat)) * 111.32 ** 2 * 100
            dates += [f"{y}-{m:02d}-01"] * len(g)
            area += list(ha)
            geoms += g
        return m25.frame(dates, area, geoms, f"MCD64A1 {win} polygons in the box, from {FIRST}")
    return read


def perim_reader(src):
    def read(box):
        f = PERIM[src](box)
        f = f[f.year >= FIRST].copy()
        say(f"  kept from {FIRST}: {len(f):,} perimeters")
        return f
    return read


CAP = {}
BASE_STACK = m25.burn_stack


def burn_stack(G, f, years):
    B = BASE_STACK(G, f, years)
    la2, _ = np.meshgrid(G["lat"], G["lon"], indexing="ij")
    wc = np.cos(np.deg2rad(la2[G["forest"]]))
    CAP["annual"] = {y: sum(float((wc * B[(y, m)]).sum() / wc.sum()) for m in range(1, 13)) for y in years}
    return B


def one(name, r, label):
    rng = np.random.default_rng(m25.SEED)
    res = m25b.run(name, r, rng)
    res["annual"] = CAP.pop("annual")
    say(f"  [{label}] done")
    return res


def main():
    m25.burn_stack = burn_stack
    say(__doc__.split("\n")[0])
    ok = {}
    miss = {w: [(y, m) for y in range(FIRST, 2024) for m in range(1, 13) if (y, m) not in archives(w)] for w in WIN.values()}
    ok["2"] = not any(miss.values())
    say("monthly archives 2001-2023: " + "; ".join(f"{w} {276 - len(v)} of 276" + (f" (missing {v})" if v else "")
                                                   for w, v in miss.items()))
    z = np.load(m25b.OUT_NPZ)
    chk = one("pilot", m25.REGIONS["pilot"], "check: perimeters, all years")
    ok["1"] = (list(chk["months"]) == list(z["pilot_months"]) and np.abs(chk["w"] - z["pilot_w"]).max() < 1e-12
               and np.abs(chk["boot_w"] - z["pilot_boot_w"]).max() < 1e-12)
    say(f"check (1) the pilot check run reproduces 25b: {'PASS' if ok['1'] else 'FAIL'}")
    out, rows = {}, []
    for name, r in m25.REGIONS.items():
        for src in ("perimeters", "MCD64A1"):
            key = f"{name}_{src}"
            rr = dict(r, source=key)
            m25.READ[key] = perim_reader(r["source"]) if src == "perimeters" else mcd64_reader(WIN[name])
            out[key] = one(name, rr, key)
        a, b = out[f"{name}_perimeters"]["annual"], out[f"{name}_MCD64A1"]["annual"]
        ys = [y for y in range(FIRST, 2023) if y in a and y in b]
        x, y_ = np.array([a[y] for y in ys]), np.array([b[y] for y in ys])
        rho = float(np.corrcoef(x, y_)[0, 1])
        ok[f"3 {name}"] = rho > 0
        rows.append((name, rho, float(y_.sum() / x.sum())))
    say("")
    say("=" * 100)
    say("Summary: season (shortest run of months with >= 90% of the forest burned area) and booking of GFC fire loss,")
    say(f"GFC years with ignitions from {FIRST}; w_j = share of GFC year G's fire loss from the season ending in G + j")
    say(f"  {'region':14s} {'record':10s} {'season':8s} {'w(G-2)':>7s} {'w(G-1)':>7s} {'w(G)':>6s} {'w(G+1)':>7s} "
        f"{'outside':>7s} | {'w(G-1) 90%':>12s} {'w(G) 90%':>12s}")
    js = list(m25b.JS)
    for name in m25.REGIONS:
        for src in ("perimeters", "MCD64A1"):
            d = out[f"{name}_{src}"]
            w, bw, mo = d["w"], d["boot_w"], d["months"]
            i1, i0 = js.index(-1), js.index(0)
            say(f"  {name:14s} {src:10s} {m25.MON[mo[0] - 1]}-{m25.MON[mo[-1] - 1]:4s} "
                + " ".join(f"{100 * w[js.index(j)]:6.1f} " for j in js) + f"{100 * (1 - w.sum()):7.1f} | "
                f"{100 * np.percentile(bw[:, i1], 5):5.1f}-{100 * np.percentile(bw[:, i1], 95):5.1f}  "
                f"{100 * np.percentile(bw[:, i0], 5):5.1f}-{100 * np.percentile(bw[:, i0], 95):5.1f}")
    say("")
    say("annual forest burned area, MCD64A1 against the perimeters, 2001-2022: " + "; ".join(
        f"{n} correlation {rho:+.2f}, total ratio {ratio:.2f}" for n, rho, ratio in rows))
    say("checks: " + ", ".join(f"({k}) {'PASS' if v else 'FAIL'}" for k, v in ok.items()))
    say("all checks PASS" if all(ok.values()) else "CHECKS FAILED")
    root = r"D:\download\CoaR\out"
    with open(os.path.join(root, "41_mcd64_booking.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(m25.LOG) + "\n")
    np.savez(os.path.join(root, "41_mcd64_booking.npz"), js=np.array(js),
             **{f"{k}_{q}": v for k, d in out.items() for q, v in d.items() if q != "annual"},
             **{f"{k}_annual": np.array([[y, v] for y, v in sorted(d["annual"].items())]) for k, d in out.items()})
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
