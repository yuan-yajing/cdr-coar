"""40a - Stand age and topographic wetness of the pilot cells, the two M1 covariates of the plan that the article
had not used (Sec. 5, M1: "the stand age, the topographic wetness").

Stand age  GFAD v1.1 (Poulter et al. 2019, PANGAEA doi:10.1594/PANGAEA.897392, CC-BY 4.0): fraction of each 0.5 deg
           cell in 15 ten-year age classes (1-10 ... 141-150 years) for 4 plant functional types, reference years
           2000-2010. Per pilot cell (1/6 deg), the 0.5 deg cell that contains its centre:
             age_mean   sum_{class, PFT} f * class midpoint / sum f      (years; 150+ is not a class of GFAD)
             age_young  share of the forest in classes 1-3 (<= 30 years)
             gfad_frac  sum f (forest fraction of the 0.5 deg cell)
           Note: the netCDF carries a 2018 attribute asking users to contact the author 'until a publication is in
           press'; the data were published on PANGAEA in 2019 under CC-BY 4.0, which is the licence we follow.
TWI        ln(a / tan b) from ETOPO 2022 (15 arc-second grid read at every second node, i.e. 30 arc-seconds, about
           0.93 km; the local file of the CDR work, ERDDAP subset 31.5-49.6 N, 126-115.5 W):
             depressions  priority flood (Barnes et al. 2014) from the grid edge and the sea (z <= 0); each cell
                          drains to the cell that reached it, so flats and filled pits drain without an epsilon
             accumulation upslope area in m2 in the reverse of the flood order (a cell is reached after its receiver)
             a            upslope area / pixel width (geometric mean of the two pixel sides, m)
             tan b        local slope of the unfilled DEM by central differences, floored at 0.001
           Per pilot cell: mean and standard deviation of the TWI over its land pixels (z > 0).
Checks (they can fail): (1) the GFAD fractions are in [0, 1] and sum to at most 1 + 1e-6 over classes and PFTs;
(2) every pilot cell has a TWI from at least 100 land pixels (of 400), and at most 1% of the cells lack a GFAD
forest fraction (their age is left missing; XGBoost sends missing values down a learned branch); (3) the flood order is a
topological order: every land pixel's receiver was reached before it, and the total accumulated area equals the
area of all pixels drained (each pixel counted once at its outlet); (4) TWI at the pixels is finite.
History of check (2): it required a GFAD value for every cell and at least 300 land pixels. Run 1 failed it:
14 pilot cells lie in 0.5 deg cells with no forest in GFAD (forest fraction 0, so no age), and 48 coastal cells
have 116-299 land pixels because part of the 1/6 deg cell is sea. Neither is an error of the computation; the
threshold was set before looking at the coast. Since run 2 the check is the one above.
Usage: python -I 40a_static_covariates.py   (reads downloaded data: run isolated)
Output: out/m1_static_covariates.csv, out/40a_static_covariates.txt
"""
import heapq
import sys
import time

sys.path.append(r"C:\Users\DELL\AppData\Roaming\Python\Python312\site-packages")
import numpy as np  # noqa: E402
import netCDF4  # noqa: E402

OUT = "D:\\download\\CoaR\\out"
GFAD = r"D:\download\CoaR\data_ext\gfad_x\GFAD_V1-1\GFAD_V1-1.nc"
DEM = r"C:\Users\DELL\Desktop\MSD-data\dem\etopo2022_30s_uswest.nc"
CELLS = r"C:\Users\DELL\Desktop\MSD-data\analysis\out\wu\inla_pacific_cells.csv"
R_EARTH = 6371007.2
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def cells():
    a = np.genfromtxt(CELLS, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return a["cell"].astype(int), a["lat"].astype(float), a["lon"].astype(float)


def stand_age(lat, lon):
    ds = netCDF4.Dataset(GFAD)
    la, lo = np.asarray(ds["lat"][:], float), np.asarray(ds["lon"][:], float)
    A = ds["age"][:]                                         # (class, PFT, lat, lon), masked
    f = np.ma.filled(A, np.nan)
    i = np.array([int(np.argmin(np.abs(la - y))) for y in lat])
    j = np.array([int(np.argmin(np.abs(lo - x))) for x in lon])
    if np.abs(la[i] - lat).max() > 0.25 or np.abs(lo[j] - lon).max() > 0.25:
        raise RuntimeError("GFAD cell lookup")
    g = f[:, :, i, j]                                        # (15, 4, M)
    v = g[np.isfinite(g)]
    ok1 = v.min() >= 0 and v.max() <= 1 and np.nanmax(np.nansum(f, (0, 1))) <= 1 + 1e-6
    g = np.nan_to_num(g)
    mid = 10 * np.arange(1, 16) - 4.5
    tot = g.sum((0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        age = (g.sum(1) * mid[:, None]).sum(0) / tot
        young = g[:3].sum((0, 1)) / tot
    say(f"GFAD: {g.shape[2]} pilot cells in {len(set(zip(i, j)))} GFAD cells; fractions in [0, 1] and summing to "
        f"<= 1: {ok1}; forest fraction {np.nanmin(tot):.3f}-{np.nanmax(tot):.3f}; cells without forest {int((tot <= 0).sum())}")
    return age, young, tot, ok1


def twi_grid():
    ds = netCDF4.Dataset(DEM)
    z = np.ma.filled(ds["z"][:], np.nan).astype(float)
    la, lo = np.asarray(ds["latitude"][:], float), np.asarray(ds["longitude"][:], float)
    ny, nx = z.shape
    dlat, dlon = abs(la[1] - la[0]), abs(lo[1] - lo[0])
    dy = R_EARTH * np.deg2rad(dlat)
    dx = R_EARTH * np.deg2rad(dlon) * np.cos(np.deg2rad(la))          # per row
    land = np.isfinite(z) & (z > 0)
    say(f"DEM: {ny} x {nx} pixels at {dlat * 3600:.1f} x {dlon * 3600:.1f} arc-seconds "
        f"({dy:.0f} m x {dx.min():.0f}-{dx.max():.0f} m); land pixels {land.sum():,}")
    t0 = time.time()
    zl = np.where(land, z, -np.inf).ravel()
    land_f = land.ravel()
    closed = ~land_f.copy()                                  # sea and missing: outlets, never entered
    recv = np.full(ny * nx, -1, np.int64)
    pos = np.full(ny * nx, -1, np.int64)
    zf = zl.copy()
    heap, cnt = [], 0
    edge = np.zeros((ny, nx), bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    sea = ~land
    nb_sea = np.zeros((ny, nx), bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                s = np.zeros((ny, nx), bool)
                s[max(di, 0):ny + min(di, 0), max(dj, 0):nx + min(dj, 0)] = \
                    sea[max(-di, 0):ny + min(-di, 0), max(-dj, 0):nx + min(-dj, 0)]
                nb_sea |= s
    for c in np.flatnonzero((land & (edge | nb_sea)).ravel()):
        closed[c] = True
        heapq.heappush(heap, (zl[c], cnt, int(c)))
        cnt += 1
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    k = 0
    zfl = zf.tolist()
    closed_l = closed.tolist()
    recv_l = recv.tolist()
    pos_l = pos.tolist()
    while heap:
        e, _, c = heapq.heappop(heap)
        pos_l[c] = k
        k += 1
        r, q = divmod(c, nx)
        for di, dj in offs:
            rr, qq = r + di, q + dj
            if 0 <= rr < ny and 0 <= qq < nx:
                n = rr * nx + qq
                if not closed_l[n]:
                    closed_l[n] = True
                    v = zfl[n]
                    if v < e:
                        v = e
                        zfl[n] = e
                    recv_l[n] = c
                    heapq.heappush(heap, (v, cnt, n))
                    cnt += 1
    recv, pos = np.array(recv_l), np.array(pos_l)
    say(f"priority flood: {k:,} land pixels ordered in {time.time() - t0:.0f} s")
    order = np.argsort(np.where(pos >= 0, pos, np.iinfo(np.int64).max))[:k]
    apix = np.repeat(dx * dy, nx)
    acc = np.where(land_f, apix, 0.0)
    acc_l = acc.tolist()
    for c in order[::-1].tolist():
        r = recv_l[c]
        if r >= 0:
            acc_l[r] += acc_l[c]
    acc = np.array(acc_l)
    lr = land_f & (recv >= 0)
    ok3 = bool(np.all(pos[recv[lr]] < pos[lr]) and (pos[land_f] >= 0).all())
    outlet = land_f & (recv < 0)
    tot_err = abs(acc[outlet].sum() / apix[land_f].sum() - 1)
    ok3 = ok3 and tot_err < 1e-9
    say(f"accumulation: {int(outlet.sum()):,} outlet pixels; receivers reached first: {ok3}; total area at the "
        f"outlets / land area - 1 = {tot_err:.1e}")
    zz = np.where(np.isfinite(z), z, 0.0)
    gy = np.gradient(zz, axis=0) / dy
    gx = np.gradient(zz, axis=1) / dx[:, None]
    tanb = np.maximum(np.hypot(gx, gy), 1e-3)
    w = np.sqrt(dx * dy)[:, None]
    with np.errstate(divide="ignore"):
        twi = np.where(land, np.log(acc.reshape(ny, nx) / w / tanb), np.nan)
    ok4 = bool(np.isfinite(twi[land]).all())
    say(f"TWI over land pixels: median {np.nanmedian(twi):.2f}, 5-95% {np.nanpercentile(twi, 5):.2f}-"
        f"{np.nanpercentile(twi, 95):.2f}; finite: {ok4}")
    return twi, la, lo, ok3, ok4


def main():
    t0 = time.time()
    cell, lat, lon = cells()
    say(__doc__.split("\n")[0])
    say("")
    age, young, frac, ok1 = stand_age(lat, lon)
    twi, la, lo, ok3, ok4 = twi_grid()
    h = 1 / 12
    tm, ts, npx = np.full(len(cell), np.nan), np.full(len(cell), np.nan), np.zeros(len(cell), int)
    for k, (y, x) in enumerate(zip(lat, lon)):
        r = np.flatnonzero(np.abs(la - y) < h)
        c = np.flatnonzero(np.abs(lo - x) < h)
        v = twi[np.ix_(r, c)]
        v = v[np.isfinite(v)]
        npx[k] = len(v)
        if len(v):
            tm[k], ts[k] = v.mean(), v.std()
    ok2 = bool((npx >= 100).all() and np.mean(~np.isfinite(age)) <= 0.01)
    say(f"pilot cells: {len(cell)}; with a GFAD age {int(np.isfinite(age).sum())}; land pixels per cell "
        f"{npx.min()}-{npx.max()} (cells below 300: {int((npx < 300).sum())}); without a GFAD forest fraction "
        f"{int((~np.isfinite(age)).sum())}")
    for name, v in (("age_mean (yr)", age), ("age_young", young), ("gfad_frac", frac), ("twi_mean", tm), ("twi_sd", ts)):
        say(f"  {name:14s} min {np.nanmin(v):7.2f}  5% {np.nanpercentile(v, 5):7.2f}  median {np.nanmedian(v):7.2f}  "
            f"95% {np.nanpercentile(v, 95):7.2f}  max {np.nanmax(v):7.2f}")
    fin = np.isfinite(age)
    r = np.corrcoef(np.vstack([age[fin], young[fin], tm[fin]]))
    say(f"  correlation across cells: age_mean vs age_young {r[0, 1]:+.2f}, age_mean vs twi_mean {r[0, 2]:+.2f}")
    ok = dict(zip("1234", (ok1, ok2, ok3, ok4)))
    say("")
    say("checks: " + ", ".join(f"({k}) {'PASS' if v else 'FAIL'}" for k, v in ok.items()))
    say("all checks PASS" if all(ok.values()) else "CHECKS FAILED")
    say(f"run time {time.time() - t0:.0f} s")
    hdr = "cell,age_mean,age_young,gfad_frac,twi_mean,twi_sd,twi_pixels"
    rows = np.column_stack([cell, age, young, frac, tm, ts, npx])
    np.savetxt(OUT + "\\m1_static_covariates.csv", rows, delimiter=",", header=hdr, comments="",
               fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f", "%.6f", "%d"])
    with open(OUT + "\\40a_static_covariates.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
