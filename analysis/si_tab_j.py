"""Generator of Supplementary Table stab:regsens: the sensitivities of the century risk that stab:sens
gives for the pilot, for south-east Australia and the Mediterranean -- estimation uncertainty (44a), drought (44b)
and regrowth after fire (44d, with 44c's reference height). Called by tools_make_si_tables_lag.py, which replaces
read() by its logged and guarded version. No number is typed by hand.
"""
import re

import si_tab_f as Fm
from si_tab_common import block, merge, num, read, table

REG = Fm.REG[1:]
F = Fm.F
RESP = ("interannual", "detrended", "trend-implied", "space-for-time")
DROUGHT = {**Fm.DROUGHT, "interannual": "Interannual"}      # the regions' runs have no main case
CAP = {"process": "Process", "interannual": "Interannual", "detrended": "Detrended", "trend-implied": "Trend-implied",
       "space-for-time": "Space-for-time"}


def passed(t, what):
    if t.rstrip().split("\n")[-2].strip() != "checks: PASS":
        raise RuntimeError(f"{what}: checks did not pass")


def uncertainty():
    body = []
    for g, lab in REG:
        t = read(f"44a_region_uncertainty_{g}.txt")
        passed(t, f"44a {g}")
        p = Fm.grab(r"^  process\s+([0-9.]+)\s+([0-9.]+) \|\s*$", t, f"44a {g} process")
        body.append([lab, "Process", Fm.pc(p[0]), Fm.pc(p[1], 2), "--", "--", "--", "--"])
        for nm in RESP:
            m = Fm.grab(rf"^  {nm}\s+([0-9.]+)\s+([0-9.]+) \|\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+[0-9.]+\s+[0-9.]+ \| "
                        rf"([0-9.]+)-([0-9.]+) \(ref ([0-9.]+)\)", t, f"44a {g} {nm}")
            body.append(["", CAP[nm], Fm.pc(m[0]), Fm.pc(m[1], 2), Fm.pc(m[2]), Fm.pc(m[3]), Fm.pc(m[4]),
                         f"{Fm.mult(m[5])}--{Fm.mult(m[6])} ({Fm.mult(m[7])})"])
    return table("regsensunc", "Estimation uncertainty.", "Century $\\CoaR_{0.95}$ (\\% of the contracted cooling) "
                 "at the posterior means of the region's fits and its Monte Carlo standard error, and over 200 "
                 "posterior draws of the fitted frequency and severity models run on the same random numbers: "
                 "median and 5th and 95th percentiles; the last column gives the 5th--95th percentiles of the 2080s "
                 "cell-median fire multiplier over the draws, with its value at the posterior means.", "llrrrrrl",
                 [["Region", "Response", "At means", "MC s.e.", "Median", "5\\%", "95\\%", "2080s multiplier"]], body,
                 size="\\scriptsize")


def drought():
    body = []
    for g, lab in REG:
        full = read(f"44b_drought_{g}.txt")
        passed(full, f"44b {g}")
        rows = block(full, "vs interannual\n", "\ncheck (1)").strip("\n").split("\n")
        if len(rows) != len(Fm.DROUGHT) or full.count(": PASS") != 4:
            raise RuntimeError(f"44b {g}: rows or checks")
        for k, line in enumerate(rows):
            m = Fm.grab(r"^  (\S.*?)\s{2,}" + r"\s+".join([F] * 6) + r"%$", line, f"44b {g} row")
            body.append([lab if k == 0 else "", DROUGHT[m[0]], m[1], Fm.mult(m[2]), m[3], m[4], Fm.pc(m[5]),
                         num(m[6], 1, True)])
    return table("regsensdrought", "Drought.", "Median fire multipliers of the cells in the 2030s and 2080s, the "
                 "implied rate response per K of 2080s fire-season warming, and the century risk (\\% of the "
                 "contracted cooling) with its change relative to the interannual response, as for the pilot "
                 "(Methods, Drought); $D$ is the booking-weighted SPEI-12 ending with the last month of each fire "
                 "season that can be booked in the year.", "llrrrrrr",
                 [["Region", "Case", "2030s", "2080s", "Per K", "P(rev.)", "$\\CoaR_{0.95}$", "$\\Delta$ (\\%)"]], body,
                 size="\\scriptsize")


def regrowth():
    body, href = [], {}
    pat = r"^  (process|space-for-time|interannual|detrended|trend-implied)\s+([0-9.]+)\s+([0-9.]+) \| ([0-9.]+) \| (.*)$"
    for g, lab in REG:
        t = read(f"44d_regrowth_{g}.txt")
        passed(t, f"44d {g}")
        href[g] = Fm.grab(r"reference height \(44c, pooled 2000 canopy height\) ([0-9.]+) m", t, f"44d {g} href")[0]
        k = 0
        for m in re.finditer(pat, t, re.M):
            x = m.groups()
            rest = re.findall(r"([0-9.]+) \(([+\-0-9.]+)%\)", x[4])
            if len(rest) != 5:
                raise RuntimeError(f"44d {g} row")
            body.append([lab if k == 0 else "", CAP[x[0]], x[1], x[2], Fm.pc(x[3])]
                        + [f"{Fm.pc(a)} ({num(b, 1, True)})" for a, b in rest])
            k += 1
        if k != 5:
            raise RuntimeError(f"44d {g}: {k} rows")
    return table("regsensregrow", "Regrowth after fire.", "Century $\\CoaR_{0.95}$ (\\% of the contracted cooling, "
                 "change in \\% in brackets) when the stand regrows after each stand-replacing event, as for the "
                 "pilot, with the recovered fraction of Lee et al.\\ at 1, 2 and 4\\% per year, of the regional "
                 "equations of ref.~\\citep{Zang2024} (Australia, broadleaf evergreen; for the Mediterranean, Europe, "
                 "whose vegetation type is boreal) against the mean "
                 "canopy height of 2000 of the region's tree pixels (" + f"{href['se_australia']} and "
                 f"{href['mediterranean']}~m" + "), and of Lee's 2\\% with regeneration failure at half of the "
                 "events; probability of at least one event and mean number of events per cell.", "llrrrrrrrr",
                 [["Region", "Response", "P(rev.)", "Events", *Fm.REGROW]], body, size="\\scriptsize")


def regsens():
    return merge("regsens", "Sensitivity of the century risk in the other fire regions.", "Uniform afforestation "
                 "on the cells of south-east Australia and the Mediterranean over 2021--2120 under SSP3-7.0 without a "
                 "bound on the fire rate and with the booking-weighted fire-season temperature; 4,000 realizations on "
                 "the random numbers of the century model of Supplementary Table~\\ref{stab:regions}.",
                 [(None, uncertainty()), (None, drought()), (None, regrowth())])
