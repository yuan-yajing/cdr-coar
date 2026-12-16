"""Generator of Supplementary Table stab:path: the century risk of the three regions with the warming,
other-disturbance multipliers and shared-response scale of SSP2-4.5 or SSP5-8.5 alone, from 45_pathways.py. Called
by tools_make_si_tables_lag.py, which replaces read() by its logged and guarded version. No number is typed by hand.
"""
import re

import si_tab_f as Fm
from si_tab_common import num, read, table

COLS = ("SSP2-4.5", "SSP5-8.5 (a)", "SSP5-8.5 (b)")
CAP = {"process": "Process", "interannual": "Interannual", "detrended": "Detrended", "trend-implied": "Trend-implied",
       "space-for-time": "Space-for-time"}
ORDER = ["process", "space-for-time", "detrended", "interannual", "trend-implied",
         "detrended, ceiling A", "interannual, ceiling A", "trend-implied, ceiling A"]


def label(nm):
    a, _, b = nm.partition(", ")
    return CAP[a] + (", " + b if b else "")


def path():
    body, se_max, warm = [], 0.0, []
    for g, lab in Fm.REG:
        t = read(f"45_pathways_{g}.txt")
        if t.rstrip().split("\n")[-2].strip() != "checks: PASS" or t.count("-> PASS") != 4:
            raise RuntimeError(f"45 {g}: checks")
        if re.findall(r"^  \((\d)\) ", t, re.M) != list("1234"):
            raise RuntimeError(f"45 {g}: check lines")
        w = {p: Fm.grab(rf"^  {p}: 2030s [0-9.]+ \| [0-9.]+ \| [0-9.]+ \(\d+ models\); 2080s ([0-9.]+) \| [0-9.]+ \| "
                        r"([0-9.]+) \(", t, f"45 {g} warming {p}") for p in ("ssp245", "ssp585")}
        wm = Fm.grab(r"^  main \(mean of the two\): 2030s [0-9.]+, 2080s ([0-9.]+) \(fire season\)", t, f"45 {g} main")[0]
        warm.append((lab, w["ssp245"][1], wm, w["ssp585"][1], w["ssp245"][0], w["ssp585"][0]))
        rows = {}
        for m in re.finditer(r"^  (\S.*?)\s{2,}([0-9.]+) \| (.*)$", t, re.M):
            cells = [c.strip() for c in m.group(3).split("|")]
            if m.group(1) in ORDER and len(cells) == 3:
                rows[m.group(1)] = (m.group(2), cells)
        want = [nm for nm in ORDER if g == "pilot" or "ceiling" not in nm]
        if sorted(rows) != sorted(want):
            raise RuntimeError(f"45 {g}: rows {sorted(rows)}")
        for k, nm in enumerate(want):
            ref, cells = rows[nm]
            out = [lab if k == 0 else "", label(nm), Fm.pc(ref)]
            for c in cells:
                if c == "--":
                    out.append("--")
                    continue
                m = re.fullmatch(r"([0-9.]+)\s+([+\-][0-9.]+)% \(([0-9.]+)\)", c)
                if m is None:
                    raise RuntimeError(f"45 {g} {nm}: cell {c!r}")
                se_max = max(se_max, float(m.group(3)))
                out.append(f"{Fm.pc(m.group(1))} ({num(m.group(2), 1, True)})")
            body.append(out)
    name = {"Pilot": "pilot", "South-east Australia": "south-east Australia", "Mediterranean": "Mediterranean"}
    wtxt = "; ".join(f"{name[lab]} {a}, {b} and {c}~K" for lab, a, b, c, _, _ in warm)
    gtxt = f"{warm[0][4]} and {warm[0][5]}~K"
    return table("path", "Climate pathway.", "Century $\\CoaR_{0.95}$ (\\% of the contracted cooling, change against "
                 "the main run in \\% in brackets) of uniform afforestation over 2021--2120 with the fire-season "
                 "warming, the other-disturbance multipliers and the scale of their shared climate response of "
                 "SSP2-4.5 or SSP5-8.5 alone, in place of the mean of the two used in the main run, on the random "
                 "numbers of the main run. The fire-season warming of the cells in the 2080s relative to 2001--2022 "
                 f"is, under SSP2-4.5, in the main run and under SSP5-8.5: {wtxt} (global annual mean {gtxt} under "
                 "SSP2-4.5 and SSP5-8.5). ISIMIP3b has no SSP2-4.5 fire simulations, so the process response and the "
                 "scale of the shared fire response stay at their SSP3-7.0 values except in the last column, which "
                 "takes those of SSP5-8.5. The pilot has the LANDFIRE bound, the other regions no bound; the "
                 f"bootstrap standard errors of the changes are at most {se_max:.1f}\\%.", "llrrrr",
                 [["Region", "Response", "Main", "SSP2-4.5", "SSP5-8.5", "SSP5-8.5, own $\\sigma_{\\mathrm{fire}}$"]],
                 body, size="\\footnotesize")
