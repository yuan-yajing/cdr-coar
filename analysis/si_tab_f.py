"""Generators of Supplementary Tables stab:sens and stab:regions (fire-temperature convention lag), called
by tools_make_si_tables_lag.py, which replaces read() by its logged and guarded version. No number is typed by hand.
  sens     34b_coar_uncertainty_lag (its checks (1)-(2) were revisited by 34b2, which must end "34b's numbers stand"),
           35a_drought_lag, 35b_regrowth
  regions  25b_season_booking, 26g_season_ratio_region, 26d_m1_summary_region, m1r_<region>_<conv>_<resp>_total_fixed
           (marginal likelihoods), 26f_loyo_summary, 30b_century_region (no floor; copula parameters, whose correlation
           at 100 km is checked against 29's), 34d_closed_forms, 31_cross_region, 32b_retro_region_<region>
"""
import math
import os
import re

import pandas as pd

from si_tab_common import OUT, block, merge, num, read, table

REG = [("pilot", "Pilot"), ("se_australia", "South-east Australia"), ("mediterranean", "Mediterranean")]
F = r"([+\-]?[0-9.]+)"


def mult(x):
    x = float(x)
    return f"{x:.2f}" if x < 10 else f"{x:,.1f}" if x < 1000 else f"{x:,.0f}"


def pc(x, nd=1):
    return f"{100 * float(x):.{nd}f}"


def grab(pattern, text, what):
    m = re.search(pattern, text, re.M)
    if m is None:
        raise RuntimeError(f"not found: {what}")
    return m.groups()


def uncertainty():
    if "34b's numbers stand" not in read("34b2_checks.txt"):
        raise RuntimeError("34b2 does not clear 34b's checks")
    t = read("34b_coar_uncertainty_lag.txt")
    g = grab(r"^  process\s+([0-9.]+)\s+([0-9.]+) \|\s*$", t, "34b process")
    body = [["Process", pc(g[0]), pc(g[1], 2), "--", "--", "--", "--"]]
    pat = (r"^  (interannual|detrended|trend-implied|space-for-time)(, ceiling A)?\s+([0-9.]+)\s+([0-9.]+) \|\s+"
           r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+) \| ([0-9.]+)-([0-9.]+) \(ref ([0-9.]+)\)")
    for m in re.finditer(pat, t, re.M):
        g = m.groups()
        lab = g[0].capitalize() + (", ceiling A" if g[1] else "")
        body.append([lab, pc(g[2]), pc(g[3], 2), pc(g[4]), pc(g[5]), pc(g[6]), f"{mult(g[9])}--{mult(g[10])} ({mult(g[11])})"])
    if len(body) != 8:
        raise RuntimeError(f"34b: {len(body)} rows")
    return table("sensunc", "Estimation uncertainty.", "Century $\\CoaR_{0.95}$ (\\% of the contracted cooling) of "
                 "uniform afforestation with the response at the posterior means of the fits and its Monte Carlo "
                 "standard error, and over 200 posterior draws of the fitted frequency and severity models, each "
                 "run through the century engine on the same random numbers: median and 5th and 95th percentiles; "
                 "the last column gives the 5th--95th percentiles of the 2080s cell-median fire multiplier over "
                 "the draws, with its value at the posterior means.", "lrrrrrl",
                 [["Response", "At means", "MC s.e.", "Median", "5\\%", "95\\%", "2080s multiplier"]], body,
                 size="\\footnotesize")


DROUGHT = {"process": "Process models", "interannual": "Interannual (main)",
           "interannual + fwi/sm co-movement": "Interannual, fire weather and soil moisture following temperature",
           "eq11: temperature only": "Drought fit, temperature only",
           "eq11: + CMIP6 dD": "Drought fit, projected change of $D$",
           "eq11: + CMIP6 dD unadjusted": "Drought fit, projected change of $D$ without adjustment",
           "eq11: + D co-movement": "Drought fit, $D$ following temperature"}


def drought():
    t = block(read("35a_drought_lag.txt"), "vs interannual\n", "\ncheck (1)")
    rows, full = t.strip("\n").split("\n"), read("35a_drought_lag.txt")
    if len(rows) != len(DROUGHT) or "FAIL" in full or full.count(": PASS") != 3:
        raise RuntimeError("35a: rows or checks")
    body = []
    for line in rows:
        g = grab(r"^  (\S.*?)\s{2,}" + r"\s+".join([F] * 6) + r"%$", line, "35a row")
        body.append([DROUGHT[g[0]], g[1], mult(g[2]), g[3], g[4], pc(g[5]), num(g[6], 1, True)])
    return table("sensdrought", "Drought.", "Median fire multipliers of the cells in the 2030s and 2080s, the implied "
                 "rate response per K of 2080s fire-season warming, and the century risk (\\% of the contracted "
                 "cooling) with its change relative to the interannual response (Methods, Drought).", "lrrrrrr",
                 [["Case", "2030s", "2080s", "Per K", "P(rev.)", "$\\CoaR_{0.95}$", "$\\Delta$ (\\%)"]], body,
                 size="\\footnotesize")


REGROW = ["None", "Lee, 1\\%", "Lee, 2\\%", "Lee, 4\\%", "Zang", "Lee, 2\\%, failure 0.5"]


def regrowth():
    t = read("35b_regrowth.txt")
    if "FAIL" in t or t.count("PASS") != 3:
        raise RuntimeError("35b checks")
    body = []
    pat = r"^  (process|space-for-time|interannual|detrended, ceiling A|interannual, ceiling A|trend-implied, ceiling A)" \
          r"\s+([0-9.]+)\s+([0-9.]+) \| ([0-9.]+) \| (.*)$"
    for m in re.finditer(pat, t, re.M):
        g = m.groups()
        rest = re.findall(r"([0-9.]+) \(([+\-0-9.]+)%\)", g[4])
        if len(rest) != 5:
            raise RuntimeError("35b row")
        body.append([g[0][0].upper() + g[0][1:], g[1], g[2], pc(g[3])]
                    + [f"{pc(a)} ({num(b, 1, True)})" for a, b in rest])
    if len(body) != 6:
        raise RuntimeError(f"35b: {len(body)} rows")
    return table("sensregrow", "Regrowth after fire.", "Century $\\CoaR_{0.95}$ (\\% of the contracted cooling, "
                 "change in \\% in brackets) when the stand regrows after each stand-replacing event and can be lost "
                 "again, with the recovered fraction of Lee et al.\\ at a regrowth rate of 1, 2 and 4\\% per year, "
                 "of the North American montane equations of ref.~\\citep{Zang2024} and of Lee's 2\\% with "
                 "regeneration failure at half of the events (Methods, Regrowth after fire); probability of at "
                 "least one event and mean number of events per cell.", "lrrrrrrrr",
                 [["Response", "P(rev.)", "Events", *REGROW]], body, size="\\footnotesize")


def sens():
    return merge("sens", "Sensitivity of the century risk.", "Uniform afforestation on the pilot cells over "
                 "2021--2120 under SSP3-7.0 with the LANDFIRE bound and the booking-weighted fire-season temperature; "
                 "4,000 realizations on the random numbers of the main run.",
                 [(None, uncertainty()), (None, drought()), (None, regrowth())])
def region_block(text, start, g):
    i = text.index(start)
    j = text.find("=====", i)
    return text[i:j if j > 0 else len(text)]


def records():
    t, t26 = read("25b_season_booking.txt"), read("26d_m1_summary_region.txt")
    body = []
    for g, lab in REG:
        b = region_block(t, f"{g}: box", g)
        rec = grab(r"; record (\w+)", b, "record")[0]
        y0, y1 = grab(r"GFC years (\d{4})-(\d{4})", b, "years")
        se, nm, sh = grab(r"all GFC years: season \(>= 90% of forest burned area\) (\S+) \((\d) months, ([0-9.]+)%\)",
                          b, "season")
        w = grab(r"booking with season \S+: GFC year G holds ([0-9.]+)% from the season ending in G-2, ([0-9.]+)% "
                 r"from the season ending in G-1, ([0-9.]+)% from the season ending in G, ([0-9.]+)% from the season "
                 r"ending in G\+1, ([0-9.]+)% from months outside the season", b, "booking")
        bs = grab(r"booking \(season fixed\) 90%: j=-2 ([0-9.]+)%-([0-9.]+)%, j=-1 ([0-9.]+)%-([0-9.]+)%, j=\+0 "
                  r"([0-9.]+)%-([0-9.]+)%", b, "bootstrap")
        cells = grab(rf"^{g}: ([0-9,]+) cells", t26, "cells")[0]
        body.append([lab, {"mtbs": "MTBS", "ga": "GA", "effis": "EFFIS"}[rec], cells, f"{y0}--{y1}",
                     se.replace("-", "--"), sh, w[0], w[1], w[2], w[3], w[4], f"{bs[4]}--{bs[5]}"])
    return table("regrec", "Fire records and booking.", "Forest cells of the analysis, years of the loss record used for the booking, the fire "
                 "season "
                 "(the shortest run of months holding at least 90\\% of the forest area burned in the dated "
                 "perimeters of MTBS \\citep{Eidenshink2007}, GA \\citep{GA2024Bushfire} and EFFIS "
                 "\\citep{SanMiguel2012}) and its share, and the share (\\%) of the fire loss booked in year $G$ "
                 "that comes from the season ending in $G - 2$, $G - 1$, $G$ and $G + 1$ or from months outside "
                 "the season, with the 90\\% block-bootstrap interval of the share of the season ending in $G$ "
                 "(Methods, Booking of fire loss to fire seasons).", "llrllrrrrrrl",
                 [["Region", "Record", "Cells", "Booked years", "Season", "In season", "$G - 2$", "$G - 1$", "$G$", "$G + 1$",
                   "Outside", "$G$, 90\\%"]], body, size="\\scriptsize")
def mlik(g, conv, resp):
    f = os.path.join(OUT, f"m1r_{g}_{conv}_{resp}_total_fixed.csv")
    return float(pd.read_csv(f, float_precision="round_trip").set_index("name").loc["mlik", "mean"])


def response():
    t26, t26g, t26f = read("26d_m1_summary_region.txt"), read("26g_season_ratio_region.txt"), read("26f_loyo_summary.txt")
    body, notes = [], []
    pat = rf"^    (cur|lag)\s+(total|detrended)\s+treg\s+{F} \[{F},{F}\]\s+{F} \[{F},{F}\]\s+{F} \[{F},{F}\]"
    for g, lab in REG:
        ratio = float(grab(rf"^{g}\s+season .*?2080s ratio_rg ([0-9.]+)", t26g, "ratio")[0])
        b = region_block(t26, f"{g}: ", g)
        fire = b[b.index("  fire:"):b.index("  other:")]
        e = {(m.group(1), m.group(2)): [float(x) for x in m.groups()[2:]] for m in re.finditer(pat, fire, re.M)}
        lt, ld, ct = e[("lag", "total")], e[("lag", "detrended")], e[("cur", "total")]
        dml = [mlik(g, "lag", r) - mlik(g, "cur", r) for r in ("ev_fire", "sev_fire")]
        f = region_block(t26f, f"\n{g}\n", g)
        lagf = f[f.index("  lag: full record"):f.index("  cur: full record")]
        full = float(grab(rf"lag: full record {F}", lagf, "loyo full")[0])
        if abs(full - lt[6]) > 5e-4:
            raise RuntimeError(f"26f vs 26d {g}: {full} {lt[6]}")
        lo, hi = grab(rf"range over the 22 drops {F} to {F}", lagf, "loyo range")
        body.append([lab, f"{ratio:.2f}", f"{num(lt[6], 2, True)} [{num(lt[7], 2)}, {num(lt[8], 2)}]",
                     num(lt[0], 2, True), num(lt[3], 2, True), num(ratio * lt[6], 2, True), num(ratio * ld[6], 2, True),
                     num(ratio * ct[6], 2, True), num(dml[0], 1, True), num(dml[1], 1, True),
                     f"{num(ratio * float(lo), 2)}--{num(ratio * float(hi), 2)}"])
        m = re.search(rf"dropping (\d{{4}}) AND (\d{{4}}) \(([0-9.]+)% of the fire loss\): {F}", lagf)
        if m:
            notes.append(f"{lab}: without {m.group(1)} and {m.group(2)}, which hold {float(m.group(3)):.0f}\\% of the "
                         f"fire loss, {num(ratio * float(m.group(4)), 2)} per K of global warming.")
    return table("regresp", "Fire response.", "Fire-season warming per K of global warming (2080s), the elasticity of "
                 "the expected fire-loss rate to the regional interannual anomaly of the booking-weighted fire-season "
                 "temperature (per K of regional warming, 95\\% interval) with its frequency and severity "
                 "coefficients, the elasticity per K of global warming for the interannual and the detrended anomaly "
                 "and with the temperature of the booking year, the difference of the log marginal likelihood of "
                 "the fits with the booking-weighted and the booking-year temperature (frequency and severity parts; "
                 "positive favours the booking weights) and the range of the global elasticity when one year of "
                 "the 22 is left out.", "lrlrrrrrrrl",
                 [["Region", "Ratio", "Regional (95\\%)", "$\\beta_{\\mathrm{freq}}$", "$\\beta_{\\mathrm{sev}}$",
                   "Global", "Detrended", "Booking year", "$\\Delta$ML freq.", "$\\Delta$ML sev.", "Leave one out"]],
                 body, notes=" ".join(notes) or None, size="\\scriptsize")
RESP = ["process", "space-for-time", "detrended", "interannual", "trend-implied"]


def rho(d, a1, l1, a2, l2):
    return a1 * math.exp(-d / l1) + a2 * math.exp(-d / l2)


def century():
    t30, t34 = read("30b_century_region.txt"), read("34d_closed_forms.txt")
    body = []
    for g, lab in REG:
        b = region_block(t30, f"=\n{g}: ", g)
        nu, a1, l1, a2, l2 = grab(r"t copula nu (\d+), a1 ([0-9.]+) l1 ([0-9.]+) km, a2 ([0-9.]+) l2 ([0-9.]+) km", b, "cop")
        par = [float(x) for x in (a1, l1, a2, l2)]
        if g != "pilot":                                # 29's table at the same nu (the pilot's 29 run has none)
            r29 = grab(rf"^\s+{nu}\.0\s+" + r"\s+".join([F] * 10) + r"\s*$", read(f"29_tail_{g}.txt"), "29 row")
            if abs(rho(100, *par) - float(r29[7])) > 1e-3:
                raise RuntimeError(f"rho(100 km) {g}: {rho(100, *par)} vs 29 {r29[7]}")
        c = {k: grab(rf"^  no floor\s+(-|lag)\s+{k}\s+{F}\s+{F}\s+{F}", b, k)[3] for k in RESP}
        i = t34.index(f"\n{g}: ")
        d = t34[i:min([j for j in (t34.find(f"\n{h}: ", i + 1) for h, _ in REG) if j > i] + [t34.index("\nall checks")])]
        q = {(m.group(1), m.group(2)): (m.group(3), m.group(4)) for m in re.finditer(
            r"^  (process|lag interannual)\s+(article sigma|sigma = 0)\s+Eq\.13.*\n\s+Eq\.15: .*?rho_L ([0-9.]+) .*?"
            r"M_eff ([0-9.]+) ", d, re.M)}
        if len(q) != 4:
            raise RuntimeError(f"34d {g}: {len(q)}")
        pr = lambda s, i, nd: f"{float(q[('process', s)][i]):.{nd}f} / {float(q[('lag interannual', s)][i]):.{nd}f}"
        body.append([lab] + [pc(c[k]) for k in RESP] + [nu, f"{rho(100, *par):.3f}", pr("article sigma", 0, 2),
                                                          pr("article sigma", 1, 1), pr("sigma = 0", 0, 2),
                                                          pr("sigma = 0", 1, 1)])
    return table("regcent", "Century risk and dependence.", "Century $\\CoaR_{0.95}$ (\\% of the contracted cooling) "
                 "of uniform afforestation on the cells of each region over 2021--2120 under SSP3-7.0 without a lower "
                 "bound of the fire rate, by temperature response (4,000 realizations); degrees of freedom $\\nu$ "
                 "of the $t$ copula and the correlation of its latent variables at 100~km; and, for the process and "
                 "the interannual response, the mean correlation $\\bar\\rho_L$ of the century losses of two cells "
                 "and the effective number of independent cells $M_{\\mathrm{eff}}$ of equation~(\\ref{eq:meff}) of "
                 "the Methods, with the shared climate multiplier and without it ($\\sigma_j = 0$); for the pilot "
                 "these two are computed with the LANDFIRE bound.", "lrrrrrrrllll",
                 [["Region", "Process", "Space for time", "Detrended", "Interannual", "Trend", "$\\nu$",
                   "$\\rho$(100 km)", "$\\bar\\rho_L$", "$M_{\\mathrm{eff}}$", "$\\bar\\rho_L$, $\\sigma_j = 0$",
                   "$M_{\\mathrm{eff}}$, $\\sigma_j = 0$"]], body,
                 size="\\scriptsize")
RLAB = {"process": "Process", "space-for-time": "Space for time", "detrended": "Detrended",
        "interannual": "Interannual", "trend-implied": "Trend-implied"}


def cross():
    t = read("31_cross_region.txt")
    be = block(t, "A is the better buy iff cost_A < ratio x cost_B", "Equal-weight")
    po = block(t, "Equal-weight three-region portfolio")
    body = []
    for k in RESP:
        r = grab(rf"^  (-|lag)\s+{k}\s+{F}\s+{F}\s+{F}\s*$", be, f"31 break-even {k}")
        p = {m.group(1): m.groups()[1:] for m in re.finditer(
            rf"^  (?:-|lag)\s+{k}\s+(common xi|independent)\s+pooled {F} vs mean stand-alone {F}: benefit {F}%; "
            rf"CoES95 {F}, Euler {F}% / {F}% / {F}%", po, re.M)}
        if set(p) != {"common xi", "independent"}:
            raise RuntimeError(f"31 pooling {k}")
        c, i = p["common xi"], p["independent"]
        body.append([RLAB[k], r[1], r[2], r[3], pc(c[1]), pc(c[0]), pc(i[0]), num(c[2], 1), num(i[2], 1),
                     f"{float(c[4]):.0f} / {float(c[5]):.0f} / {float(c[6]):.0f}"])
    return table("regcross", "Three-region portfolio.", "Break-even cost ratios $(1 - \\CoaR_A)/(1 - \\CoaR_B)$ at "
                 "the 95\\% level, below which region $A$ delivers protected cooling more cheaply than region $B$ "
                 "(SE, south-east Australia; Med, Mediterranean; P, pilot); and the equal-weight portfolio of the "
                 "three regions without a lower bound of the fire rate: mean stand-alone $\\CoaR_{0.95}$, pooled "
                 "$\\CoaR_{0.95}$ (\\%) and the reduction (\\%) with one climate multiplier shared by the regions "
                 "or one drawn for each, and the Euler shares of the pooled $\\CoES_{0.95}$ (\\%; shared "
                 "multiplier; pilot / SE / Med).", "lrrrrrrrrl",
                 [["", "\\multicolumn{3}{c}{Break-even ratio}", "\\multicolumn{3}{c}{$\\CoaR_{0.95}$ (\\%)}",
                   "\\multicolumn{2}{c}{Reduction (\\%)}", ""],
                  ["Response", "SE/P", "Med/P", "SE/Med", "Stand-alone", "Shared", "Own", "Shared", "Own",
                   "Euler shares (\\%)"]], body,
                 rules=["\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}"], size="\\scriptsize")


def retro_regions():
    body = []
    for g, lab in REG:
        t = read(f"32b_retro_region_{g}.txt")
        a, b_, mx, yr = grab(rf"2001-2010 mean {F}, test 2011-2022 mean {F}, max {F} \((\d{{4}})\)", t, "32b loss")
        cells = [a, b_, f"{mx} ({yr})"]
        for v in ("lognormal", "m1 lag", "common lag", "trend lag"):
            c, n, qs, sk = grab(rf"^  {v}\s+(\d+)/(\d+)\s+{F}\s+{F}\s", t, f"32b {g} {v}")
            cells.append(f"{c}/{n} ({num(sk, 2, True)})")
        body.append([lab] + cells)
    return table("regretro", "Retrospective test, 2011--2022.", "Annual loss of a uniform portfolio over the cells of "
                 "each region (\\% of the canopy), and the years covered by the ex ante 95\\% buffer with the skill "
                 "of its quantile score against the lognormal reference, for the replay, shifted-climate and trend "
                 "versions with the booking-weighted temperature (partial losses, $t$ copula).", "lrrlllll",
                 [["Region", "2001--2010", "2011--2022", "Largest", "Lognormal", "Replay", "Shifted climate",
                   "Trend"]], body, size="\\scriptsize")


def regions():
    return merge("regions", "Other fire regions.", "South-east Australia with Tasmania and the Mediterranean forests "
                 "of Portugal, Spain, France, Italy and Greece, prepared as the pilot (Methods, Other regions; "
                 "Supplementary Note~\\ref{snote:regions}).",
                 [(None, records()), (None, response()), (None, century()), (None, cross()), (None, retro_regions())])
