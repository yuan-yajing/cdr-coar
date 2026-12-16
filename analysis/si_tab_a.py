"""Generators of Supplementary Tables (see tools_make_si_tables.py for the numbering): cooling kernel, Lee benchmark, temperature coefficients, hazard estimators."""
import os
import sys
import numpy as np
import pandas as pd
from si_tab_common import OUT, read, block, lines_matching, num, ci, tex, table

RATIO_RG = __import__("json").load(open(os.path.join(OUT, "15_fire_season_grid.json")))["ratio_rg"]  # fire season / global; 15b (gridded), was 14_fire_season.json (1.3864), fixed 2026-12-14


def kernel():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import coar_core as C
    p = C.psi_grid(200) * 1e12                                # K yr per GtCO2
    a = C.agtp_per_gt(201)
    body = []
    for t in (1, 5, 10, 20, 30, 50, 70, 90, 100, 150, 200):
        lost = f"{100 * p[t] / p[100]:.1f}" if t < 100 else "--"
        body.append([str(t), f"{1e4 * a[t]:.3f}", f"{1e2 * p[t]:.3f}", f"{p[t] / p[100]:.4f}", lost])
    return table("kernel", "Cooling kernel.", "Global-mean temperature response to a pulse of 1~GtCO$_2$ "
                 "($K(t) = \\mathrm{AGTP}_{\\mathrm{CO_2}}(t)$) and its integral $\\Psi(t)$ (Methods, "
                 "equation~(\\ref{eq:psi})), with the share of the contracted cooling lost when a store complete "
                 "at the start reverses entirely after $100 - t$ years, $\\Psi(t)/\\Psi(100)$.",
                 "rrrrr", [["$t$ (yr)", "$K(t)$ ($10^{-4}$ K)", "$\\Psi(t)$ ($10^{-2}$ K yr)",
                            "$\\Psi(t)/\\Psi(100)$", "Lost after $100-t$ yr (\\%)"]], body)


def benchmark():
    t = read("01_lee_benchmark.txt")
    body = []
    for reg in ("California", "Mato Grosso", "Papua"):
        b = block(t, f"\n{reg}:", "\n\n")
        for m in lines_matching(b, r"^\s+(\d+)\s+([0-9.]+)%\s+([0-9.]+)%\s+([0-9.]+%|-)\s+([0-9.]+)%\s+\|\s+"
                                   r"([0-9.]+)%\s+([0-9.]+)%\s+([0-9.]+)%\s+\|\s+([0-9.]+)"):
            g = m.groups()
            body.append([reg if not body or body[-1] == "MID" else "", g[0], g[1], g[2],
                         g[3].rstrip("%") if g[3] != "-" else "--", g[4], g[5], g[6], g[7], g[8]])
        body.append("MID")
    body.pop()
    assert sum(r != "MID" for r in body) == 18
    return table("lee", "Reproduction of the forest model of Lee et al.", "Expected loss, CaR$_{0.95}$ and CVaR$_{0.95}$ "
                 "of the mass loss of an intact forest (per cent of the contracted stock), CaR$_{0.95}$ reported by "
                 "Lee et al.\\ \\citep{Lee2026NCC}, and the cooling measures on the same 5,000 paths (per cent of the "
                 "contracted cooling).", "lrrrrrrrrr",
                 [["", "", "\\multicolumn{4}{c}{Mass}", "\\multicolumn{3}{c}{Cooling}", ""],
                  ["Region", "$T$ (yr)", "$\\E$", "CaR", "Lee", "CVaR", "$\\E$", "CoaR", "CoES", "CoaR/CaR"]], body,
                 rules=("\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}",))


def coef(resp, mech, spec):
    return pd.read_csv(os.path.join(OUT, f"m1_{resp}_{mech}_{spec}_fixed.csv")).set_index("name")


def temperature():
    t = read("m1_summary.txt")
    import re
    g = {m.group(1): float(m.group(2)) for m in re.finditer(r"\n(fire|other): .*frequency-to-rate factor ([0-9.]+)", t)}
    body = []
    specs = [("total", "Main"), ("detrended", "Main + trend"), ("mediated", "Mediated"),
             ("medtrend", "Mediated + trend")]
    for mech, terms in (("fire", ("treg", "tloc", "tclim", "trend")), ("other", ("treg", "treg1", "tloc", "tclim"))):
        first = True
        for spec, slab in specs:
            if mech == "other" and spec in ("detrended", "medtrend"):
                continue
            ev, sv = coef("ev", mech, spec), coef("sev", mech, spec)
            for k, term in enumerate(terms):
                if term not in ev.index:
                    continue
                bf, bs = ev.loc[term], sv.loc[term]
                el = g[mech] * bf["mean"] + bs["mean"]
                half = 1.96 * np.hypot(g[mech] * bf["sd"], bs["sd"])
                unit = " (per decade)" if term == "trend" else ""
                glob = num(el * RATIO_RG, 2, True) if term in ("treg", "treg1") else "--"
                body.append([("Fire" if mech == "fire" else "Other") if first else "",
                             slab if k == 0 else "", f"\\texttt{{{term}}}{unit}",
                             f"{num(bf['mean'], 3, True)} {ci(bf['q025'], bf['q975'])}",
                             f"{num(bs['mean'], 3, True)} {ci(bs['q025'], bs['q975'])}",
                             f"{num(el, 2, True)} $\\pm$ {half:.2f}", glob])
                first = False
            body.append("MID")
    body.pop()
    return table("temp", "Temperature terms of the hazard model.", "Posterior means and 95\\% intervals of the "
                 "coefficients of the frequency (complementary log-log) and severity (gamma, log link) parts, fits "
                 "to 2001--2022, and the elasticity of the expected annual loss rate (Methods, "
                 "equation~(\\ref{eq:elast}); frequency-to-rate factor " + f"{g['fire']:.3f} for fire and "
                 f"{g['other']:.3f} for other disturbance) with its 95\\% half-width, per kelvin of the term; the last "
                 f"column converts the regional terms to global warming (ratio {RATIO_RG:.2f}, fire-season warming of the pilot cells per K of global warming). " "\\texttt{treg1}, regional "
                 "anomaly of the previous year; \\texttt{trend}, linear year trend.", "lllllll",
                 [["", "Specification", "Term", "Frequency", "Severity", "Elasticity", "per K global"]], body,
                 size="\\footnotesize")


def scores():
    body = []
    for mech in ("fire", "other"):
        t5 = read("05_xgb_benchmark.txt")
        b = block(t5, f"\n{mech}: test event frequency", "calibration")
        rows = [m.groups() for m in lines_matching(b, r"^\s+(cox_paper|cox_m1|xgb_same|xgb_rich)\s+(conditional|plug-in|"
                                                      r"replay)\s+([0-9.]+)\s+([+\-0-9.]+)\s+([0-9.]+)\s+\|\s+"
                                                      r"([0-9.]+)\s+([0-9.]+)\s+([+\-0-9.]+)")]
        hb = block(read("05c_cox_history.txt"), f"\n{mech}, out of sample 2016-2022, cox_hist:", "calibration")
        rows += [("cox_hist",) + m.groups() for m in lines_matching(hb, r"^\s+(conditional|plug-in|replay)\s+([0-9.]+)"
                                                                       r"\s+([+\-0-9.]+)\s+([0-9.]+)\s+\|\s+([0-9.]+)"
                                                                       r"\s+([0-9.]+)\s+([+\-0-9.]+)")]
        assert len(rows) == 15, (mech, len(rows))
        rows.sort(key=lambda r: list(NAMES).index(r[0]))      # stable: forecast order kept within a model
        for i, r in enumerate(rows):
            body.append([("Fire" if mech == "fire" else "Other") if i == 0 else "", NAMES[r[0]] if r[1] ==
                         "conditional" else "", r[1], r[2], num(r[3], 3, True), r[4], r[5], r[6], num(r[7], 3, True)])
        body.append("MID")
    body.pop()
    return table("scores", "Out-of-sample skill of the hazard estimators.", "Scores on the 12,621 test "
                 "cell-years for the three forecast conventions of the Methods; area "
                 "under the curve (AUC), Brier skill score against the training frequency (BSS), mean log loss of the "
                 "event, Spearman correlation across cells of the predicted and observed mean loss ($\\rho$), ratio "
                 "of predicted to observed total loss, and skill of the mean squared error of the cell losses "
                 "against the training mean.", "lllrrrrrr",
                 [["", "Model", "Forecast", "AUC", "BSS", "Log loss", "$\\rho$", "Pred./obs.", "MSE skill"]], body,
                 size="\\footnotesize")


NAMES = {"cox_paper": "Parametric (ref.~\\citep{Yuan2026})", "cox_m1": "+ temperature", "cox_hist": "+ history",
         # trees last
         "xgb_same": "Trees, same covariates", "xgb_rich": "Trees, + history"}
