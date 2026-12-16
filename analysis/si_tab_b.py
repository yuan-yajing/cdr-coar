"""Generators of Supplementary Tables (see tools_make_si_tables.py for the numbering): calibration, century tail by estimator, history coefficients, fuel ceilings,
retrospective buffer test."""
import re
from si_tab_common import read, block, lines_matching, num, ci, tex, table
from si_tab_a import NAMES


def calibration():
    t5, tc = read("05_xgb_benchmark.txt"), read("05c_cox_history.txt")
    hist = [m.group(1).split() for m in re.finditer(r"calibration by quintile of the predicted cell rate \(replay, Q1\.\.Q5"
                                                     r", 1 = calibrated\): ([0-9. ]+)", tc)]
    body = []
    for k, mech in enumerate(("fire", "other")):
        b = block(t5, f"\n{mech}: test event frequency", "\n\n")
        b = block(b, "model         Q1")
        rows = {m.group(1): m.groups()[1:6] for m in lines_matching(b, r"^\s+(cox_paper|cox_m1|xgb_same|xgb_rich)\s+"
                                                                        r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)")}
        rows["cox_hist"] = hist[k][:5]
        for i, m in enumerate(NAMES):
            body.append([("Fire" if mech == "fire" else "Other") if i == 0 else "", NAMES[m]] + list(rows[m]))
        body.append("MID")
    body.pop()
    return table("calib", "Calibration by quintile of the predicted rate.", "Ratio of observed to predicted loss in "
                 "2016--2022, relative to the ratio of the pilot as a whole, by quintile of the predicted rate of the "
                 "cells (Q1 lowest; replay forecasts; one is calibrated).", "llrrrrr",
                 [["", "Model", "Q1", "Q2", "Q3", "Q4", "Q5"]], body)


def tail():
    rows = []
    pat = (r"^\s+(cox_paper|cox_m1|cox_hist|xgb_same|xgb_rich)\s+replay\s+(True|False)\s+([0-9.]+)\s+([0-9.]+)\s+"
           r"([0-9.]+)\s+([0-9.]+)\s+([+\-0-9.]+)% \(([0-9.]+)\)")
    for name in ("05_xgb_benchmark.txt", "05c_cox_history.txt"):
        for m in lines_matching(block(read(name), "Effect on the pilot"), pat):
            if not any(r[0] == m.group(1) and r[1] == m.group(2) for r in rows):
                rows.append(m.groups())
    rows.sort(key=lambda r: (r[1] == "False", list(NAMES).index(r[0])))
    assert len(rows) == 10
    body = []
    for i, r in enumerate(rows):
        if i == 5:
            body.append("MID")
        body.append(["With" if i == 0 else ("Without" if i == 5 else ""), NAMES[r[0]], r[2], r[3], r[4], r[5],
                     f"{num(r[6], 1, True)} ({r[7]})"])
    return table("tail", "Century tail by hazard estimator.", "Uniform afforestation on the pilot cells, 2021--2120, "
                 "SSP3-7.0, 4,000 realizations on common random numbers, with and without the lower bound of the "
                 "fire rate from the LANDFIRE replacement-fire interval; probability that a cell reverses, expected "
                 "loss, $\\CoaR_{0.95}$ and $\\CoES_{0.95}$ (shares of the contracted cooling) and the change of "
                 "$\\CoaR_{0.95}$ relative to the parametric model with the bound (bootstrap standard error).",
                 "llrrrrr", [["Bound", "Model", "P(reversal)", "$\\E[L]$", "CoaR", "CoES", "$\\Delta$CoaR (\\%)"]],
                 body)


RESP = {"ev_fire": "Fire, frequency", "sev_fire": "Fire, severity", "ev_other": "Other, frequency",
        "sev_other": "Other, severity"}
TERM = {"zh1": "previous year", "zh3": "previous 3 years", "zhc": "since 2001"}


def history():
    t = block(read("05c_cox_history.txt"), "History coefficients", "\n\n")
    num_ = r"([+\-][0-9.]+) \[([+\-][0-9.]+), ([+\-][0-9.]+)\]"
    body, last = [], None
    for m in lines_matching(t, rf"^\s+(\w+)\s+(zh[13c])_(fire|other)\s+{num_}\s+{num_}"):
        r, h, src = m.group(1), m.group(2), m.group(3)
        if last and r != last:
            body.append("MID")
        body.append([RESP[r] if r != last else "", f"{'Fire' if src == 'fire' else 'Other'} loss, {TERM[h]}",
                     f"{num(m.group(4), 3, True)} {ci(m.group(5), m.group(6))}",
                     f"{num(m.group(7), 3, True)} {ci(m.group(8), m.group(9))}"])
        last = r
    assert sum(b != "MID" for b in body) == 24
    return table("hist", "Disturbance history in the parametric model.", "Posterior means and 95\\% intervals per unit "
                 "of $z = \\log_{10}(1 + 10^4 h)$, fits to 2001--2022, without and with an independent random effect "
                 "of the cell (Extended Data Fig.~\\ref{edfig:history}).", "llll",
                 [["Response", "History term", "No cell effect", "Cell effect"]], body, size="\\footnotesize")


def ceilings():
    t = read("10_saturating.txt")
    name = r"^\s+([a-z\-]+(?: \(article\))?(?:, [a-z ]+[AB]?)?)"
    mult = {m.group(1).strip(): m.groups()[1:] for m in lines_matching(
        block(t, "near med", "\n\n"), name + r"\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*([0-9]+%)?\s*$")}
    risk = {m.group(1).strip(): m.groups()[1:] for m in lines_matching(
        block(t, "P(rev)", "run time"), name + r"\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([+\-0-9.]+)%\s*$")}
    assert set(mult) == set(risk) and len(risk) == 11, (sorted(mult), sorted(risk))
    body = []
    for name in risk:
        a, r = mult[name], risk[name]
        cap = (a[4] or "--").replace("%", "")
        lab = name.replace("(article)", "(ref.~\\citep{Yuan2026})")
        body.append([lab[0].upper() + lab[1:], a[0], a[1],
                     f"{a[2]}--{a[3]}", cap, r[0], r[1], r[2], r[3], num(r[4], 1, True)])
    return table("ceil", "Century temperature responses and fuel ceilings.", "Median fire-hazard multiplier over the "
                 "pilot cells for the 2030s and the 2080s (10th--90th percentile in the 2080s), share of the cells "
                 "at their ceiling in the 2080s (rate at least 0.9 of the ceiling), and the century risk of uniform "
                 "afforestation (4,000 realizations, common random numbers; shares of the contracted cooling), with "
                 "the change of $\\CoaR_{0.95}$ relative to the process response.", "lrrrrrrrrr",
                 [["Response", "2030s", "2080s", "2080s range", "At cap (\\%)", "P(rev.)", "$\\E[L]$", "CoaR", "CoES",
                   "$\\Delta$CoaR (\\%)"]], body, size="\\footnotesize")


RETRO = {"lognormal": "Lognormal reference", "paper bin floor gauss": "Binary, Gaussian, bound (ref.~\\citep{Yuan2026})",
         "paper bin floor t": "Binary, $t$, bound", "paper bin t": "Binary, $t$, no bound",
         "hist bin floor t": "Binary, $t$, bound, history", "paper marked t": "Partial, hazard of ref.~\\citep{Yuan2026}",
         "m1 marked t": "Partial, temperature terms", "m1 marked gauss": "Partial, temperature terms, Gaussian",
         "hist marked t": "Partial, history", "hist marked-indep t": "Partial, history, indep.\\ severity",
         "common marked t": "Partial, shifted climate", "trend marked t": "Partial, trend",
         "proportional 1.18": "Proportional, 1.18 $\\times$ mean"}
RPAT = (r"^\s+(.+?)\s+(\d+)/(\d+)\s+([0-9.]+)\s+([+\-0-9.]+)\s+([0-9.]+)\s+([0-9.]+|nan)\s+([+\-0-9.]+|\+nan)\s+\|\s+"
        r"(\d+) \(([0-9.]+), ([0-9.]+)\)\s+(\d+) \(([0-9.]+), ([0-9.]+)\)\s+(\d+) \(([0-9.]+), ([0-9.]+)\)")


def retro(which):
    h8 = {"test": ("Test 2011-2022", "Post hoc holdout"), "hold": ("Post hoc holdout", "All 15 years")}[which]
    h9 = {"test": ("test 2011-2022", "post hoc holdout"), "hold": ("post hoc holdout", "all 15 years")}[which]
    rows = {m.group(1): m.groups() for m in lines_matching(block(read("08a_retro_buffer.txt"), *h8), RPAT)}
    rows.update({m.group(1): m.groups() for m in lines_matching(block(read("09_warming_hazard.txt"), *h9), RPAT)
                 if m.group(1) in ("common marked t", "trend marked t")})
    body = []
    for k in RETRO:
        g = rows[k]
        ex = [f"{g[i]} ({g[i + 2]})" for i in (8, 11, 14)]
        body.append([RETRO[k], f"{g[1]}/{g[2]}", g[3], num(g[4], 2, True), g[5], g[6], num(g[7], 2, True)] + ex)
    n = "2011--2022" if which == "test" else "2023--2025, scored after the analysis"
    return table("retro" + which, f"Retrospective buffer test, {n}.", "Years "
                 "covered by the ex ante 95\\% buffer, quantile score "
                 "QS$_{0.95}$ and its skill against the lognormal reference, ratio of the buffer to the observed "
                 "loss (mean over years), continuous ranked probability score and its skill, and exceedances of the "
                 "$\\alpha$-quantile with the binomial probability of at least that many under independent years. "
                 "A first warming version, which also applied the near-term ramp and so counted the warming twice, "
                 "is replaced by the shifted-climate version.", "lrrrrrrrrr",
                 [["Version", "Cover", "QS", "Skill", "Q/loss", "CRPS", "Skill", "$\\alpha = 0.946$", "0.90",
                   "0.838"]], body, size="\\scriptsize")
