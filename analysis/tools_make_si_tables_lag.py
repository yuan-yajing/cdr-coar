"""Write paper/parts/si_tables.tex under the fire-temperature convention lag, the article's convention since
2026-12-14. Copy of tools_make_si_tables.py's ordering; the table generators si_tab_a..e are imported
unchanged and only their inputs are switched (tools_make_si_tables.py stays the cur version):
  reads        10_saturating, 03_coupled_simulator_obsA, 07_portfolio(_evidence), 07b_convexity,
               11_portfolio_warming_evidence, 05_xgb_benchmark, 05c_cox_history -> their _lag files (33, 36)
  coupling     the observed sensitivity in the caption from m1_b_lag.json
  temperature  fire coefficients from the pilot lag fits (26c total / detrended, 30a mediated / medtrend,
               m1r_pilot_lag_*); other disturbance stays cur (04c), as in the lag chain; the frequency-to-rate factor
               g does not depend on the convention (m1_summary 0.733 / 0.933 = 26d's pilot lines, checked here)
  retrospective  the temperature-terms, shifted-climate and trend rows from 33b's lag run (as Extended Data Fig. 1
               lag); the Gaussian temperature-terms row of 08a has no lag version and is left out; the history
               rows from 08c's lag run (since 2026-12-15; before, 08a's booking-year fits), whose other rows equal 08a's
  new tables   stab:sens and stab:regions (si_tab_f.py); stab:tech and stab:buffer (si_tab_g.py, plan D4);
               stab:copula (si_tab_h.py, plan M2); stab:copulacent (si_tab_h.py, 42); the 2023-2025
               holdout part of stab:regions (si_tab_i.py, 43b; Im.regions = Fm.regions + that part);
               stab:regsens (si_tab_j.py, 44a/44b/44d: stab:sens's three sensitivities for the other regions);
               stab:path (si_tab_k.py, 45: SSP2-4.5 and SSP5-8.5 alone in the three regions)
  stab:evt     the hand-written float of the cur file; its two panels that depend on the fitted severity model
               from 24b's lag run (since 2026-12-15), the other two verbatim (evt())
  pcoupling    the conversion-ratio rows, added by hand in the cur file, now from 22_ratio_sensitivity_lag.txt (37)
Every read is logged; a read of a file with a lag version that was not switched stops the run.
Run: python -I tools_make_si_tables_lag.py
"""
import json
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import si_tab_common as SC
import si_tab_a as A
import si_tab_b as B
import si_tab_c as C
import si_tab_d as D
import si_tab_e as E
import si_tab_f as Fm
import si_tab_g as G
import si_tab_h as Hm
import si_tab_i as Im
import si_tab_j as Jm
import si_tab_k as Km
import tools_make_si_tables as T
from si_tab_common import block, lines_matching, num, table
import pandas as pd

LAG = {n: n.replace(".txt", "_lag.txt") for n in (
    "10_saturating.txt", "03_coupled_simulator_obsA.txt", "07_portfolio.txt", "07_portfolio_evidence.txt",
    "07b_convexity.txt", "11_portfolio_warming_evidence.txt", "05_xgb_benchmark.txt", "05c_cox_history.txt")}
LOG = []


def read(name):
    src = LAG.get(name, name)
    root, ext = os.path.splitext(name)
    if src == name and os.path.exists(os.path.join(SC.OUT, root + "_lag" + ext)):
        raise RuntimeError(f"{name} has a lag version that is not switched")
    LOG.append(f"{name} -> {src}")
    return SC.read(src)


def coef(resp, mech, spec):
    f = f"m1r_pilot_lag_{resp}_fire_{spec}_fixed.csv" if mech == "fire" else f"m1_{resp}_{mech}_{spec}_fixed.csv"
    LOG.append(f"coefficients {resp} {mech} {spec} -> {f}")
    return pd.read_csv(os.path.join(SC.OUT, f)).set_index("name")


def check_g():
    a = {m.group(1): m.group(2) for m in re.finditer(r"\n(fire|other): .*frequency-to-rate factor ([0-9.]+)",
                                                       SC.read("m1_summary.txt"))}
    t = SC.read("26d_m1_summary_region.txt")
    b = {}
    for m in re.finditer(r"\n  (fire|other): .*frequency-to-rate factor ([0-9.]+)", t):
        b.setdefault(m.group(1), m.group(2))           # the first matches of 26d are the pilot's
    assert t.index("\npilot: ") < t.index("\nse_australia: ") and a == b, (a, b)
    LOG.append(f"frequency-to-rate factor m1_summary {a} = 26d pilot {b}")


RETRO_LAG = dict(B.RETRO)
del RETRO_LAG["m1 marked gauss"]
FROM_33B = {"m1 marked t": "m1 lag", "common marked t": "common lag", "trend marked t": "trend lag"}


def retro(which):
    """B.retro with the three temperature rows from 33b's lag run and the history rows from 08c's."""
    h8 = {"test": ("Test 2011-2022", "Post hoc holdout"), "hold": ("Post hoc holdout", "All 15 years")}[which]
    h33 = {"test": ("test 2011-2022", "post hoc holdout"), "hold": ("post hoc holdout", "all 15 years")}[which]
    rows = {m.group(1): m.groups() for m in lines_matching(block(read("08c_retro_hist_lag.txt"), *h8), B.RPAT)}
    r33 = {m.group(1): m.groups() for m in lines_matching(block(read("33b_lag_holdout.txt"), *h33), B.RPAT)}
    for k, v in FROM_33B.items():
        rows[k] = r33[v]
    body = []
    for k in RETRO_LAG:
        g = rows[k]
        ex = [f"{g[i]} ({g[i + 2]})" for i in (8, 11, 14)]
        body.append([RETRO_LAG[k], f"{g[1]}/{g[2]}", g[3], num(g[4], 2, True), g[5], g[6], num(g[7], 2, True)] + ex)
    n = "2011--2022" if which == "test" else "2023--2025, scored after the analysis"
    return table("retro" + which, f"Retrospective buffer test, {n}.", "Years "
                 "covered by the ex ante 95\\% buffer, quantile score "
                 "QS$_{0.95}$ and its skill against the lognormal reference, ratio of the buffer to the observed "
                 "loss (mean over years), continuous ranked probability score and its skill, and exceedances of the "
                 "$\\alpha$-quantile with the binomial probability of at least that many under independent years. "
                 "A first warming version, which also applied the near-term ramp and so counted the warming twice, "
                 "is replaced by the shifted-climate version. Every version with temperature terms uses the "
                 "booking-weighted fire-season temperature.", "lrrrrrrrrr",
                 [["Version", "Cover", "QS", "Skill", "Q/loss", "CRPS", "Skill", "$\\alpha = 0.946$", "0.90",
                   "0.838"]], body, size="\\scriptsize")


EVT_SRC = os.path.join(SC.ROOT, "paper", "notes", "backup_before_lag_switch", "parts", "si_tables.tex")


def evt():
    """stab:evt was written by hand for the cur convention. Since 2026-12-15 the two panels that depend on the
    fitted severity model (pooling against the model's heterogeneity; effect on the partial-loss buffer) are rebuilt
    from 24b's lag run (out/24b_evt_audit_lag.npz and .txt); the two panels of the record alone (threshold
    diagnostics; the fit at the 95th percentile) are 23's and are kept verbatim from the cur float. The buffer ratio
    of the standardized tail was 2.55 in the cur float, the ratio of 23's pooled splice; 24's standardized splice
    gives 2.64 (cur and lag), now computed from 24b's yearly rows."""
    import numpy as np
    t = open(EVT_SRC, encoding="utf-8-sig").read()
    i = t.rindex("\\begin{table}", 0, t.index("\\label{stab:evt}"))
    s = t[i:t.index("\\end{table}", i) + len("\\end{table}")]
    a = "out of 39,666.}"
    if s.count(a) != 1:
        raise RuntimeError("stab:evt caption")
    s = s.replace(a, "out of 39,666. The fitted cell mean severities and the partial-loss draws use the temperature "
                     "terms with the booking-weighted fire-season temperature.}")
    za = np.load(os.path.join(SC.OUT, "24b_evt_audit_lag.npz"))
    LOG.append("stab:evt pooling and buffer panels <- 24b_evt_audit_lag.npz / .txt; other panels verbatim (23)")
    pr = re.compile(r"^(0\.\d{3}) & \$\+\$([\d.]+) & \$\+\$([\d.]+) & \$\[\+([\d.]+), \+([\d.]+)\]\$ & (\w+) \\\\$", re.M)
    old = pr.findall(s)
    if len(old) != len(za["q"]):
        raise RuntimeError("stab:evt pooling rows")
    for r in old:
        k = int(np.argmin(np.abs(za["q"] - float(r[0]))))
        if f"{za['xi_pool'][k]:.3f}" != r[1]:
            raise RuntimeError(f"pooled shape at q = {r[0]} differs from 24b: {r[1]} vs {za['xi_pool'][k]:.3f}")
        lo, hi = za["null_lo"][k], za["null_hi"][k]
        word = "inside" if lo <= za["xi_pool"][k] <= hi else "above"
        new = (f"{r[0]} & $+${za['xi_pool'][k]:.3f} & $+${za['xi_std'][k]:.3f} & $[+{lo:.3f}, +{hi:.3f}]$ & {word} \\\\")
        s = s.replace(f"{r[0]} & $+${r[1]} & $+${r[2]} & $[+{r[3]}, +{r[4]}]$ & {r[5]} \\\\", new)
    txt = read("24b_evt_audit_lag.txt")
    sec = txt[txt.index("C  The buffer experiment"):txt.index("\nChecks")]
    rows = np.array([[float(v.rstrip("%")) for v in ln.replace("|", " ").split()]
                     for ln in sec.split("\n") if re.match(r"^\s+20\d\d\s", ln)])
    yr, obs, g = rows[:, 0], rows[:, 1], rows[:, 2]           # yearly rows, for the coverage by period only
    te = yr <= 2022
    m = re.search(r"buffer changes by \+([\d.]+)% to \+([\d.]+)%", txt)        # 24's check lines (full precision)
    d_lo, d_hi = float(m.group(1)), float(m.group(2))
    m = re.search(r"buffer level ([\d.]+) gamma against ([\d.]+) splice", txt)
    qs_g, qs_s = float(m.group(1)), float(m.group(2))
    m = re.search(r"whole distribution ([\d.]+) against ([\d.]+)", txt)
    cr_g, cr_s = float(m.group(1)), float(m.group(2))
    m = re.search(r"cover gamma / splice\s+(\d+)/(\d+) / (\d+)/(\d+)", txt)          # 24b's summary
    cv_g, cv_s, n_y = int(m.group(1)), int(m.group(3)), int(m.group(2))
    m = re.search(r"buffer / loss gamma / splice\s+([\d.]+) / ([\d.]+)", txt)
    bl_g, bl_s = m.group(1), m.group(2)
    r33 = {m.group(1): m.groups() for m in lines_matching(block(read("33b_lag_holdout.txt"), "test 2011-2022",
                                                                   "post hoc holdout"), B.RPAT)}
    h33 = {m.group(1): m.groups() for m in lines_matching(block(read("33b_lag_holdout.txt"), "post hoc holdout",
                                                                   "all 15 years"), B.RPAT)}
    cov = (int((obs[te] <= g[te]).sum()), int((obs[~te] <= g[~te]).sum()))
    if cov != (int(r33["m1 lag"][1]), int(h33["m1 lag"][1])):
        raise RuntimeError(f"gamma coverage {cov} vs 33b m1 lag {r33['m1 lag'][1]}, {h33['m1 lag'][1]}")
    spread = float(re.search(r"fitted mean severity spread\s+(\d+)", txt).group(1))
    if round(spread, -2) != 1300 or s.count("by a factor of 1,300") != 1:
        raise RuntimeError(f"severity spread {spread}")
    bold = lambda v, w: f"\\textbf{{{v:.3f}}}" if v < w else f"{v:.3f}"
    o1 = "Gamma (article) & -- & 10/15 & 2.19 & 0.163 & \\textbf{0.538} \\\\"
    o2 = "Standardized tail, GPD above $q = 0.95$ & $+$12.6 to $+$27.5\\% & 13/15 & 2.55 & \\textbf{0.118} & 0.551 \\\\"
    if cv_g != sum(cov) or n_y != len(obs):
        raise RuntimeError("stab:evt coverage")
    n1 = f"Gamma (article) & -- & {cv_g}/{n_y} & {bl_g} & {bold(qs_g, qs_s)} & {bold(cr_g, cr_s)} \\\\"
    n2 = (f"Standardized tail, GPD above $q = 0.95$ & $+${d_lo:.1f} to $+${d_hi:.1f}\\% & {cv_s}/{n_y} & {bl_s} & "
          f"{bold(qs_s, qs_g)} & {bold(cr_s, cr_g)} \\\\")
    o3 = "the gamma column reproduces the partial-loss row of Supplementary Table~\\ref{stab:retro}"
    n3 = (f"the gamma row has the coverage of the partial-loss version with temperature terms in Supplementary "
          f"Table~\\ref{{stab:retro}} ({cov[0]} of 12 test and {cov[1]} of 3 holdout years)")
    for o, n in ((o1, n1), (o2, n2), (o3, n3)):
        if s.count(o) != 1:
            raise RuntimeError(f"stab:evt: {o}")
        s = s.replace(o, n)
    return s + "\n"


D_COUPLING = D.coupling
R22 = (r"^  (10th percentile|90th percentile)\s+([0-9.]+)\s+([0-9.]+) \|\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+) \|"
       r"\s+([0-9.]+)\s+([0-9.]+)\s+([+\-0-9.]+)\s+([+\-0-9.]+) \|\s+([0-9.]+)\s+([0-9.]+)\s+([+\-0-9.]+)\s*$")


def coupling():
    """D.coupling plus the four conversion-ratio rows of 22's lag run (37_ratio_sensitivity_lag.py), which the cur
    file had added by hand."""
    t, t22 = D_COUPLING(), read("22_ratio_sensitivity_lag.txt")
    art = re.search(r"^  article\s+([0-9.]+)\s", t22, re.M).group(1)
    rows = [m.groups() for m in lines_matching(t22, R22)]
    if len(rows) != 4 or "FAIL" in t22:
        raise RuntimeError("22 lag rows")
    body = []
    for k, g in enumerate(rows):
        lab = ("Conversion ratio " if k == 0 else "\\phantom{Conversion ratio }") + g[1]
        body.append(" & ".join([lab, "Observed", "1", g[3], g[4], g[6], g[7], g[8], num(g[10], 2, True), g[11], g[12],
                                num(g[13], 2, True), "--", "--", "--"]) + " \\\\")
    s = SC.Tab("")
    s.key, s.title = t.key, t.title
    s.inner = t.inner.replace("\\bottomrule", "\\midrule\n" + "\n".join(body) + "\n\\bottomrule", 1)
    s.text = (t.text + f" The last four rows repeat the two observed-sensitivity cases of the illustrative inputs with "
              f"the regional-to-global conversion ratio set to the 10th and 90th percentiles of its spread across the "
              f"19 Atlas models, {rows[0][1]} and {rows[1][1]}, against {art} in the rows above; everything else, "
              "including the portfolio, the random numbers, the budget and the other-disturbance sensitivity, is "
              "unchanged, and the portfolio is not re-optimized, so no sequential convex approximation is run for "
              "them (Supplementary Note~\\ref{snote:temp}).")
    LOG.append("pcoupling: conversion-ratio rows from 22_ratio_sensitivity_lag.txt")
    return s


def main():
    for m in (A, B, C, D, E, Fm, G, Hm, Im, Jm, Km):
        m.read = read
    D.coupling = coupling
    A.coef = coef
    C.OBS_F = json.load(open(os.path.join(SC.OUT, "m1_b_lag.json")))["f"]
    LOG.append(f"coupling caption: observed sensitivity {C.OBS_F:.4f} per K (m1_b_lag.json)")
    check_g()
    T.B.retro = retro                                   # T.retro() calls B.retro("test") / B.retro("hold")
    order = [A.kernel, A.benchmark, A.temperature, T.skill, B.tail, B.history, B.ceilings, Fm.sens, T.retro, evt,
             Im.regions, Jm.regsens, Km.path, Hm.copula, Hm.copulacent, T.coupled, T.portfolio, T.pcoupling, E.responses, E.soilgeo, G.tech, G.buffer]
    parts = [f"% Supplementary Tables 2-{len(order) + 1}, generated by analysis/tools_make_si_tables_lag.py "
             "(fire-temperature convention lag) from out/*.txt and out/*.csv;", "% do not edit by hand (stab:evt is "
             "the hand-written float of the cur file, copied verbatim; see evt())."]
    for k, f in enumerate(order, 2):
        s = f()
        parts.append(s)
        print(f"Supplementary Table {k}: {s.split('label{stab:')[1].split('}')[0]}, {s.count(chr(92) * 2)} rows", flush=True)
    p = os.path.join("D:/download/CoaR/paper/parts", "si_tables.tex")
    open(p, "w", encoding="utf-8").write("\n".join(parts))
    print("\n".join("  read " + x for x in dict.fromkeys(LOG)))
    print("written", p)


if __name__ == "__main__":
    main()
