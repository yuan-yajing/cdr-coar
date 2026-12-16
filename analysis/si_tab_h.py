"""Generators of Supplementary Tables stab:copula (plan M2: t, Clayton and Gumbel families compared by likelihood
and an information criterion) and stab:copulacent (the families in the century simulation, 42),
called by tools_make_si_tables_lag.py, which replaces read() by its logged and guarded version. No number is typed
by hand.
Sources: copula      out/39_copula_<region>.txt, which must end its checks with 'all checks PASS', and the npz of
                     the same run (logCL, CLAIC, bootstrap wins, joint-loss probabilities), checked against the
                     rounded text; the tail-dependence coefficients at 16 km are read from the text, where 39 prints
                     them
         copulacent  out/42_copula_century.txt (42 table, which stops unless every fit and run check passed), its
                     CoaR95 checked against out/42_run_<region>_<copula>.npz
"""
import os
import re

import numpy as np

from si_tab_common import OUT, merge, read, table

REG = (("pilot", "Pilot"), ("se_australia", "South-east Australia"), ("mediterranean", "Mediterranean"))
LABEL = {"gauss": "Gaussian", "clayton": "Clayton", "gumbel": "Gumbel", "s-clayton": "Survival Clayton",
         "s-gumbel": "Survival Gumbel"}
ROW = re.compile(r"^  (gauss|t \d+|clayton|gumbel|s-clayton|s-gumbel)\s+(\S.*)$")


def region(key):
    txt = read(f"39_copula_{key}.txt")
    if "all checks PASS" not in txt.split("Checks")[-1]:
        raise RuntimeError(f"39 {key}: checks did not pass")
    z = np.load(os.path.join(OUT, f"39_copula_{key}.npz"))
    if not bool(z["ok"]):
        raise RuntimeError(f"39 {key}: npz not flagged ok")
    fams = [str(f) for f in z["fams"]]
    rows = {}
    for line in txt.splitlines():
        m = ROW.match(line)
        if m:
            name = m.group(1).split()[0]
            rows[name] = [float(x) for x in m.group(2).split()]
    if sorted(rows) != sorted(fams):
        raise RuntimeError(f"39 {key}: families in the text {sorted(rows)} differ from the npz {fams}")
    it = fams.index("t")
    for i, f in enumerate(fams):
        r = rows[f]
        if abs(r[0] - z["logcl"][i]) > 0.051 or abs(r[3] - z["claic"][i]) > 0.051 or int(r[5]) != int(z["wins"][i]):
            raise RuntimeError(f"39 {key} {f}: text and npz disagree")
    return z, fams, it, rows


def d1(x):
    """Signed difference with one decimal, thousands separated, a true minus."""
    s = f"{abs(x):,.1f}"
    return "0.0" if float(s.replace(",", "")) == 0 else (f"$-${s}" if x < 0 else f"$+${s}")


def copula():
    body = []
    for k, (key, name) in enumerate(REG):
        z, fams, it, rows = region(key)
        if k:
            body.append("MID")
        cls = [f"{int(a)}--{int(b)}" for a, b in z["classes"]]
        nu = float(z["nu_t"])
        for i, f in enumerate(fams):
            lab = f"$t$ ($\\nu = {nu:g}$)" if f == "t" else LABEL[f]
            body.append([name if i == 0 else "", lab, d1(z["logcl"][i] - z["logcl"][it]),
                         d1(z["claic"][i] - z["claic"][it]), f"{int(z['wins'][i])}",
                         f"{rows[f][7]:.2f}", f"{rows[f][8]:.2f}"]
                        + [f"{z['fit3'][i, j] / z['obs3'][j]:.2f}" for j in range(len(cls))])
        body.append(["", "Observed, per 1,000", "", "", "", "", ""]
                    + [f"{1000 * z['obs3'][j]:.2f}" for j in range(len(cls))])
    head = [["", "", "", "", "", "\\multicolumn{2}{c}{Tail dependence}",
             "\\multicolumn{4}{c}{Joint loss $\\geq 5$\\%, fitted/observed, km}"],
            ["Region", "Copula", "$\\Delta\\log CL$", "$\\Delta$CLAIC", "Wins", "$\\lambda_U$", "$\\lambda_L$"] + cls]
    rules = ["\\cmidrule(lr){6-7}\\cmidrule(lr){8-11}"]
    return table("copula", "Copula families of the dependence model.",
                 "Pairwise composite likelihood of the ordinal annual loss categories of the cells (below 0.1, "
                 "0.1--1, 1--5 and at least 5\\% of the canopy) with the two-scale correlation function of the "
                 "dependence model of ref.~\\citep{Yuan2026}, refitted for six bivariate copulas, each mapped to the "
                 "correlation through Kendall's $\\tau = (2/\\pi) \\arcsin \\rho$. $\\Delta\\log CL$ and $\\Delta$CLAIC "
                 "against the $t$ copula, CLAIC $= -2 \\log CL + 2\\,\\mathrm{tr}(J H^{-1})$ (lower is better); "
                 "wins, the number of 60 year-bootstrap replicates in which the copula has the highest composite "
                 "likelihood; $\\lambda_U$ and $\\lambda_L$, upper and lower tail-dependence coefficients at 16~km; "
                 "the last four columns, the fitted over the observed probability that both cells of a pair lose at "
                 "least 5\\% of the canopy in the same year, by distance class, with the observed probability per "
                 "1,000 pair-years below each region (Supplementary Note~\\ref{snote:regions}).",
                 "ll" + "r" * 9, head, body, size="\\scriptsize", rules=rules)


CENT = [("t", "$t$, distance"), ("gauss", "Gaussian, distance"), ("t-block", "$t$, blocks"),
        ("gauss-block", "Gaussian, blocks"), ("clayton", "Clayton, blocks"), ("gumbel", "Gumbel, blocks"),
        ("s-clayton", "Survival Clayton, blocks"), ("s-gumbel", "Survival Gumbel, blocks")]
CROW = re.compile(r"^    (\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+) \|\s+([-+][\d.]+) \(\s*([\d.]+)\)\s+([-+][\d.]+) "
                  r"\(\s*([\d.]+)\)\s+\|(?:\s+([-+][\d.]+) \(\s*([\d.]+)\)\s+([-+][\d.]+) \(\s*([\d.]+)\))?\s*$")


def century_blocks():
    """{(region, bound, response): {copula: numbers}} from 42's table, checked against 42's npz."""
    txt = read("42_copula_century.txt")
    out, key = {}, None
    for line in txt.splitlines():
        m = re.match(r"^  (pilot|se_australia|mediterranean), (.+), (process|interannual)$", line)
        if m:
            key = m.groups()
            out[key] = {}
            continue
        m = CROW.match(line)
        if m and key:
            g = m.groups()
            out[key][g[0]] = dict(coar=float(g[3]), coes=float(g[4]), dt=(g[5], g[6]), dte=(g[7], g[8]),
                                  db=(g[9], g[10]) if g[9] else None, dbe=(g[11], g[12]) if g[11] else None)
    for (reg, bn, nm), rows in out.items():
        if sorted(rows) != sorted(n for n, _ in CENT):
            raise RuntimeError(f"42 table {reg} {bn} {nm}: copulas {sorted(rows)}")
        for n, _ in CENT:
            z = np.load(os.path.join(OUT, f"42_run_{reg}_{n}.npz"))
            c = [i for i, lab in enumerate(z["labs"]) if str(lab).split("|")[0] == bn and str(lab).endswith(nm)]
            x = z[f"L|{c[0]}"]
            if abs(100 * np.quantile(x, 0.95) - rows[n]["coar"]) > 0.051:
                raise RuntimeError(f"42 {reg} {bn} {nm} {n}: CoaR95 of the npz differs from the table")
    return out


def sgn(s):
    v = float(s)
    return "0.0" if abs(v) < 0.05 else (f"$-${abs(v):.1f}" if v < 0 else f"$+${v:.1f}")


CASES = [("pilot", "LANDFIRE floor (article)", "process", "Pilot, bound, process"),
         ("pilot", "LANDFIRE floor (article)", "interannual", "Pilot, bound, interannual"),
         ("pilot", "no floor", "process", "Pilot, process"), ("pilot", "no floor", "interannual", "Pilot, interannual"),
         ("se_australia", "no floor", "process", "AU, process"),
         ("se_australia", "no floor", "interannual", "AU, interannual"),
         ("mediterranean", "no floor", "process", "Med, process"),
         ("mediterranean", "no floor", "interannual", "Med, interannual")]
SHORT = {"t": "$t$", "gauss": "Gauss", "t-block": "$t$", "gauss-block": "Gauss", "clayton": "Clayton",
         "gumbel": "Gumbel", "s-clayton": "S-Clayton", "s-gumbel": "S-Gumbel"}


def copulacent():
    C = century_blocks()
    if sorted(C) != sorted(c[:3] for c in CASES):
        raise RuntimeError(f"42 table cases {sorted(C)}")
    names = [n for n, _ in CENT]
    head_v = [["", "\\multicolumn{2}{c}{Distance}", "\\multicolumn{6}{c}{Blocks}"],
              ["Case"] + [SHORT[n] for n in names]]
    rules_v = ["\\cmidrule(lr){2-3}\\cmidrule(lr){4-9}"]
    parts = []
    for q, ttl in (("coar", "$\\CoaR_{0.95}$, \\% of the contracted cooling."), ("coes", "$\\CoES_{0.95}$, \\% of the contracted cooling.")):
        body = [[c[3]] + [f"{C[c[:3]][n][q]:.1f}" for n in names] for c in CASES]
        parts.append((None, table(f"copulacent{q}", ttl, "", "l" + "r" * 8, head_v, body, size="\\scriptsize", rules=rules_v)))
    fam = ["gauss-block", "clayton", "gumbel", "s-clayton", "s-gumbel"]
    head_d = [["", "\\multicolumn{2}{c}{Against the $t$, distance}", "\\multicolumn{5}{c}{Against the $t$, blocks}"],
              ["Case", "$t$, blocks", "Gauss, distance"] + [SHORT[n] for n in fam]]
    rules_d = ["\\cmidrule(lr){2-3}\\cmidrule(lr){4-8}"]
    for q, k, ttl in (("CoaR", "coar", "Change of $\\CoaR_{0.95}$, \\%."), ("CoES", "coes", "Change of $\\CoES_{0.95}$, \\%.")):
        dt, db = ("dt", "db") if k == "coar" else ("dte", "dbe")
        body = []
        for c in CASES:
            r = C[c[:3]]
            body.append([c[3], f"{sgn(r['t-block'][dt][0])} ({r['t-block'][dt][1]})",
                         f"{sgn(r['gauss'][dt][0])} ({r['gauss'][dt][1]})"]
                        + [f"{sgn(r[n][db][0])} ({r[n][db][1]})" for n in fam])
        parts.append((None, table(f"copulacentd{k}", ttl, "Standard errors in parentheses.", "l" + "r" * 7, head_d,
                                  body, size="\\scriptsize", rules=rules_d)))
    return merge("copulacent", "Copula families in the century simulation.",
                 "Afforestation spread uniformly over the cells of each region, 100 years, 4,000 realizations with "
                 "the shared climate multipliers of the article (seed 131), first event stand-replacing, for the "
                 "process and the interannual fire response; the pilot with and without the LANDFIRE bound. "
                 "Distance: the $t$ copula of the article and the Gaussian copula with the correlation function of "
                 "Supplementary Table~\\ref{stab:copula}. Blocks: nested Archimedean copulas, and $t$ and Gaussian "
                 "copulas with block-constant correlation, on a hierarchy of grid blocks of $2^k \\times 2^k$ cells, "
                 "with one parameter per level fitted by the same composite likelihood (Supplementary "
                 "Note~\\ref{snote:regions}). Changes are relative, with standard errors from 400 paired bootstrap "
                 "resamples of the realizations; the first column is the effect of the block structure, the "
                 "last five the effect of the family on the same structure.", parts)
