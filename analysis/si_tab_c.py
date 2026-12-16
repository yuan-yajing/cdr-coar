"""Generators of Supplementary Tables (see tools_make_si_tables.py for the numbering): coupled reversal-climate simulator and Picard iteration."""
import re
from si_tab_common import OUT, read, block, lines_matching, num, table
import json
import os
OBS_F = json.load(open(os.path.join(OUT, "m1_b.json")))["f"]

MODE = {"como": "Comonotone", "cmf": "Climate-matched", "mf": "Mean field"}
ROW = (r"^(\S+(?: \S+)*?)\s{2,}([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+|nan)\s+\|\s+([+\-0-9.]+)\s+([+\-0-9.]+)\s+"
       r"([+\-0-9.]+)\s+([+\-0-9.]+)\s+([+\-0-9.]+)\s*$")


def label(case):
    tok = case.split()
    mode, rest = MODE.get(tok[0]), tok[1:]
    if mode is None:
        return None
    kap, S, var = "1", "100", "forest, ECS 3 K"
    for t in rest:
        if t.startswith("k"):
            kap = t[1:]
        elif t.startswith("S"):
            S = t[1:]
        elif t == "mixed":
            var = "mixed fleet"
        elif t.startswith("ECS"):
            var = f"forest, ECS {t[3:]} K"
    return mode, kap, S, var


def coupled():
    body = []
    for name, sens in (("03_coupled_simulator.txt", "Process"), ("03_coupled_simulator_obsA.txt", "Observed")):
        t = block(read(name), "case ", "Picard")
        rows = [m.groups() for m in lines_matching(t, ROW)]
        first = True
        for g in rows:
            lab = label(g[0])
            if lab is None:
                continue
            mode, kap, S, var = lab
            body.append([sens if first else "", mode, kap, S, var, g[1], g[2], g[3],
                         "--" if g[4] == "nan" else g[4]] + [num(x, 2, True) for x in g[5:10]])
            first = False
        body.append("MID")
    body.pop()
    return table("coupled", "Coupled reversal--climate simulator.", "Coupling to"
                 " a global fleet of final stock $S$ "
                 "(GtCO$_2$; forest, or the mixed fleet of 50\\% forest, 30\\% soil carbon and 20\\% geological "
                 "storage) with fire sensitivities of the process models (0.14 per K of global warming) or the "
                 f"observed interannual response ({OBS_F:.2f} per K); additional global warming in 2120 (mean and 95th "
                 "percentile, K), effective emission of the fleet over 100 years (GtCO$_2$), branching ratio $n$ "
                 "(forest fleets of 100~GtCO$_2$), and relative changes (\\%) of the expected loss, "
                 "$\\CoaR_{0.95}$, $\\CoES_{0.95}$ and the carbon at risk under the registry and forward "
                 "conventions. Exogenous run, $\\E[L]$ 0.4127, $\\CoaR_{0.95}$ 0.6152, $\\CoES_{0.95}$ 0.6650.",
                 "lllllrrrrrrrrr",
                 [["Sensitivity", "Fleet", "$\\kappa$", "$S$", "Variant", "$\\Delta T_g$", "p95", "Emission", "$n$",
                   "$\\E[L]$", "CoaR", "CoES", "CaR reg.", "CaR fwd."]], body,
                 size="\\scriptsize\\setlength{\\tabcolsep}{3.5pt}")


def sci(x):
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return m if int(e) == 0 else f"${m} \\times 10^{{{int(e)}}}$"


def picard():
    t = block(read("03_coupled_simulator.txt"), "CoaR - CoaR_mf (%)", "\n\n")
    rows = {}
    for m in lines_matching(t, r"^\s+(\d+)\s+(high)?(\d)\s+([0-9.e+\-]+)\s+([0-9.e+\-]+)\s+([+\-0-9.]+)"):
        key = (int(m.group(1)), bool(m.group(2)))
        rows.setdefault(key, []).append((float(m.group(4)), float(m.group(5)), float(m.group(6))))
    body = []
    for (kap, hi), v in rows.items():
        assert len(v) == 6 and max(x[0] for x in v) == 0.0          # iterate j exact for t <= j
        cells = [sci(x[1]) for x in v]
        body.append([str(kap) + (", high start" if hi else ""), *cells, num(v[0][2], 2, True), num(v[-1][2], 3, True)])
    return table("picard", "Convergence of the Picard iteration.", "Largest absolute difference (K) between the "
                 "warming path of Picard iterate $p$ and the self-consistent mean-field path over the century, for "
                 "the process sensitivities and a fleet of 100~GtCO$_2$, from a zero starting path and, for "
                 "$\\kappa = 300$, from a warming of $0.5\\,t/100$~K; the difference over the first $p$ years is "
                 "zero for every iterate. The last columns give CoaR$_{0.95}$ of iterates 1 and 6 minus that of the mean "
                 "field (\\%).", "lrrrrrrrr",
                 [["$\\kappa$", "$p = 1$", "2", "3", "4", "5", "6", "CoaR, $j=1$", "CoaR, $j=6$"]], body,
                 size="\\footnotesize")
