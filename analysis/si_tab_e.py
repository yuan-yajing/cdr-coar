"""Generators of Supplementary Tables (see tools_make_si_tables.py for the numbering): convexity tests, portfolios under the temperature responses, soil and
geological evidence."""
import re
from si_tab_common import read, block, lines_matching, num, table
from si_tab_d import TECH


def homogeneity():
    t = read("07b_convexity.txt")
    a = block(t, "(a) scale direction", "(b)")
    s = re.search(r"\n\s+s\s+([0-9. ]+)\n", a).group(1).split()[1:]
    body = []
    for m in re.finditer(r"\n\s+kappa\s+(\d+)\s+nan\s+([0-9. ]+?)\s+\[max tilt ([0-9.]+)\]", a):
        body.append([m.group(1)] + m.group(2).split() + [m.group(3)])
    c = block(t, "(c) subadditivity", "largest hazard tilt")
    sub = [m.groups() for m in lines_matching(c, r"^\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+"
                                                 r"([+\-0-9.]+)\s+\[max tilt ([0-9.]+)\]")]
    note = "; ".join(f"{g[1]} + {g[2]} = {g[3]} against {g[4]} ({num(g[5], 2, True)}) for $\\kappa = {g[0]}$"
                     for g in sub)
    return table("homog", "Homogeneity of the coupled CoES.", "Ratio $\\CoES(L_c(s\\mathbf u_0)) / "
                 "\\{s\\,\\CoES(L(\\mathbf u_0))\\}$ for the central portfolio of the illustrative inputs scaled by "
                 "$s$ (fleet of 100~GtCO$_2$ at $s = 1$, observed fire sensitivity), with the largest hazard tilt. "
                 "Subadditivity, CoES (pte) of the forest part plus the rest, each with its own fleet, against the "
                 "whole, " + note + ".", "l" + "r" * (len(s) + 1),
                 [["$\\kappa$"] + [f"$s = {x}$" if i == 0 else x for i, x in enumerate(s)] + ["Tilt"]], body,
                 size="\\footnotesize")


def segments():
    t = block(read("07b_convexity.txt"), "(b) segments", "(c)")
    body = []
    for m in lines_matching(t, r"^\s+(forest|soil|offshore)\s+kappa\s+(\d+)\s+([+\-0-9. ]+?)\s+min 2nd diff ([+\-0-9.]+)"
                               r" \(CoES ([0-9.]+) -> ([0-9.]+)\)\s+\[max tilt ([0-9.]+)\]"):
        dev = [float(x) for x in m.group(3).split()]
        body.append([TECH[m.group(1)] if m.group(2) == "0" else "", m.group(2), num(min(dev), 2), num(max(dev), 2),
                     num(m.group(4), 3, True), m.group(5), m.group(6), m.group(7)])
    ev = block(read("07_portfolio_evidence.txt"), "Convexity along", "run time")
    mm = re.search(r"min second difference: exogenous ([+\-0-9.]+), coupled ([+\-0-9.]+)", ev)
    return table("segments", "Convexity of the coupled CoES along segments.", "Segments from the central portfolio "
                 "of the illustrative inputs to single-technology portfolios of equal expected delivery; smallest "
                 "and largest deviation of the coupled CoES from its chord (pte; positive values would violate "
                 "convexity), smallest second difference on nine equally spaced points, CoES at the two ends and "
                 "the largest hazard tilt. Along the segment between the frontier portfolios at $f = 1$ and $f = "
                 "0.05$ of the evidence-based inputs ($\\kappa = 30$) the smallest second difference is "
                 f"{num(mm.group(1), 4)} without and {num(mm.group(2), 4)} with coupling.", "lrrrrrrr",
                 [["Segment to", "$\\kappa$", "Min dev.", "Max dev.", "Min 2nd diff.", "CoES start", "CoES end",
                   "Tilt"]], body, size="\\footnotesize")


def responses():
    t = read("11_portfolio_warming_evidence.txt")
    blocks = t.split("\n2 Least-cost portfolio at CoES <= ")[1:]
    pat = (r"^\s+([a-z\-]+(?: \(article\))?(?:, ceiling [AB])?)\s+(\d+)\s+([+\-0-9.]+)%\s+([0-9.]+)\s+\|\s+([0-9.]+)%\s+"
           r"([0-9.]+)%\s+([0-9.]+)%\s+([0-9.]+)%\s+\|\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+"
           r"([0-9.]+)")
    reg = {m.group(1): m.groups() for m in lines_matching(block(t, "\n3 Regret"),
                                                           r"^\s+([a-z\-]+(?: \(article\))?(?:, ceiling [AB])?)\s+"
                                                           r"([0-9.]+)\s+([+\-0-9.]+)%\s+([0-9.]+)\s+([+\-0-9.]+)%")}
    body = []
    for b in blocks:
        bud = re.match(r"([0-9.]+) pte", b).group(1)
        for i, m in enumerate(lines_matching(b, pat)):
            g = m.groups()
            lab = g[0].replace("(article)", "(ref.~\\citep{Yuan2026})")
            row = [f"{bud} pte" if i == 0 else "", lab[0].upper() + lab[1:], f"{int(g[1]):,}", num(g[2], 1, True),
                   g[3], g[4], g[5], g[6], g[7], g[8], g[9], g[12]]
            r = reg[g[0]]
            row += [num(r[2], 1, True), num(r[4], 1, True)] if bud.startswith("267") else ["", ""]
            body.append(row)
        body.append("MID")
    body.pop()
    return table("tresp", "Portfolios under the temperature responses.", "Least-cost portfolio with the evidence-based "
                 "inputs at the central and the tight absolute CoES budget for each temperature response of the fire "
                 "hazard (3,000 realizations; forest reversal years simulated again on the random numbers of the "
                 "frontier); cost, its change relative to the process response, shadow price (USD per pte), share of the "
                 "expected delivered cooling (\\%), marginal buffer rates of afforestation and soil carbon and the "
                 "flat rate; for the central budget, the regret of the portfolio designed for the process response, "
                 "its CoES over the budget and its expected delivery against $B_E$ (\\%).", "llrrrrrrrrrrrr",
                 [["Budget", "Response", "Cost", "$\\Delta$\\%", "Price", "Forest", "Soil", "Offsh.", "Onsh.",
                   "$r_{\\mathrm f}$", "$r_{\\mathrm s}$", "Flat", "CoES", "Delivery"]], body, size="\\scriptsize")


def soilgeo():
    t = read("12_soil_geo.txt")
    st = block(t, "Stand-alone technology losses", "\n\n")
    body = []
    for m in lines_matching(st, r"^\s+(07 base|soil S\d|geo G\d|evidence S\d \+ G\d)\s+forest\s+([0-9./ ]+?)\s+soil\s+"
                                r"([0-9./ ]+?)\s+offshore\s+([0-9./ ]+?)\s+onshore\s+([0-9./ ]+?)\s+rho_geo ([+\-0-9.]+)"):
        g = m.groups()
        soil = g[2].replace(" ", "")
        onsh = g[4].replace(" ", "")
        body.append([CASE[g[0]], soil, onsh, num(g[5], 2, True)])
    cp = block(t, "Cost-only portfolio", "\n\n")
    co = {m.group(1): m.groups() for m in lines_matching(cp, r"^\s+(07 base|soil S\d|geo G\d|evidence S\d \+ G\d)\s+"
                                                             r"(\d+)\s+([0-9.]+)\s+\|\s+([0-9.]+)%\s+([0-9.]+)%")}
    lc = block(t, "Least-cost portfolio at CoES", "run time")
    pat = (r"^\s+(07 base|soil S\d|geo G\d|evidence S\d \+ G\d)\s+(\d+)\s+([+\-0-9.]+)%\s+([0-9.]+)\s+\|\s+([0-9.]+)%\s+"
           r"([0-9.]+)%\s+([0-9.]+)%\s+([0-9.]+)%\s+\|\s+([0-9.]+)\s+([0-9.]+)")
    for m, row in zip(lines_matching(lc, pat), body):
        g = m.groups()
        c = co[g[0]]
        assert CASE[g[0]] == row[0]
        row += [f"{int(c[1]):,}", c[2], f"{int(g[1]):,}", num(g[2], 1, True), g[3], g[4], g[5], g[8], g[9]]
    return table("soilgeo", "Soil-carbon and geological settings in the portfolio.", "Stand-alone loss of soil carbon "
                 "on all pilot cells and of onshore geological storage (E[L] / CoaR$_{0.95}$ / CoES$_{0.95}$, \\% of "
                 "the contracted cooling; afforestation 41.2 / 61.4 / 66.7 and offshore storage 0.0 / 0.1 / 0.1 in "
                 "every setting), correlation of the offshore and onshore losses, the portfolio that meets only the "
                 "delivery constraint (cost, CoES in pte), and the least-cost portfolio at the central budget of the "
                 "illustrative inputs (189.2 pte), with cost, change, shadow price, delivered shares of afforestation and "
                 "soil carbon (\\%) and their marginal buffer rates.", "lllrrrrrrrrrr",
                 [["", "\\multicolumn{2}{c}{Stand-alone loss}", "", "\\multicolumn{2}{c}{Delivery only}",
                   "\\multicolumn{7}{c}{Least cost at 189.2 pte}"],
                  ["Setting", "Soil", "Onshore", "$\\rho_{\\mathrm{geo}}$", "Cost", "CoES", "Cost", "$\\Delta$\\%",
                   "Price", "Forest", "Soil", "$r_{\\mathrm f}$", "$r_{\\mathrm s}$"]], body, size="\\scriptsize",
                 rules=("\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}\\cmidrule(lr){7-13}",))


CASE = {"07 base": "S1, G1 (illustrative)", "soil S2": "S2, G1", "soil S3": "S3, G1", "soil S4": "S4, G1",
        "geo G2": "S1, G2", "geo G3": "S1, G3", "evidence S2 + G2": "S2, G2 (evidence-based)",
        "evidence S4 + G2": "S4, G2"}
