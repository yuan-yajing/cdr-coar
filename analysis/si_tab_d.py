"""Generators of Supplementary Tables (see tools_make_si_tables.py for the numbering): portfolio frontier, Euler allocation, buffer identities, coupling in the programme."""
import re
from si_tab_common import read, block, lines_matching, num, table

INPUTS = (("07_portfolio_evidence.txt", "Evidence-based (S2, G2)"), ("07_portfolio.txt", "Illustrative (S1, G1)"))
TECH = {"forest": "Afforestation", "soil": "Soil carbon", "offshore": "Geological, offshore",
        "onshore": "Geological, onshore"}


def frontier():
    body = []
    pat = (r"^\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+\|\s+([0-9.]+)%\s+([0-9.]+)%\s+"
           r"([0-9.]+)%\s+([0-9.]+)%\s+\|\s+(\d+)")
    for name, lab in INPUTS:
        t = read(name)
        rows = [m.groups() for m in lines_matching(block(t, "Frontier", "shadow price"), pat)]
        assert len(rows) == 6
        c0 = float(rows[0][2])
        for i, g in enumerate(rows):
            body.append([lab if i == 0 else "", g[0], g[1], f"{float(g[2]):,.0f}", num(100 * (float(g[2]) / c0 - 1), 1),
                         g[4], g[5], g[6], g[7], g[8], g[9], g[10]])
        body.append("MID")
    body.pop()
    return table("frontier", "Frontier of least-cost portfolios.", "Budget $\\bar C(f)$ of $\\CoES_{0.95}$ (pte), "
                 "cost (USD for units of one tonne of final contracted stock) and its excess over the portfolio that "
                 "meets only the delivery constraint ($f = 1$), CoES per pte contracted, shadow price of the budget "
                 "(USD per pte), share of the expected delivered cooling by technology (\\%) and the number of "
                 "column-generation iterations. Finite differences give a shadow price at $f = 0.5$ of 18.48 (evidence-"
                 "based) and 85.03 (illustrative) USD per pte.", "lrrrrrrrrrrr",
                 [["Inputs", "$f$", "$\\bar C$", "Cost", "+\\%", "CoES/$B$", "Price", "Forest", "Soil", "Offsh.",
                   "Onsh.", "Iter."]], body, size="\\footnotesize")


def euler():
    body = []
    pat = (r"^\s+(forest|soil|offshore|onshore)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)%\s+"
           r"([0-9.]+)%")
    flat = []
    for name, lab in INPUTS:
        t = read(name)
        b = block(t, "Euler allocation", "Cooling-unit buffer")
        flat.append(re.search(r"flat rate CoES / sum u b = ([0-9.]+)", b).group(1))
        for i, m in enumerate(lines_matching(b, pat)):
            g = m.groups()
            body.append([lab if i == 0 else "", TECH[g[0]], g[1], g[2], g[3], g[4], g[5], g[6]])
        body.append("MID")
    body.pop()
    return table("euler", "Euler allocation at the central budget.", "Deployed final stock (units), marginal buffer "
                 "rate (pte of CoES per pte contracted; mean over the deployed variables weighted by their contracted "
                 "cooling, and 10th and 90th percentiles over them), and the shares of CoES and of the contracted "
                 f"cooling (\\%). Flat rates {flat[0]} and {flat[1]}; the Euler contributions add up to CoES in "
                 "both portfolios.", "llrrrrrr",
                 [["Inputs", "Technology", "Deployed", "Rate", "p10", "p90", "CoES (\\%)", "Contracted (\\%)"]], body,
                 size="\\footnotesize")


def buffer():
    body = []
    pat = (r"^\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$")
    for name, lab in INPUTS:
        b = block(read(name), "Cooling-unit buffer", "Endogenous coupling")
        for i, m in enumerate(lines_matching(b, pat)):
            g = m.groups()
            body.append([lab if i == 0 else ""] + list(g))
        body.append("MID")
    body.pop()
    return table("buffer", "Cooling-unit buffer of the central portfolio.", "For each ratio of the holding cost to "
                 "the penalty, the buffer $\\Phi^* = \\CoaR_\\alpha$ (pte and share of the contracted cooling), its "
                 "expected cost $G(\\Phi^*)$, $c_b \\CoES_\\alpha$ and the minimum of $G$ on a grid of buffers "
                 "(Proposition~\\ref{prop:buffer}); $c_u = 1$.", "lrrrrrrr",
                 [["Inputs", "$c_b/c_u$", "$\\alpha$", "$\\Phi^*$", "$\\Phi^*/B$", "$G(\\Phi^*)$",
                   "$c_b\\CoES_\\alpha$", "min $G$"]], body, size="\\footnotesize")


def coupling():
    body = []
    pat = (r"^\s+(process|observed) k(\d+) S(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+\|\s+([0-9.]+)\s+([0-9.]+)\s+"
           r"([+\-0-9.]+)\s+\|\s+([0-9.]+)\s+([0-9.]+)\s+([+\-0-9.]+)\s+\|\s+([0-9.]+)\s+([+\-0-9.]+)\s+([0-9.]+)\s+(\d+)")
    for name, lab in INPUTS:
        rows = [m.groups() for m in lines_matching(block(read(name), "Endogenous coupling"), pat)]
        for i, g in enumerate(rows):
            body.append([lab if i == 0 else "", g[0].capitalize(), g[1], g[2], g[3], g[5], g[6], g[7],
                         num(g[8], 2, True), g[9], g[10], num(g[11], 2, True), f"{float(g[12]):,.0f}",
                         num(g[13], 2, True), g[15]])
        body.append("MID")
    body.pop()
    return table("pcoupling", "Coupling in the portfolio programme.", "Additional"
                 " warming in 2120 (K), largest "
                 "hazard tilt, CoES without and with coupling (pte) and the excess (\\%), the Euler sum of the coupled "
                 "CoES against its derivative along the scale direction and the excess of the derivative (\\%), and "
                 "the cost of the sequential convex approximation that meets the budget again, with its increase "
                 "(\\%) and number of iterations.", "llrrrrrrrrrrrrr",
                 [["Inputs", "Sensitivity", "$\\kappa$", "$S$", "$\\Delta T_g$", "Tilt", "CoES", "Coupled", "+\\%",
                   "Euler sum", "d/d$s$", "+\\%", "SCA cost", "+\\%", "Iter."]], body,
                 size="\\scriptsize\\setlength{\\tabcolsep}{3.5pt}")
