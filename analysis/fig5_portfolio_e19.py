"""Figure 5 of the compressed article: the panels of fig5_portfolio_lag.py (unchanged, imported)
in the order the Results cite them: a frontier, b mix, c Euler buffer rates (as before), d and e the maps of the
afforestation deployed and of its marginal buffer rate (were e, f), f cost change and regret under each temperature
response (was d). The maps move to the left of the lower row and the response panel to the right.
Value labels that the axes already show are removed with fig_axisnum_e19.strip.
The rates of geological storage (0.0004, 0.0012) stay: the axis from 0 to 1 cannot show them.
Output: paper/figures_draft/fig5_portfolio_e19.{pdf,png}
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
import fig5_portfolio_lag as F5
import fig_axisnum_e19 as AX
plt = S.plt


def main():
    fe, ee, flat_e = F5.frontier("07_portfolio_evidence_lag.txt")
    fi, ei, flat_i = F5.frontier("07_portfolio_lag.txt")
    cost, reg = F5.responses()
    cache = np.load(os.path.join(S.CACHE, "portfolio_cells.npz"))
    print("euler e", ee, flat_e)
    print("cost", cost)
    print("regret", reg)
    fig = plt.figure(figsize=(S.W2, 168 * S.MM))
    top = fig.add_gridspec(1, 3, width_ratios=(1, 1, 1.12), wspace=0.5, left=0.065, right=0.99, top=0.95,
                           bottom=0.705)
    ax = fig.add_subplot(top[0])
    F5.panel_a(ax, fe, fi)
    S.label(ax, "a", x=-0.3, y=1.02)
    ax = fig.add_subplot(top[1])
    F5.panel_b(ax, fe)
    S.label(ax, "b", x=-0.28, y=1.02)
    ax = fig.add_subplot(top[2])
    F5.panel_c(ax, ee, flat_e, ei, flat_i)
    S.label(ax, "c", x=-0.58, y=1.02)
    axm = F5.maps(fig, [[0.045, 0.13, 0.215, 0.47], [0.275, 0.13, 0.215, 0.47]], cache)
    S.label(axm[0], "d", x=-0.2, y=1.0)
    S.label(axm[1], "e", x=-0.06, y=1.0)
    bot = fig.add_gridspec(1, 1, left=0.635, right=0.99, top=0.53, bottom=0.085)
    axd = F5.panel_d(fig, bot[0], cost, reg)
    S.label(axd[0], "f", x=-0.72, y=1.09)
    AX.strip(fig, extra=(r"^flat ",), keep=("0.0004", "0.0012"))
    S.save(fig, "fig5_portfolio_e19", raster=True)


if __name__ == "__main__":
    main()
