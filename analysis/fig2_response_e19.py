"""Figure 2 of the compressed article: the panels of fig2_temperature_lag.py (unchanged, imported)
in the order the Results cite them: a elasticities (its panel a), b century CoaR95 by temperature response and fuel
ceiling (its panel c), c retrospective test (its panel b). The shaded years 2023-2025 are labelled 'post hoc' instead
of 'holdout', because the Results call them scored after the analysis and not a registered test.
Value labels that the axes already show are removed with fig_axisnum_e19.strip.
Output: paper/figures_draft/fig2_response_e19.{pdf,png}
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
import fig2_temperature_lag as F2
import fig_axisnum_e19 as AX
plt = S.plt


def main():
    fig = plt.figure(figsize=(S.W2, 62 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1.05, 1.15), wspace=0.42, left=0.06, right=0.995, top=0.95,
                          bottom=0.17)
    ax = fig.add_subplot(gs[0])
    el = F2.panel_a(ax)
    S.label(ax, "a", x=-0.27)
    ax = fig.add_subplot(gs[1])
    r = F2.panel_c(ax)
    S.label(ax, "b", x=-0.22)
    ax = fig.add_subplot(gs[2])
    F2.panel_b(ax)
    hold = [t for t in ax.texts if t.get_text() == "holdout"]
    if len(hold) != 1:
        raise RuntimeError(f"expected one 'holdout' label in the retrospective panel, found {len(hold)}")
    hold[0].set_text("post hoc")
    S.label(ax, "c", x=-0.2)
    print("elasticities per K regional:", [(e["name"], round(e["tot"], 3), round(e["half"], 3)) for e in el])
    print("CoaR95:", {k: round(100 * v, 1) for k, v in r.items()})
    AX.strip(fig)
    S.save(fig, "fig2_response_e19")


if __name__ == "__main__":
    main()
