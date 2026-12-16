"""Extended Data figure of the hazard estimators: Figure 3 of the long draft
(fig3_estimators_lag.py, unchanged, imported) moved to Extended Data, because the compressed Results give the
estimators one paragraph and Figure 3 now shows the three fire regions (fig3_regions_e19.py). Same panels and layout;
the first model is labelled 'Parametric' instead of 'Parametric (CDR article)', a name the reader does not know (the
caption cites the earlier article for it).
Value labels that the axes already show are removed with fig_axisnum_e19.strip.
Output: paper/figures_draft/fig_ed_estimators_e19.{pdf,png}
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
import fig3_estimators_lag as F3
import fig_axisnum_e19 as AX
plt = S.plt


def main():
    if F3.MODELS[0] != ("cox_paper", "Parametric (CDR article)"):
        raise RuntimeError(f"unexpected first model of fig3_estimators_lag: {F3.MODELS[0]}")
    F3.MODELS[0] = ("cox_paper", "Parametric")
    skill, cal, coar = F3.parse()
    print("skill", skill)
    print("cal", cal)
    print("coar", coar)
    fig = plt.figure(figsize=(S.W2, 60 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=(1.55, 0.72, 0.95), wspace=0.18, left=0.159, right=0.991, top=0.88,
                          bottom=0.17)
    axa = F3.panel_a(fig, gs[0], skill)
    S.label(axa[0], "a", x=-0.95, y=1.08)
    ax = fig.add_subplot(gs[1])
    F3.panel_b(ax, coar)
    S.label(ax, "b", x=-0.08, y=1.08)
    ax = fig.add_subplot(gs[2].subgridspec(1, 1)[0])
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.07, pos.y0, pos.width - 0.07, pos.height + 0.06])
    F3.panel_c(ax, cal)
    S.label(ax, "c", x=-0.3, y=1.0)
    AX.strip(fig)
    S.save(fig, "fig_ed_estimators_e19")


if __name__ == "__main__":
    main()
