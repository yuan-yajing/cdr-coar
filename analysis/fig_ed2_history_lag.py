"""Extended Data Figure 2 under the fire-temperature convention lag (copy of fig_ed2_history.py, which stays the cur
version): reads the lag outputs of 36_estimators_lag.py. Output fig_ed2_history_lag.

Extended Data Figure 2 - Disturbance history in the parametric hazard model (05b/05c, 2001-2022 fits).
a  posterior means and 95% intervals of the history coefficients (per unit of z = log10(1 + 1e4 h)) in the frequency
   (event) and severity parts of the fire and other-disturbance models, without (circles) and with (squares) an
   independent random effect of the cell
b  implied multiplier of the next-year event rate (cloglog link) against the loss of the previous year,
   exp(beta z(h)), with the 95% interval of beta
Input: out/05c_cox_history_lag.txt
Output: paper/figures_draft/fig_ed2_history_lag.{pdf,png}
"""
import os
import re
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
plt = S.plt

TERMS = [("zh1_fire", "Fire, previous year"), ("zh3_fire", "Fire, previous 3 years"),
         ("zhc_fire", "Fire, cumulative since 2001"), ("zh1_other", "Other, previous year"),
         ("zh3_other", "Other, previous 3 years"), ("zhc_other", "Other, cumulative since 2001")]
RESP = [("ev_fire", "Fire, frequency"), ("sev_fire", "Fire, severity"), ("ev_other", "Other, frequency"),
        ("sev_other", "Other, severity")]


def parse():
    t = open(os.path.join(S.OUT, "05c_cox_history_lag.txt"), encoding="utf-8").read()
    num = r"([+\-][0-9.]+) \[([+\-][0-9.]+), ([+\-][0-9.]+)\]"
    out = {}
    for m in re.finditer(rf"\n\s+(\w+)\s+(zh[13c]_\w+)\s+{num}\s+{num}", t):
        out[(m.group(1), m.group(2))] = (tuple(float(m.group(k)) for k in (3, 4, 5)),
                                         tuple(float(m.group(k)) for k in (6, 7, 8)))
    return out


def main():
    c = parse()
    fig = plt.figure(figsize=(S.W2, 70 * S.MM))
    gs = fig.add_gridspec(1, 2, width_ratios=(2.6, 1), wspace=0.22, left=0.165, right=0.99, top=0.9, bottom=0.17)
    sub = gs[0].subgridspec(1, 4, wspace=0.12)
    n = len(TERMS)
    axes = []
    for j, (resp, rlab) in enumerate(RESP):
        ax = fig.add_subplot(sub[j])
        ax.axvline(0, color=S.INK2, lw=0.5, zorder=1)
        for i, (term, _) in enumerate(TERMS):
            y = n - 1 - i
            ax.axhline(y, color=S.GRID, lw=0.4, zorder=0)
            for k, (mk, fill, dy) in enumerate((("o", True, 0.15), ("s", False, -0.15))):
                mu, lo, hi = c[(resp, term)][k]
                col = S.CAT[1] if term.endswith("fire") else S.CAT[0]
                ax.errorbar([mu], [y + dy], xerr=[[mu - lo], [hi - mu]], fmt=mk, ms=2.8, color=col,
                            mfc=col if fill else "white", mec=col, mew=0.7, elinewidth=0.7, capsize=1.0, zorder=3)
        ax.axhline(2.5, color=S.INK2, lw=0.4)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks(range(n))
        ax.set_yticklabels([lab for _, lab in TERMS][::-1] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(-1.0, 1.0)
        ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
        ax.set_xticklabels(["−0.8", "", "0", "", "0.8"])
        ax.text(0.5, 1.01, rlab, transform=ax.transAxes, ha="center", va="bottom", fontsize=6)
        if j == 1:
            ax.set_xlabel("Coefficient per unit of $z$", x=1.06)
        axes.append(ax)
    axes[0].plot([], [], ls="none", marker="o", ms=2.8, color=S.INK2, label="No cell effect")
    axes[0].plot([], [], ls="none", marker="s", ms=2.8, mfc="white", mec=S.INK2, mew=0.7, label="Cell random effect")
    axes[0].legend(loc="upper left", bbox_to_anchor=(-0.95, -0.1), ncol=2, fontsize=5.4, handletextpad=0.2,
                   columnspacing=0.8, borderaxespad=0.1)
    S.label(axes[0], "a", x=-1.25, y=1.04)
    ax = fig.add_subplot(gs[1])
    h = np.logspace(-4, np.log10(0.3), 200)
    z = np.log10(1 + 1e4 * h)
    # with the cell random effect the fire-after-fire coefficient is the same (0.592 against 0.591), so one curve
    cases = [(("ev_fire", "zh1_fire"), 0, "Fire after fire", S.CAT[1], S.DASH[0]),
             (("ev_other", "zh1_fire"), 0, "Other disturbance after fire", S.CAT[0], S.DASH[1])]
    for key, k, lab, col, ls in cases:
        mu, lo, hi = c[key][k]
        ax.plot(100 * h, np.exp(mu * z), color=col, ls=ls, lw=1.0, label=lab, zorder=3)
        if k == 0:
            ax.fill_between(100 * h, np.exp(lo * z), np.exp(hi * z), color=col, alpha=0.18, lw=0, zorder=2)
    mu = c[("ev_fire", "zh1_fire")][0][0]
    z1 = np.log10(1 + 1e4 * 0.01)
    ax.plot([1], [np.exp(mu * z1)], marker="o", ms=3.0, color=S.CAT[1], zorder=4)
    ax.annotate(f"×{np.exp(mu * z1):.1f} at 1%", (1, np.exp(mu * z1)), xytext=(-5, 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=5.4, color=S.INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 30)
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax.set_ylim(0.8, 12)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10])
    ax.set_yticklabels(["1", "2", "5", "10"])
    ax.set_xlabel("Loss in the previous year (% of canopy)")
    ax.set_ylabel("Multiplier of next-year event rate")
    ax.legend(loc="upper left", fontsize=5.4, handlelength=2.2, labelspacing=0.25, borderaxespad=0.1)
    S.label(ax, "b", x=-0.3, y=1.04)
    S.save(fig, "fig_ed2_history_lag")


if __name__ == "__main__":
    main()
