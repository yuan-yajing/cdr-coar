"""Extended Data Figure 1 under the fire-temperature convention lag (copy of fig_ed1_retro.py, which stays the cur
version). The three temperature versions (temperature terms, shifted climate, trend) come from 33b's lag run
(m1 / common / trend lag, Q and PIT from out/33b_lag_holdout.npz); the three versions with disturbance history come
from 08c's lag run (out/08c_retro_hist_lag.npz, since 2026-12-15; before, 08a's booking-year fits); the
other versions are 08a's, which do not use the fire-temperature convention (08c's npz holds them identically).
Output fig_ed1_retro_lag.

Extended Data Figure 1 - Retrospective buffer test of the pilot portfolio.
a  ratio of the ex ante 95% buffer to the observed annual loss of a uniform portfolio over the pilot cells, by
   version and year (2011-2022 test, 2023-2025 post hoc holdout); dots mark years whose loss exceeded the buffer
b  probability integral transform of the observed loss under each version
c  exceedances of the alpha-quantile in 2011-2022 for alpha = 0.946, 0.90, 0.838 against the expected number
Versions: all-or-nothing reversal (binary) of the CDR article with Gaussian copula and fire floor, with t copula and
floor, t copula without floor, with disturbance history; partial loss (gamma severity tied to the latent depth) with
the article hazard, with temperature terms (m1), with history (tied and independent severities), and the two
warming versions of 09 (shifted climate, trend); lognormal and proportional references. The 08a 'm1+warming'
version double-counted the near-term ramp and is replaced by the 09 'common' version.
Inputs: out/08a_retro_buffer.npz, out/08c_retro_hist_lag.npz, out/33b_lag_holdout.npz
Output: paper/figures_draft/fig_ed1_retro_lag.{pdf,png}
"""
import os
import sys
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
plt = S.plt

ALPHAS = (1 - 10 / 185, 0.90, 1 - 30 / 185)
VERS = [("08a", "paper_bin_floor_gauss", "Binary, Gaussian, floor (article)"),
        ("08a", "paper_bin_floor_t", "Binary, $t$, floor"),
        ("08a", "paper_bin_t", "Binary, $t$, no floor"),
        ("08c", "hist_bin_floor_t", "Binary, $t$, floor, history"),
        ("08a", "paper_marked_t", "Partial, article hazard"),
        ("33b", "m1 lag", "Partial, temperature terms"),
        ("08c", "hist_marked_t", "Partial, history"),
        ("08c", "hist_marked-indep_t", "Partial, history, indep. severity"),
        ("33b", "common lag", "Partial, shifted climate"),
        ("33b", "trend lag", "Partial, trend"),
        ("08a", "lognormal", "Lognormal of the regional series"),
        ("08a", "proportional_1.18", "Proportional, 1.18 × mean")]
# diverging, red = observed loss above the buffer, blue = covered, light grey midpoint
DIV = LinearSegmentedColormap.from_list("div", ["#8a1b1d", "#d95843", "#f1b9a8", "#e6e6e6", "#a9c8ec", "#3987e5",
                                                "#184f95"])


def load():
    z8 = np.load(os.path.join(S.OUT, "08a_retro_buffer.npz"))
    z9 = np.load(os.path.join(S.OUT, "33b_lag_holdout.npz"))
    zc = np.load(os.path.join(S.OUT, "08c_retro_hist_lag.npz"))
    yrs, loss = z8["years"], z8["loss"]
    assert np.array_equal(zc["years"], yrs) and np.array_equal(zc["loss"], loss)
    assert np.array_equal(z9["years"], yrs) and np.allclose(z9["loss"], loss, rtol=1e-6)
    Q, P = [], []
    for src, key, _ in VERS:
        if src in ("08a", "08c"):
            z = z8 if src == "08a" else zc
            Q.append(z[f"Q_{key}"])
            P.append(z[f"PIT_{key}"])
        else:
            Q.append(z9[f"{key}|Q"])
            P.append(z9[f"{key}|P"])
    return yrs, loss, np.array(Q), np.array(P)


def matrix(ax, M, cmap, norm, yrs, mark=None, mark_open=None, rowlabels=None):
    nv, ny = M.shape
    xs = np.r_[np.arange(12), np.arange(12, 15) + 0.35]                     # gap before the holdout
    for i in range(nv):
        for j in range(ny):
            v = M[i, j]
            if not np.isfinite(v):
                continue
            ax.add_patch(plt.Rectangle((xs[j] - 0.47, nv - 1 - i - 0.45), 0.94, 0.9, color=cmap(norm(v)), lw=0))
            if mark is not None and mark[i, j]:
                ax.plot([xs[j]], [nv - 1 - i], marker="o", ms=2.0, color=S.INK, mec="white", mew=0.35, zorder=3)
            if mark_open is not None and mark_open[i, j]:
                ax.plot([xs[j]], [nv - 1 - i], marker="s", ms=1.9, mfc="white", mec=S.INK, mew=0.3, zorder=3)
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_ylim(-0.6, nv - 0.4)
    ax.set_xticks(xs[[0, 3, 6, 9, 12, 14]])
    ax.set_xticklabels([str(yrs[k]) for k in (0, 3, 6, 9, 12, 14)])
    ax.set_yticks(range(nv))
    ax.set_yticklabels(rowlabels[::-1] if rowlabels else [])
    ax.tick_params(axis="y", length=0)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=2)
    for y in (nv - 4.5, nv - 10.5):                                          # binary | partial | references
        ax.axhline(y, color=S.INK2, lw=0.5)


def main():
    yrs, loss, Q, P = load()
    ratio = Q[:, :, 0] / loss[None, :]
    exc = Q[:, :, 0] < loss[None, :]
    test = yrs <= 2022
    nexc = np.array([[int((Q[v, test, 1 + a] < loss[test]).sum()) for a in range(3)] for v in range(len(VERS))])
    fig = plt.figure(figsize=(S.W2, 82 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1, 0.62), wspace=0.1, left=0.251, right=0.999, top=0.93, bottom=0.2)
    names = [v[2] for v in VERS]
    ax = fig.add_subplot(gs[0])
    nrm = TwoSlopeNorm(0.0, -2.0, 2.0)
    matrix(ax, np.log2(ratio), DIV, nrm, yrs, mark=exc, rowlabels=names)
    S.label(ax, "a", x=-0.92, y=1.03)
    pos = ax.get_position()                                             # colour bar centred under the matrix
    cax = fig.add_axes([pos.x0 + 0.125 * pos.width, 0.085, 0.75 * pos.width, 0.022])
    sm = plt.cm.ScalarMappable(norm=nrm, cmap=DIV)
    cb = S.colorbar(fig, sm, cax, "Buffer / loss (dots: loss above buffer)", extend="both")
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.set_ticklabels(["1/4", "1/2", "1", "2", "4"])
    ax = fig.add_subplot(gs[1])
    pn = Normalize(0, 1)
    with np.errstate(invalid="ignore"):                                 # tails marked for black-and-white print
        matrix(ax, P, DIV.reversed(), pn, yrs, mark=P > 0.95, mark_open=P < 0.05)
    S.label(ax, "b", x=-0.05, y=1.03)
    pos = ax.get_position()                                             # colour bar centred under the matrix
    cax = fig.add_axes([pos.x0 + 0.125 * pos.width, 0.085, 0.75 * pos.width, 0.022])
    cb = S.colorbar(fig, plt.cm.ScalarMappable(norm=pn, cmap=DIV.reversed()), cax, "PIT of the observed loss (dots > 0.95, squares < 0.05)")
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["0", "0.5", "1"])
    ax = fig.add_subplot(gs[2])
    nv = len(VERS)
    for i in range(nv):
        ax.axhline(nv - 1 - i, color=S.GRID, lw=0.4, zorder=0)
    for a, (al, mk, col) in enumerate(zip(ALPHAS, ("o", "s", "^"), (S.CAT[0], S.CAT[1], S.CAT[2]))):
        off = (a - 1) * 0.22
        ax.plot(nexc[:, a], nv - 1 - np.arange(nv) + off, ls="none", marker=mk, ms=3.0, color=col, mec="white",
                mew=0.3, label=f"$\\alpha$ = {al:.3f}", zorder=3)
        ax.plot([12 * (1 - al)] * nv, nv - 1 - np.arange(nv) + off, ls="none", marker="x", ms=2.6, color=col,
                mew=0.6, zorder=2)
    ax.plot([], [], ls="none", marker="x", ms=2.6, color=S.INK2, mew=0.6, label="Expected")
    ax.set_ylim(-0.6, nv - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.5, 10.5)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("Exceedances, 2011–2022")
    for y in (nv - 4.5, nv - 10.5):
        ax.axhline(y, color=S.INK2, lw=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=5.4, handletextpad=0.2,
              columnspacing=0.6, labelspacing=0.25, borderaxespad=0.1)
    S.label(ax, "c", x=-0.05, y=1.03)
    print("exceedances (0.946, 0.90, 0.838):", dict(zip([v[1] for v in VERS], nexc.tolist())))
    print("covered at 95% in 2011-22:", dict(zip([v[1] for v in VERS], (~exc[:, test]).sum(1).tolist())))
    S.save(fig, "fig_ed1_retro_lag")


if __name__ == "__main__":
    main()
