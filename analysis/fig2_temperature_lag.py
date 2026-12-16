"""Figure 2 under the fire-temperature convention lag (the article's convention since 2026-12-14; copy of
fig2_temperature.py, which stays the cur version). Changed inputs: panel a the 26c lag fits
(m1r_pilot_lag_{ev,sev}_fire_{total,detrended}) and 26d's frequency-to-rate factor; panel b 33b's lag retrospective
test (m1 / common / trend lag); panel c 10_saturating_lag.txt (33_lag_chain.py). Output fig2_temperature_lag.

Figure 2 - The temperature response of the fire hazard and the century CoaR.
a  elasticity of the expected annual fire-loss rate of the pilot cells to fire-season temperature (per K of
   regional warming), frequency part (beta_freq x frequency-to-rate factor), severity part and total with 95%
   interval, for the regional interannual anomaly, the detrended anomaly and the contrast between cell climatologies
   (04c fits, spec total and detrended); dashed: process models (median 0.139 per K global / fire-season ratio of 14)
b  observed annual loss of a uniform portfolio over the pilot cells and the ex ante 95% quantile of the replay
   (m1), shifted-climate (common) and trend versions (09), test years 2011-2022, post hoc holdout 2023-2025
c  CoaR95 of uniform afforestation 2021-2120 (SSP3-7.0) per temperature response, unbounded and with fuel
   ceilings A and B (10)
Inputs: out/m1_{ev,sev}_fire_{total,detrended}_fixed.csv, out/m1_summary.txt, out/08a_retro_buffer.npz,
out/09_warming_hazard.npz, out/09_warming_hazard.txt, out/10_saturating.txt
Output: paper/figures_draft/fig2_temperature.{pdf,png}
"""
import os
import re
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
plt = S.plt

PROCESS_GLOBAL = 0.139
REG_PER_GLOBAL = __import__("json").load(open(os.path.join(S.OUT, "15_fire_season_grid.json")))["ratio_rg"]  # 15b (gridded); was 14_fire_season.json (1.3864), fixed 2026-12-14


def coef(kind, spec, term):
    d = pd.read_csv(os.path.join(S.OUT, f"m1r_pilot_lag_{kind}_fire_{spec}_fixed.csv")).set_index("name")
    return float(d.loc[term, "mean"]), float(d.loc[term, "sd"])


def elasticities():
    txt = open(os.path.join(S.OUT, "26d_m1_summary_region.txt"), encoding="utf-8").read()     # first block = pilot
    g = float(re.search(r"fire: .*frequency-to-rate factor ([0-9.]+)", txt).group(1))
    out = []
    for name, spec, term in (("Interannual", "total", "treg"), ("Detrended", "detrended", "treg"),
                             ("Space for time", "total", "tclim")):
        bf, sf = coef("ev", spec, term)
        bs, ss = coef("sev", spec, term)
        out.append(dict(name=name, freq=bf * g, sev=bs, tot=bf * g + bs, half=1.96 * np.hypot(sf * g, ss)))
    return out, g


def panel_a(ax):
    el, g = elasticities()
    x = np.arange(len(el))
    w = 0.26
    ax.axhline(0, color=S.INK2, lw=0.5)
    proc = PROCESS_GLOBAL / REG_PER_GLOBAL
    ax.axhline(proc, color=S.GREYS[1], lw=0.7, ls=(0, (3, 2)), zorder=1, label=f"Process models ({proc:.2f})")
    ax.bar(x - w / 2 - 0.02, [e["freq"] for e in el], w, color=S.CAT[0], label="Frequency part", zorder=3)
    ax.bar(x + w / 2 + 0.02, [e["sev"] for e in el], w, color=S.CAT[1], hatch="////", edgecolor="white", lw=0,
           label="Severity part", zorder=3)
    for k, e in enumerate(el):
        ax.errorbar([k + 0.42], [e["tot"]], yerr=[[e["half"]], [e["half"]]], fmt="D", ms=3.0, color=S.INK,
                    mfc=S.INK, elinewidth=0.8, capsize=1.6, zorder=4, label="Total (95% interval)" if k == 0 else None)
        if k < 2:
            ax.annotate(f"{e['tot']:.2f}", (k + 0.42, e["tot"] + e["half"]), xytext=(0, 1.5),
                        textcoords="offset points", ha="center", va="bottom", fontsize=5.6, color=S.INK2)
        else:                                                     # small interval: label to the right
            ax.annotate(f"{e['tot']:.2f}", (k + 0.42, e["tot"] - e["half"]), xytext=(0, -2),
                        textcoords="offset points", ha="center", va="top", fontsize=5.6, color=S.INK2,
                        path_effects=S.halo(1.2))
    ax.set_xticks(x + 0.1)
    ax.set_xticklabels([e["name"] for e in el])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 2.75)
    ax.set_ylim(-0.35, 2.45)                                      # lag: the interannual label (1.21 + 0.47) would
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])                        # reach the legend at the cur limit of 2.0
    ax.set_ylabel("Elasticity of fire-loss rate (K$^{-1}$)")
    h, l = ax.get_legend_handles_labels()
    order = [l.index(s) for s in ("Frequency part", "Severity part", "Total (95% interval)")] +         [k for k, s in enumerate(l) if s.startswith("Process")]
    ax.legend([h[k] for k in order], [l[k] for k in order], loc="upper center", ncol=2, fontsize=5.6,
              handlelength=1.6, labelspacing=0.35, columnspacing=0.8, borderaxespad=0.1)
    return el


def cover(txt, name):
    m = re.search(rf"\n\s+{re.escape(name)}\s+(\d+)/12", txt)
    return m.group(1)


def panel_b(ax):
    z9 = np.load(os.path.join(S.OUT, "33b_lag_holdout.npz"))
    yrs, loss = z9["years"], z9["loss"]
    t9 = open(os.path.join(S.OUT, "33b_lag_holdout.txt"), encoding="utf-8").read()
    ax.axvspan(2022.5, 2025.6, color="#eeeeee", lw=0, zorder=0)
    ax.text(2024.05, 5.1, "holdout", ha="center", va="top", fontsize=5.6, color=S.INK2, zorder=5)
    ax.bar(yrs, loss, 0.62, color=S.GREYS[0], zorder=2, label="Observed loss")
    vers = [("m1", "m1 lag|Q", "m1 lag", "Replay"), ("common", "common lag|Q", "common lag",
            "Shifted climate"), ("trend", "trend lag|Q", "trend lag", "Trend")]
    for k, (key, qk, tname, lab) in enumerate(vers):
        q = z9[qk][:, 0]
        st = S.style_series(k)
        ax.plot(yrs, q, color=st["color"], ls=st["linestyle"], marker=st["marker"], ms=2.6, lw=0.9, zorder=4,
                mec="white", mew=0.3, label=f"{lab} 95% ({cover(t9, tname)}/12 covered)")
    ax.set_xlim(2010.4, 2025.6)
    ax.set_xticks([2011, 2014, 2017, 2020, 2023])
    ax.set_ylim(0, 5.2)
    ax.set_ylabel("Annual loss (% of canopy)")
    ax.set_xlabel("Year")
    ax.legend(loc="upper left", fontsize=5.6, handlelength=2.4, labelspacing=0.35, borderaxespad=0.1)


def saturating():
    txt = open(os.path.join(S.OUT, "10_saturating_lag.txt"), encoding="utf-8").read()
    part = txt.split("P(rev)")[1]
    res = {}
    for m in re.finditer(r"\n\s+([a-z\- ]+?(?:\(article\))?(?:, (?:unbounded|ceiling [AB]))?)\s+([0-9.]+)\s+([0-9.]+)\s+"
                         r"([0-9.]+)\s+([0-9.]+)", part):
        res[m.group(1).strip()] = float(m.group(4))
    return res


def panel_c(ax):
    r = saturating()
    cats = [("process (article)", "Process"), ("space-for-time", "Space-\nfor-time"), ("detrended", "De-\ntrended"),
            ("interannual", "Inter-\nannual"), ("trend-implied", "Trend-\nimplied")]
    lo = min(r["process (article)"], r["space-for-time, unbounded"])
    hi = max(r["process (article)"], r["space-for-time, unbounded"])
    ax.axhspan(100 * lo, 100 * hi, color="#e9e9e9", lw=0, zorder=0)
    ax.text(len(cats) - 0.55, 100 * (lo + hi) / 2, f"{100 * lo:.0f}–{100 * hi:.0f}", ha="right", va="center",
            fontsize=5.6, color=S.INK2)
    sty = {"unbounded": dict(marker="o", mfc="white", mec=S.INK, color=S.INK, ms=3.6, mew=0.8),
           "ceiling A": dict(marker="s", mfc=S.CAT[0], mec=S.CAT[0], color=S.CAT[0], ms=3.4, mew=0.5),
           "ceiling B": dict(marker="^", mfc=S.CAT[1], mec=S.CAT[1], color=S.CAT[1], ms=3.8, mew=0.5)}
    dx = {"unbounded": -0.2, "ceiling A": 0.0, "ceiling B": 0.2}
    for i, (key, _) in enumerate(cats):
        for kind, st in sty.items():
            nm = key if key == "process (article)" else f"{key}, {kind}"
            if nm not in r or (key == "process (article)" and kind != "unbounded"):
                continue
            xx = i + (0 if key in ("process (article)", "space-for-time") else dx[kind])
            v = 100 * r[nm]
            ax.plot([xx], [v], ls="none", zorder=4, **st)
            ax.annotate(f"{v:.1f}", (xx, v), xytext=(0, 3.2 if kind != "ceiling A" else -3.4),
                        textcoords="offset points", ha="center", va="bottom" if kind != "ceiling A" else "top",
                        fontsize=5.2, color=S.INK2, path_effects=S.halo(1.2), zorder=5)
    for kind, st in sty.items():
        ax.plot([], [], ls="none", label={"unbounded": "Unbounded", "ceiling A": "Ceiling A (historical fuel)",
                                          "ceiling B": "Ceiling B (warmer analogue)"}[kind], **st)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c for _, c in cats], fontsize=5.8)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(cats) - 0.5)
    ax.set_ylim(50, 113)                                          # lag: the unbounded values (91-97) would sit
    ax.set_yticks(range(50, 101, 10))                             # under the legend at the cur limit of 102
    ax.set_ylabel("CoaR$_{0.95}$ (% of contracted cooling)")
    ax.legend(loc="upper left", fontsize=5.6, handletextpad=0.3, labelspacing=0.35, borderaxespad=0.1)
    return r


def main():
    fig = plt.figure(figsize=(S.W2, 62 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1.15, 1.05), wspace=0.42, left=0.06, right=0.995, top=0.95,
                          bottom=0.17)
    ax = fig.add_subplot(gs[0])
    el = panel_a(ax)
    S.label(ax, "a", x=-0.27)
    ax = fig.add_subplot(gs[1])
    panel_b(ax)
    S.label(ax, "b", x=-0.2)
    ax = fig.add_subplot(gs[2])
    r = panel_c(ax)
    S.label(ax, "c", x=-0.22)
    print("elasticities per K regional:", [(e["name"], round(e["freq"], 3), round(e["sev"], 3), round(e["tot"], 3),
                                            round(e["half"], 3)) for e in el])
    print("CoaR95:", {k: round(100 * v, 1) for k, v in r.items()})
    S.save(fig, "fig2_temperature_lag")


if __name__ == "__main__":
    main()
