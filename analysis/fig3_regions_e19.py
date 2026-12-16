"""Figure 3 of the compressed article: fire response and century risk in three fire regions.
New figure for the Results paragraph on the other regions, which had none; the estimator figure
(fig3_estimators_lag.py, unchanged) moves to Extended Data as fig_ed_estimators_e19.py.
a  elasticity of the expected fire-loss rate per K of global warming: the regional interannual and detrended anomaly
   of the booking-weighted fire-season temperature (lag total / detrended treg of 26d) times each region's 2080s
   ratio of fire-season to global warming (26g), 95% intervals; south-east Australia also without 2019 and 2020 (26f)
b  century CoaR95 of uniform afforestation 2021-2120 by temperature response, no lower bound of the fire rate (30b)
c  effective number of independent cells M_eff with the shared climate multiplier and without it (sigma_j = 0), for
   the process and the interannual response (34d; the pilot's with the LANDFIRE bound, as in the SI table)
d  equal-weight portfolio of the three regions: reduction of CoaR95 against the mean stand-alone value with one
   climate multiplier shared by the regions (recomputed from 31's stored losses and checked against 31's text) and
   with one drawn for each (31's text), and the reduction if the pooled CoaR fell to the pooled expected loss
e  CoaR95 against CaR95 for the store x setting x region combinations of Supplementary Table tech at 30 and 100 years
   (38, full precision via si_tab_g.parse, which checks the .npy against the text)
No value labels that the axes already show; the count of combinations in e stays, because no axis shows it.
The regexes are those of si_tab_f (Supplementary Table regions), so the figure shows the numbers of the SI tables.
Inputs: out/26d_m1_summary_region.txt, out/26g_season_ratio_region.txt, out/26f_loyo_summary.txt,
out/30b_century_region.txt, out/34d_closed_forms.txt, out/31_cross_region.{txt,npz}, out/38_tech_regions.{txt,npy}
Output: paper/figures_draft/fig3_regions_e19.{pdf,png}
"""
import os
import re
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_coar_style as S
import si_tab_f as Fm
import si_tab_g as Gm
from si_tab_common import block, read
plt = S.plt

F = Fm.F
REGS = ["pilot", "se_australia", "mediterranean"]
NAME = {"pilot": "Pilot", "se_australia": "South-east Australia", "mediterranean": "Mediterranean"}
TICK = {"pilot": "Pilot", "se_australia": "South-east\nAustralia", "mediterranean": "Mediter-\nranean"}
COL = {"pilot": S.CAT[0], "se_australia": S.CAT[1], "mediterranean": S.CAT[2]}
MK = {"pilot": "o", "se_australia": "s", "mediterranean": "^"}
RESP = [("process", "-", "Process"), ("space-for-time", "lag", "Space-\nfor-time"), ("detrended", "lag", "De-\ntrended"),
        ("interannual", "lag", "Inter-\nannual"), ("trend-implied", "lag", "Trend-\nimplied")]
CHECKS = []


def check(ok, what):
    CHECKS.append((bool(ok), what))
    print(("PASS " if ok else "FAIL ") + what)


def elasticities():
    """Per K of global warming, as si_tab_f.response(): ratio x the regional elasticity of the lag fits."""
    t26, t26g, t26f = read("26d_m1_summary_region.txt"), read("26g_season_ratio_region.txt"), read("26f_loyo_summary.txt")
    pat = rf"^    (cur|lag)\s+(total|detrended)\s+treg\s+{F} \[{F},{F}\]\s+{F} \[{F},{F}\]\s+{F} \[{F},{F}\]"
    out = {}
    for g in REGS:
        ratio = float(Fm.grab(rf"^{g}\s+season .*?2080s ratio_rg ([0-9.]+)", t26g, "ratio")[0])
        b = Fm.region_block(t26, f"{g}: ", g)
        fire = b[b.index("  fire:"):b.index("  other:")]
        e = {(m.group(1), m.group(2)): [float(x) for x in m.groups()[2:]] for m in re.finditer(pat, fire, re.M)}
        lt, ld = e[("lag", "total")], e[("lag", "detrended")]
        d = dict(ratio=ratio, ia=[ratio * v for v in lt[6:9]], dt=[ratio * v for v in ld[6:9]])
        f = Fm.region_block(t26f, f"\n{g}\n", g)
        lagf = f[f.index("  lag: full record"):f.index("  cur: full record")]
        full = float(Fm.grab(rf"lag: full record {F}", lagf, "loyo full")[0])
        check(abs(full - lt[6]) < 5e-4, f"a {g}: 26f full record {full} = 26d {lt[6]}")
        m = re.search(rf"dropping (\d{{4}}) AND (\d{{4}}) \(([0-9.]+)% of the fire loss\): {F} \[{F}, {F}\]", lagf)
        if m:
            d["drop"] = (m.group(1), m.group(2), [ratio * float(m.group(k)) for k in (4, 5, 6)])
        out[g] = d
    return out


def century():
    """No-floor CoaR95 of 30b by response (column 3 of the 'no floor' rows, as si_tab_f.century())."""
    t30 = read("30b_century_region.txt")
    out = {}
    for g in REGS:
        b = Fm.region_block(t30, f"=\n{g}: ", g)
        for k, conv, _ in RESP:
            c, *v = Fm.grab(rf"^  no floor\s+(-|lag)\s+{k}\s+{F}\s+{F}\s+{F}", b, f"30b {g} {k}")
            check(c == conv, f"b {g} {k}: convention {c}")
            out[(g, k)] = 100 * float(v[2])
    return out


def meff():
    """M_eff of 34d with the shared multiplier ('article sigma') and without it ('sigma = 0'), as si_tab_f.century()."""
    t34 = read("34d_closed_forms.txt")
    out = {}
    for g in REGS:
        i = t34.index(f"\n{g}: ")
        d = t34[i:min([j for j in (t34.find(f"\n{h}: ", i + 1) for h in REGS) if j > i] + [t34.index("\nall checks")])]
        for m in re.finditer(r"^  (process|lag interannual)\s+(article sigma|sigma = 0)\s+Eq\.13.*\n\s+Eq\.15: .*?"
                             r"rho_L ([0-9.]+) .*?M_eff ([0-9.]+) ", d, re.M):
            out[(g, m.group(1).replace("lag ", ""), m.group(2))] = (float(m.group(3)), float(m.group(4)))
    check(len(out) == 12, f"c: 12 M_eff values ({len(out)})")
    return out


def pooling():
    """Equal-weight three-region portfolio: the shared-multiplier case recomputed from 31's stored losses (they are
    those of the shared run) and checked against 31's text, the own-multiplier case from the text."""
    t = read("31_cross_region.txt")
    po = block(t, "Equal-weight three-region portfolio")
    z = np.load(os.path.join(S.OUT, "31_cross_region.npz"))
    out = {}
    for k, conv, _ in RESP:
        p = {m.group(1): [float(x) for x in m.groups()[1:4]] for m in re.finditer(
            rf"^  (?:-|lag)\s+{k}\s+(common xi|independent)\s+pooled {F} vs mean stand-alone {F}: benefit {F}%", po, re.M)}
        L = [z[f"L|{g}|{conv}|{k}"] for g in REGS]
        P = np.mean(L, axis=0)
        sa = np.mean([np.quantile(x, 0.95) for x in L])
        q = np.quantile(P, 0.95)
        red = 100 * (1 - q / sa)
        check(abs(q - p["common xi"][0]) < 5e-4 and abs(sa - p["common xi"][1]) < 5e-4
              and abs(red - p["common xi"][2]) < 0.05, f"d {k}: pooled {q:.4f}, stand-alone {sa:.4f}, {red:.2f}% = 31")
        out[k] = dict(sa=100 * sa, shared=100 * q, red_shared=red, own=100 * p["independent"][0],
                      red_own=p["independent"][2], mean=100 * P.mean(), red_lim=100 * (1 - P.mean() / sa))
    return out


def tech():
    """CoaR95 and CaR95 (% of the contracted cooling / stock) of the rows of Supplementary Table tech."""
    L, _ = Gm.parse()
    pts = []
    for store, _ in Gm.ROWS:
        for reg in REGS + ["all"]:
            for T in (30, 100):
                x = L.get((store, reg, T))
                if x is not None:
                    pts.append(dict(store=store, region=reg, T=T, coar=x[1], car=x[5]))
    combos = {(p["store"], p["region"]) for p in pts}
    check(len(combos) == 42 and len(pts) == 84, f"e: {len(combos)} combinations, {len(pts)} points")
    check(all(p["coar"] < p["car"] for p in pts), "e: CoaR95 < CaR95 at every point")
    return pts


def errpt(ax, x, v, g, fill, ms=3.6):
    c = COL[g]
    ax.errorbar([x], [v[0]], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=MK[g], ms=ms, color=c, mfc=c if fill else "white",
                mec=c, mew=0.8, elinewidth=0.8, capsize=1.5, zorder=3)


def panel_a(ax, el):
    for i, g in enumerate(REGS):
        d = el[g]
        errpt(ax, i - 0.18, d["ia"], g, True)
        errpt(ax, i + 0.07, d["dt"], g, False)
        if "drop" in d:
            y0, y1, v = d["drop"]
            c = COL[g]
            ax.errorbar([i + 0.31], [v[0]], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="x", ms=3.4, color=c, mew=0.9,
                        elinewidth=0.8, capsize=1.5, zorder=3)
    ax.axhline(0, color=S.INK2, lw=0.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels([TICK[g] for g in REGS])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, 2.5)
    ax.set_ylim(-0.4, 4.1)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_ylabel("Elasticity of fire-loss rate\n(per K of global warming)")
    hs = [ax.errorbar([], [], yerr=[[], []], fmt="o", ms=3.4, color=S.INK2, mfc=S.INK2, elinewidth=0.8, capsize=1.5),
          ax.errorbar([], [], yerr=[[], []], fmt="o", ms=3.4, color=S.INK2, mfc="white", mew=0.8, elinewidth=0.8,
                      capsize=1.5),
          ax.errorbar([], [], yerr=[[], []], fmt="x", ms=3.4, color=S.INK2, mew=0.9, elinewidth=0.8, capsize=1.5)]
    y0, y1, _ = el["se_australia"]["drop"]
    ax.legend(hs, ["Interannual (95% interval)", "Detrended", f"Interannual without {y0}–{y1[2:]}"],
              loc="upper left", fontsize=5.4, handlelength=1.2, handletextpad=0.4, labelspacing=0.3,
              borderaxespad=0.1)


def panel_b(ax, cen):
    dx = dict(zip(REGS, (-0.22, 0.0, 0.22)))
    for j, (k, _, _) in enumerate(RESP):
        ax.axvline(j, color=S.GRID, lw=0.4, zorder=0)
        for g in REGS:
            v = cen[(g, k)]
            ax.plot([j + dx[g]], [v], ls="none", marker=MK[g], ms=3.6, color=COL[g], mec="white", mew=0.3, zorder=3)
    for g in REGS:
        ax.plot([], [], ls="none", marker=MK[g], ms=3.6, color=COL[g], mec="white", mew=0.3, label=NAME[g])
    ax.set_xticks(range(len(RESP)))
    ax.set_xticklabels([lab for _, _, lab in RESP], fontsize=5.8)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(RESP) - 0.5)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("CoaR$_{0.95}$ (% of contracted cooling)")
    ax.legend(loc="upper left", ncol=3, fontsize=5.4, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)


def panel_c(ax, me):
    dx = dict(zip(REGS, (-0.22, 0.0, 0.22)))
    for j, r in enumerate(("process", "interannual")):
        for g in REGS:
            a, b = me[(g, r, "article sigma")][1], me[(g, r, "sigma = 0")][1]
            x = j + dx[g]
            ax.plot([x, x], [a, b], color=COL[g], lw=0.7, zorder=2)
            ax.plot([x], [b], ls="none", marker=MK[g], ms=3.4, color=COL[g], mfc="white", mew=0.8, zorder=3)
            ax.plot([x], [a], ls="none", marker=MK[g], ms=3.6, color=COL[g], mec="white", mew=0.3, zorder=4)
    ax.plot([], [], ls="none", marker="o", ms=3.4, color=S.INK2, label="Shared climate multiplier")
    ax.plot([], [], ls="none", marker="o", ms=3.4, color=S.INK2, mfc="white", mew=0.8, label="Without it")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Process", "Interannual"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 24.5)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_ylabel("Effective number of\nindependent cells")
    ax.legend(loc="upper left", fontsize=5.4, handletextpad=0.2, labelspacing=0.3, borderaxespad=0.1)


def panel_d(ax, po):
    w = 0.24
    ser = [("red_shared", "Shared multiplier", dict(color=S.GREYS[0])),
           ("red_own", "One multiplier per region", dict(color=S.GREYS[2])),
           ("red_lim", "Limit: pooled CoaR at the expected loss", dict(color="white", edgecolor=S.GREYS[1], lw=0.6,
                                                                 hatch="//////"))]
    for s, (key, name, st) in enumerate(ser):
        xs = np.arange(len(RESP)) + (s - 1) * (w + 0.03)
        vs = [po[k][key] for k, _, _ in RESP]
        ax.bar(xs, vs, w, label=name, zorder=3, **st)
    ax.set_xticks(range(len(RESP)))
    ax.set_xticklabels([l for _, _, l in RESP], fontsize=5.8)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(RESP) - 0.5)
    ax.set_ylim(0, 52)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_ylabel("Reduction of CoaR$_{0.95}$ by pooling\nthe three regions (%)")
    ax.legend(loc="upper right", fontsize=5.4, handlelength=1.6, labelspacing=0.3, borderaxespad=0.1)


def panel_e(ax, pts):
    ax.plot([0, 100], [0, 100], color=S.INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.text(50, 54, "equality", rotation=45, rotation_mode="anchor", ha="center", va="bottom", fontsize=5.4,
            color=S.INK2, transform_rotates_text=True)
    for p in pts:
        g = p["region"]
        c, mk = (S.GREYS[1], "D") if g == "all" else (COL[g], MK[g])
        fill = p["T"] == 100
        ax.plot([p["car"]], [p["coar"]], ls="none", marker=mk, ms=3.0 if mk != "D" else 2.6, color=c,
                mfc=c if fill else "white", mec=c, mew=0.7, zorder=3 if fill else 2, alpha=0.9)
    ax.plot([], [], ls="none", marker="o", ms=3.0, color=S.INK2, label="100 years")
    ax.plot([], [], ls="none", marker="o", ms=3.0, color=S.INK2, mfc="white", mew=0.7, label="30 years")
    ax.plot([], [], ls="none", marker="D", ms=2.6, color=S.GREYS[1], label="No regional input")
    n = len({(p["store"], p["region"]) for p in pts})
    ax.text(0.97, 0.03, f"{n} combinations, all\nbelow equality at both\nhorizons", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.4, color=S.INK2)
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 102)
    ax.set_xticks(range(0, 101, 25))
    ax.set_yticks(range(0, 101, 25))
    ax.set_aspect("equal")
    ax.set_xlabel("CaR$_{0.95}$ (% of contracted stock)")
    ax.set_ylabel("CoaR$_{0.95}$ (% of contracted cooling)")
    ax.legend(loc="upper left", fontsize=5.4, handletextpad=0.2, labelspacing=0.3, borderaxespad=0.1)


def main():
    el, cen, me, po, pts = elasticities(), century(), meff(), pooling(), tech()
    for g in REGS:
        print(g, "ratio", round(el[g]["ratio"], 4), "interannual", [round(v, 2) for v in el[g]["ia"]],
              "detrended", [round(v, 2) for v in el[g]["dt"]], "drop", el[g].get("drop"))
    print("century", {k: round(v, 1) for k, v in cen.items()})
    print("M_eff", me)
    print("pooling", {k: {a: round(b, 2) for a, b in v.items()} for k, v in po.items()})
    print("CoaR/CaR range", round(min(p["coar"] / p["car"] for p in pts), 3), round(max(p["coar"] / p["car"] for p in pts), 3))
    fig = plt.figure(figsize=(S.W2, 130 * S.MM))
    top = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.45, 0.8), wspace=0.42, left=0.075, right=0.995, top=0.96,
                           bottom=0.645)
    ax = fig.add_subplot(top[0])
    panel_a(ax, el)
    S.label(ax, "a", x=-0.33, y=1.0)
    ax = fig.add_subplot(top[1])
    panel_b(ax, cen)
    S.label(ax, "b", x=-0.2, y=1.0)
    ax = fig.add_subplot(top[2])
    panel_c(ax, me)
    S.label(ax, "c", x=-0.4, y=1.0)
    bot = fig.add_gridspec(1, 2, width_ratios=(1.25, 1.0), wspace=0.28, left=0.075, right=0.97, top=0.5,
                           bottom=0.07)
    ax = fig.add_subplot(bot[0])
    panel_d(ax, po)
    S.label(ax, "d", x=-0.16, y=1.0)
    ax = fig.add_subplot(bot[1])
    panel_e(ax, pts)
    S.label(ax, "e", x=-0.3, y=1.0)
    bad = [w for ok, w in CHECKS if not ok]
    print("checks:", "PASS" if not bad else f"FAIL {bad}")
    S.save(fig, "fig3_regions_e19")


if __name__ == "__main__":
    main()
