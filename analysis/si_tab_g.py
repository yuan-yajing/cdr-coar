"""Generators of Supplementary Tables stab:tech and stab:buffer (plan deliverable D4), called by
tools_make_si_tables_lag.py, which replaces read() by its logged and guarded version. No number is typed by hand.
  tech    stand-alone losses of the four technologies in the three regions at 100 and 30 years, cooling and mass
  buffer  the technology-agnostic buffer schedule at 100 years: Phi* = CoaR at alpha = 1 - c_b/c_u, its carbon
          equivalent Phi* b_T, and the mass-unit buffer at the same alpha in the same unit
Source: out/38_tech_regions.txt, which must end its checks with 'all checks PASS', and the full-precision
values of the same run in out/38_tech_regions.npy, checked against the rounded text.
"""
import os
import re

import numpy as np

from si_tab_common import OUT, merge, read, table

REG = ("pilot", "se_australia", "mediterranean")
RATIOS = ("10/185", "0.10", "30/185")
# (store in 38's output, label in the table); 38 writes 'all' as the region of stores without a regional input
ROWS = [("afforestation, process", "Afforestation, process"),
        ("afforestation, lag interannual", "Afforestation, interannual"),
        ("afforestation, process, LANDFIRE floor", "\\quad process, LANDFIRE floor"),
        ("afforestation, lag interannual, LANDFIRE floor", "\\quad interannual, LANDFIRE floor"),
        ("soil carbon, S1", "Soil carbon, exit 1\\%/yr"),
        ("soil carbon, S2", "Soil carbon, exit 1\\% then 12\\%/yr"),
        ("geological, offshore WR", "Geological, offshore WR"),
        ("geological, onshore WR", "Geological, onshore WR"),
        ("geological, onshore PR", "Geological, onshore PR"),
        ("biochar, Q10 = 1.0", "Biochar, $Q_{10} = 1$"),
        ("biochar, Q10 = 1.5", "Biochar, $Q_{10} = 1.5$"),
        ("biochar, Q10 = 2.0", "Biochar, $Q_{10} = 2$"),
        ("sawnwood, HL 35 yr", "Sawnwood, half-life 35 yr"),
        ("sawnwood, HL 35 yr, loss 0.5%/yr", "\\quad with early loss 0.5\\%/yr"),
        ("wood panels, HL 25 yr", "Wood panels, half-life 25 yr"),
        ("wood panels, HL 25 yr, loss 0.5%/yr", "\\quad with early loss 0.5\\%/yr"),
        ("BECCS, 1 cell, feedstock process", "BECCS, 1 cell, process"),
        ("BECCS, 1 cell, feedstock lag interannual", "BECCS, 1 cell, interannual"),
        ("BECCS, 20 cells, feedstock process", "BECCS, 20 cells, process"),
        ("BECCS, 20 cells, feedstock lag interannual", "BECCS, 20 cells, interannual")]
MID_AFTER = {3, 5, 8, 11, 15}                     # a midrule after these rows (technology groups)
HEAD_R = ["P", "AU", "Med"]


def val(s):
    return None if s == "n/a" else float(s)


def parse():
    t = read("38_tech_regions.txt")
    if not re.search(r"^all checks PASS \(\d+\)$", t, re.M):
        raise RuntimeError("38_tech_regions: checks did not all pass")
    left = re.compile(r"^  (.+?)\s+(pilot|se_australia|mediterranean|all)\s+(\d+)$")
    loss, sched = {}, {}
    i = t.index("Losses in % of the contracted cooling")
    for line in t[i:t.index("Buffer schedule, T = 30")].splitlines()[2:]:
        if " | " not in line:
            continue
        a = line.split(" | ")
        m = left.match(a[0])
        if m is None:
            raise RuntimeError(f"38 loss row: {line}")
        x = [val(v) for v in " ".join(a[1:]).split()]
        loss[(m.group(1), m.group(2), int(m.group(3)))] = x      # Ec CoaR se CoES Em CaR CVaR ratio
    j = t.index("Buffer schedule, T = 100")
    for line in t[j:t.index("Afforestation: share of cells")].splitlines()[2:]:
        if " | " not in line:
            continue
        a = line.split(" | ")
        m = re.match(r"^  (.+?)\s+(pilot|se_australia|mediterranean|all)\s+([0-9.]+)$", a[0])
        if m is None:
            raise RuntimeError(f"38 schedule row: {line}")
        sched[(m.group(1), m.group(2))] = [float(m.group(3))] + [val(v) for v in " ".join(a[1:]).split()]
    return full(loss, sched)


def full(loss, sched):
    """The same quantities at full precision from 38_tech_regions.npy (written by the same run), each checked against
    the rounded number of the text output, so that values below 1% are not shown as 0.0 or 0.1."""
    rows = np.load(os.path.join(OUT, "38_tech_regions.npy"), allow_pickle=True)
    L, S = {}, {}
    for r in rows:
        key = (r["store"], r["region"], r["T"])
        if key not in loss:
            raise RuntimeError(f"38: {key} in the .npy but not in the .txt")
        ra = r["CoaR"] / r["CaR"] if np.isfinite(r["CaR"]) and r["CaR"] > 0 else np.nan
        x = [100 * r[k] for k in ("Ec", "CoaR", "se_CoaR", "CoES", "Em", "CaR", "CVaRm")] + [ra]
        for v, t, nd in zip(x, loss[key], (1,) * 7 + (2,)):
            if (t is None) != (not np.isfinite(v)) or (t is not None and abs(v - t) > 0.5 * 10 ** -nd + 1e-9):
                raise RuntimeError(f"38: {key} .npy {v} vs .txt {t}")
        L[key] = [None if not np.isfinite(v) else v for v in x]
        if r["T"] == 100:
            y = [r["b"]] + [100 * r[f"phi|{k}"] for k in RATIOS] + [r[f"carbon|{k}"] for k in RATIOS] \
                + [r[f"mass|{k}"] for k in RATIOS]
            for v, t, nd in zip(y, sched[(r["store"], r["region"])], (3,) + (1,) * 3 + (3,) * 6):
                if abs(v - t) > 0.5 * 10 ** -nd + 1e-9:
                    raise RuntimeError(f"38 schedule: {key} .npy {v} vs .txt {t}")
            S[(r["store"], r["region"])] = y
    if len(L) != len(loss) or len(S) != len(sched):
        raise RuntimeError("38: .npy and .txt rows differ")
    return L, S


def f1(x):
    """Percent with one decimal; two significant digits below 1 (offshore storage would read 0.0)."""
    return "n/a" if x is None else f"{x:#.2g}" if 0 < x < 1 else f"{x:.1f}"


def cells(get, store, nd=f1):
    """Three cells (pilot, AU, Med) for one quantity; one spanning cell for a store without regional input and
    dashes for the pilot-only LANDFIRE-floor rows (no LANDFIRE outside the US)."""
    if get(store, "all") is not None:
        return [f"\\multicolumn{{3}}{{c}}{{{nd(get(store, 'all'))} (all)}}"]
    v = [get(store, r) for r in REG]
    if "LANDFIRE" in store:
        assert v[0] is not None and v[1] is None and v[2] is None, store
        return [nd(v[0]), "--", "--"]
    if any(x is None for x in v):
        raise RuntimeError(f"38: {store} missing in a region")
    return [nd(x) for x in v]


def body(rowf):
    out = []
    for k, (store, lab) in enumerate(ROWS):
        out.append([lab] + rowf(store))
        if k in MID_AFTER:
            out.append("MID")
    return out


def losses(T):
    loss, _ = parse()
    col = {"CoaR": 1, "CoES": 3, "CaR": 5, "CVaR": 6}

    def get(store, region, c):
        x = loss.get((store, region, T))
        return None if x is None else ("na" if x[col[c]] is None else x[col[c]])

    def rowf(store):
        r = []
        for c in ("CoaR", "CoES", "CaR", "CVaR"):
            g = lambda s, reg: get(s, reg, c)
            r += cells(g, store, lambda x: "n/a" if x == "na" else f1(x))
        return r
    head = [["", "\\multicolumn{3}{c}{$\\CoaR_{0.95}$}", "\\multicolumn{3}{c}{$\\CoES_{0.95}$}",
             "\\multicolumn{3}{c}{$\\CaR_{0.95}$}", "\\multicolumn{3}{c}{$\\mathrm{CVaR}_{0.95}$}"],
            ["Store"] + HEAD_R * 4]
    rules = ["\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}"]
    return table(f"tech{T}", f"{T} years.", "Cooling (\\% of the contracted cooling) and mass (\\% of the contracted "
                 "stock at the horizon).", "l" + "rrr" * 4, head, body(rowf), size="\\scriptsize", rules=rules)


def schedule():
    _, sched = parse()
    get = lambda i: (lambda s, reg: None if (s, reg) not in sched else sched[(s, reg)][i])

    def bT(store):
        b = {round(v[0], 3) for (s, _), v in sched.items() if s == store}
        if len(b) != 1:
            raise RuntimeError(f"38: b_T of {store} differs between regions: {b}")
        return f"{b.pop():.3f}"

    def rowc(store):
        r = [bT(store)]
        for i in (1, 2, 3):
            r += cells(get(i), store)
        return r

    def rowm(store):
        f3 = lambda x: f"{x:#.2g}" if 0 < x < 0.01 else f"{x:.3f}"
        return cells(get(5), store, f3) + cells(get(8), store, f3)
    head_c = [["", "", "\\multicolumn{3}{c}{$c_b/c_u = 10/185$}", "\\multicolumn{3}{c}{$c_b/c_u = 0.10$}",
               "\\multicolumn{3}{c}{$c_b/c_u = 30/185$}"], ["Store", "$b_T$"] + HEAD_R * 3]
    rules_c = ["\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}"]
    c = table("bufcool", "Buffer in cooling.", "$\\Phi^* = \\CoaR_\\alpha$ at $\\alpha = 1 - c_b/c_u$, \\% of the "
              "contracted cooling, and $b_T$, the contracted cooling per tonne credited in units of the cooling of a "
              "tonne held from the start to the horizon.", "lr" + "rrr" * 3, head_c, body(rowc), size="\\scriptsize",
              rules=rules_c)
    head_m = [["", "\\multicolumn{3}{c}{Carbon, $b_T \\Phi^*$}", "\\multicolumn{3}{c}{Mass unit}"],
              ["Store"] + HEAD_R * 2]
    rules_m = ["\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}"]
    m = table("bufmass", "Buffer in carbon, $c_b/c_u = 0.10$.", "Tonnes per tonne credited. The carbon buffer $b_T \\Phi^*$, the tonnes held "
              "without reversal whose cooling equals the cooling buffer, against the mass-unit buffer at the same "
              "confidence, $\\CaR_\\alpha$ times the contracted stock at the horizon per tonne credited "
              "(below the tonnes credited for the decaying contracts of biochar and wood products).", "l" + "rrr" * 2, head_m,
              body(rowm), size="\\scriptsize", rules=rules_m)
    return c, m


def tech():
    return merge("tech", "Four technologies in three regions.",
                 "Stand-alone losses of each store deployed uniformly over the forest cells of the pilot (P), "
                 "south-east Australia (AU) and the Mediterranean (Med): 95\\% quantiles (CoaR, CaR) and expected "
                 "shortfalls (CoES, CVaR), 4,000 realizations (5,000 for biochar, wood products and BECCS). "
                 "Afforestation: century engine of Supplementary Note~\\ref{snote:regions} with the process and the "
                 "interannual fire response, Cox base rates without the LANDFIRE floor in every region, and the "
                 "pilot also with the floor of the article; mass is the share of cells reversed by the horizon. "
                 "Soil carbon: the maintained store of the Methods with each region's drought multipliers and "
                 "practice exit of 1\\%/yr, or 1\\%/yr during a 20-year contract and 12\\%/yr after it (the US "
                 "census rate, applied unchanged to the two other regions). Geological storage: Storage Security "
                 "Calculator, offshore and onshore well regulated (WR) and onshore poorly regulated (PR); it has no "
                 "regional input (all). Biochar: two-pool decay with the residence times drawn and mineralization "
                 "raised by $Q_{10}^{\\Delta T/10}$ with each region's annual-mean warming. Wood products: IPCC "
                 "Tier 1 half-lives drawn with a coefficient of variation of 0.2, with or without an early loss of "
                 "the pool; no regional input. BECCS: offshore storage fed by a plantation of 1 or 20 cells of the "
                 "region's afforestation reversal paths. n/a: contract below 1\\% of its peak at the horizon. Values below 1 are "
                 "given to two significant digits.",
                 [(None, losses(100)), (None, losses(30))])


def buffer():
    c, m = schedule()
    return merge("buffer", "Buffer schedule at 100 years.",
                 "The same rule for every store and region (Proposition~\\ref{prop:buffer}): the buffer that minimizes the holding "
                 "cost $c_b$ plus the penalty $c_u$ for uncovered loss is $\\Phi^* = \\CoaR_\\alpha$ with "
                 "$\\alpha = 1 - c_b/c_u$; stores and realizations as in Supplementary Table~\\ref{stab:tech}.",
                 [(None, c), (None, m)])
