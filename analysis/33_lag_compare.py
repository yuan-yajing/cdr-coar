"""33 - Compare the lag trial of the article's fire chain (33_lag_chain.py, 33_lag_coupling.ps1) with the
article's cur outputs, line by line.

The lag runs are the original scripts run unchanged on lag inputs, so their outputs have the same layout as the
cur outputs. Lines are aligned on their text with the numbers masked (difflib), and every aligned pair whose numbers
differ is printed as cur / lag. Lines present in only one file (e.g. a G_MAX warning) are printed as such.
Checks (they can fail): wherever the fire sensitivity does not enter, lag must equal cur exactly --
  (a) 07 and 07 evidence: the exogenous portfolios (u_cost, u_f0.5, u_f0.15) and budgets of the npz,
  (b) 07 and 07 evidence: the 'process k1 S100' coupling row (raising G_MAX must not change it),
  (c) 11 evidence and 10: the 'process (article)' rows.
Usage: python -I 33_lag_compare.py
Output: out/33_lag_compare.txt
"""
import difflib
import os
import re
import numpy as np

OUT = r"D:\download\CoaR\out"
PAIRS = [("03_coupled_simulator_obsA.txt", "03_coupled_simulator_obsA_lag.txt"),
         ("03_coupled_simulator_obsB.txt", "03_coupled_simulator_obsB_lag.txt"),
         ("03_coupled_simulator_obsC.txt", "03_coupled_simulator_obsC_lag.txt"),
         ("07_portfolio.txt", "07_portfolio_lag.txt"),
         ("07_portfolio_evidence.txt", "07_portfolio_evidence_lag.txt"),
         ("07b_convexity.txt", "07b_convexity_lag.txt"),
         ("10_saturating.txt", "10_saturating_lag.txt"),
         ("11_portfolio_warming_evidence.txt", "11_portfolio_warming_evidence_lag.txt"),
         ("11_portfolio_warming.txt", "11_portfolio_warming_lag.txt")]
NUM = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]?\d+)?")
SAME_ROWS = {"07_portfolio.txt": ("process k1 S100",), "07_portfolio_evidence.txt": ("process k1 S100",),
             "10_saturating.txt": ("process (article)",), "11_portfolio_warming_evidence.txt": ("process (article)",),
             "11_portfolio_warming.txt": ("process (article)",)}


def read(name):
    p = os.path.join(OUT, name)
    return open(p, encoding="utf-8").read().splitlines() if os.path.exists(p) else None


def skel(s):
    # whitespace collapsed: a number that gains a digit (+9.94 -> +12.93) shifts the column padding
    return re.sub(r"\s+", " ", NUM.sub("#", s)).strip()


def nums(s):
    return [float(x.replace(",", "")) for x in NUM.findall(s)]


def compare(a_name, b_name, L, fails):
    a, b = read(a_name), read(b_name)
    L += ["", "=" * 110, f"{a_name}  vs  {b_name}"]
    if b is None:
        L.append("  lag output missing")
        fails.append(f"{b_name} missing")
        return
    sa, sb = [skel(x) for x in a], [skel(x) for x in b]
    n = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
        if op == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                if a[i].startswith("run time") or nums(a[i]) == nums(b[j]):
                    continue
                L += [f"  cur | {a[i]}", f"  lag | {b[j]}"]
                n += 1
        else:
            L += [f"  cur only | {x}" for x in a[i1:i2]] + [f"  lag only | {x}" for x in b[j1:j2]]
            n += 1
    if n == 0:
        L.append("  identical numbers")
    for row in SAME_ROWS.get(a_name, ()):
        ra = [x for x in a if x.strip().startswith(row)]
        rb = [x for x in b if x.strip().startswith(row)]
        ok = len(ra) == len(rb) > 0 and all(nums(x) == nums(y) for x, y in zip(ra, rb))
        L.append(f"  check: '{row}' rows identical in cur and lag: {'PASS' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"{a_name} {row}")


def check_npz(L, fails):
    for a, b in (("07_portfolio.npz", "07_portfolio_lag.npz"), ("07_portfolio_evidence.npz", "07_portfolio_evidence_lag.npz")):
        if not os.path.exists(os.path.join(OUT, b)):
            continue
        za, zb = np.load(os.path.join(OUT, a)), np.load(os.path.join(OUT, b))
        keys = [k for k in za.files if k.startswith(("u_cost", "u_f", "Cb_"))]
        bad = [k for k in keys if k not in zb.files or not np.array_equal(za[k], zb[k])]
        L.append(f"check: {b} exogenous portfolios and budgets ({', '.join(keys)}) equal {a}'s: "
                 + ("PASS" if not bad else "FAIL " + ", ".join(bad)))
        if bad:
            fails.append(b)


def main():
    L = [__doc__.split("\n")[0], ""]
    fails = []
    check_npz(L, fails)
    for a, b in PAIRS:
        compare(a, b, L, fails)
    L += ["", "checks: " + ("PASS" if not fails else "FAIL: " + "; ".join(fails))]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "33_lag_compare.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
