"""Generator of the holdout part of Supplementary Table stab:regions: the 2023-2025 post hoc holdout of
south-east Australia and the Mediterranean (43b_holdout_<region>, scored on 43a's GFC 2025 v1.13 record).
regions() is si_tab_f.regions() with this part appended before the end of the float; si_tab_f is not changed.
Called by tools_make_si_tables_lag.py, which replaces read() by its logged and guarded version. No number is typed by
hand.
"""
import re

import si_tab_f as Fm
from si_tab_common import block, num, read, table

VERS = (("lognormal", "Lognormal"), ("m1 lag", "Replay"), ("common lag", "Shifted climate"), ("trend lag", "Trend"))
F = r"([+\-]?[0-9.]+)"
HOLD = (2023, 2024, 2025)


def holdout():
    body = []
    for g, lab in Fm.REG[1:]:
        t = read(f"43b_holdout_{g}.txt")
        if t.rstrip().split("\n")[-2] != "checks: PASS":
            raise RuntimeError(f"43b {g}: checks did not pass")
        obs = Fm.grab(r"holdout 2023-2025 ([0-9.]+), ([0-9.]+), ([0-9.]+)$", t, f"43b {g} losses")
        line = Fm.grab(r"^  95% buffers in the holdout years \(% of canopy\): (.+)$", t, f"43b {g} buffers")[0]
        segs = line.split("; ")
        if [int(s[:4]) for s in segs] != list(HOLD):
            raise RuntimeError(f"43b {g}: buffer years")
        buf = [dict((m.group(1), m.group(2)) for m in re.finditer(r"([a-z0-9. ]+?) ([0-9.]+)(?:, |$)", s[5:]))
               for s in segs]
        hb = block(t, "post hoc holdout 2023-2025; skill", "all 15 years")
        body.append([lab, "Observed loss"] + list(obs) + ["", ""])
        for v, vl in VERS:
            c, n, qs, sk = Fm.grab(rf"^  {v}\s+(\d+)/(\d+)\s+{F}\s+{F}\s", hb, f"43b {g} {v}")
            if n != "3":
                raise RuntimeError(f"43b {g} {v}: {n} years")
            body.append(["", vl] + [buf[k][v] for k in range(3)] + [f"{c}/{n}", num(sk, 2, True)])
    return table("regholdout", "Post hoc holdout, 2023--2025.", "Annual loss of the same portfolio in the three "
                 "years after the fits (\\% of the canopy; Global Forest Change 2025 v1.13 at the same cells, whose "
                 "values for 2001--2022 equal the record of the fits), the ex ante 95\\% buffers of the versions "
                 "above from the fits through 2022, the years covered and the skill of the quantile score against "
                 "the lognormal reference. The years were scored after the analysis.", "llrrrrr",
                 [["Region", "Version", "2023", "2024", "2025", "Cover", "Skill"]], body, size="\\scriptsize")


def regions():
    s = Fm.regions()
    t = holdout()
    end = "\\end{table}\n"
    if not s.endswith(end) or s.count(end) != 1:
        raise RuntimeError("si_tab_f.regions(): unexpected end of the float")
    part = ("\\par\\medskip" + f"\\parbox{{0.95\\textwidth}}{{\\footnotesize\\textbf{{{t.title}}} {t.text}}}"
            + "\\par\\smallskip")
    return s[:-len(end)] + part + "\n" + t.inner + "\n" + end
