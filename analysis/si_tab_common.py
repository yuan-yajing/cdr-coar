"""Shared helpers for the Supplementary Tables (tools_make_si_tables.py): read the analysis outputs in out/ and
format LaTeX tables (booktabs, caption above, label stab:<key>)."""
import os
import re

ROOT = "D:/download/CoaR"
OUT = os.path.join(ROOT, "out")


def read(name):
    return open(os.path.join(OUT, name), encoding="utf-8").read()


def block(text, start, end=None):
    """Text between the first occurrence of start and the next occurrence of end (or the end of the text)."""
    i = text.index(start) + len(start)
    j = text.index(end, i) if end else len(text)
    return text[i:j]


def lines_matching(text, pattern):
    return [m for m in re.finditer(pattern, text, re.M)]


def num(x, nd=2, sign=False):
    """Number in LaTeX with a true minus; sign=True writes + for positive values."""
    x = float(x)
    s = f"{abs(x):.{nd}f}"
    if x < 0 and float(s) != 0:
        return f"$-${s}"
    return f"$+${s}" if sign and float(s) != 0 else s


def ci(lo, hi, nd=2):
    return f"[{num(lo, nd)}, {num(hi, nd)}]"


def tex(s):
    """Escape plain text for LaTeX (only the characters that occur in the outputs)."""
    return s.replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")


class Tab(str):
    """A generated table float; keeps its parts so that merge() can put several tables into one float."""


def table(key, title, text, colspec, head, body, notes=None, size="\\small", rules=()):
    """head: list of header rows (lists of cells); body: list of rows (lists of cells) or the string 'MID' for a
    midrule; rules: extra \\cmidrule lines after the first header row. Header rows are shaded (tabhead) and the
    body rows alternate (tabodd/white), the colours defined in SI.tex."""
    inner = ["\\begingroup" + size, "\\rowcolors{2}{tabodd}{white}", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"]
    for k, h in enumerate(head):
        inner.append("\\rowcolor{tabhead}" + " & ".join(h) + " \\\\")
        if k == 0:
            inner.extend(rules)
    inner.append("\\midrule")
    for r in body:
        inner.append("\\midrule" if r == "MID" else " & ".join(r) + " \\\\")
    inner += ["\\bottomrule", "\\end{tabular}"]
    if notes:
        inner.append(f"\\par\\smallskip\\parbox{{0.95\\textwidth}}{{\\footnotesize {notes}}}")
    inner.append("\\endgroup")
    inner = "\n".join(inner)
    s = Tab("\n".join(["\\begin{table}[!htbp]", "\\centering", f"\\caption{{\\textbf{{{title}}} {text}}}",
                       f"\\label{{stab:{key}}}", inner, "\\end{table}"]) + "\n")
    s.key, s.title, s.text, s.inner = key, title, text, inner
    return s


def merge(key, title, text, parts):
    """One float for several related tables: the caption (title, text) above, then for each part a bold subtitle
    with its own description, its tabular and its notes. parts: list of (subtitle or None, Tab)."""
    out = ["\\begin{table}[!htbp]", "\\centering", f"\\caption{{\\textbf{{{title}}} {text}}}", f"\\label{{stab:{key}}}"]
    for k, (sub, t) in enumerate(parts):
        out.append(("\\par\\medskip" if k else "\\par\\smallskip")
                   + f"\\parbox{{0.95\\textwidth}}{{\\footnotesize\\textbf{{{sub or t.title}}} {t.text}}}"
                   + "\\par\\smallskip")
        out.append(t.inner)
    out.append("\\end{table}")
    return "\n".join(out) + "\n"
