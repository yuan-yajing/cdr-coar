"""Remove from a finished figure the value labels that repeat what the axes already show, for the _e19 figure scripts. Used two ways:
  strip(fig, ...)            called by an _e19 script just before S.save
  run(module, name, ...)     wrapper for an unchanged original script: patches fig_coar_style.save so that the
                             original main() draws as before, then strips the figure and saves it as <name>
Rules (every removal and every kept number is printed, so each figure can be checked against them):
  - text whose whole content is a number (sign, decimals, thousands separator, % allowed) or a range of numbers;
  - text matching one of the figure's `extra` patterns (labels such as "registry 1.17" or "flat 0.49");
  - kept: texts in `keep` (values the axis cannot show, e.g. 0.0004 on an axis from 0 to 1);
  - legend entries lose a trailing number in brackets ("Process models (0.09)" -> "Process models");
  - with paren=True, a number in brackets inside a text is removed ("regulated (0.2%)" -> "regulated");
  - with drop_points=True (or a tuple of axes indices, to limit it to those panels), a one-point line at the anchor
    of a removed annotation goes too (the dot that only carried the label).
Counts that no axis shows (years covered, share of cells, number of combinations) are not value labels and stay.
"""
import importlib
import re

import fig_coar_style as S

NUM = re.compile(r"^[+\-−±]?\s*[0-9][0-9.,]*\s*%?$")
RANGE = re.compile(r"^[0-9][0-9.]*\s*[–-]\s*[0-9][0-9.]*\s*%?$")
LEG = re.compile(r"\s*\(\s*[+\-−]?[0-9][0-9.]*\s*%?\s*\)$")
PAREN = re.compile(r"\s*\(\s*[+\-−]?[0-9][0-9.]*\s*%?\s*\)")


def strip(fig, extra=(), keep=(), paren=False, drop_points=False):
    removed, kept = [], []
    for i, ax in enumerate(fig.axes):
        drop = drop_points is True or (isinstance(drop_points, tuple) and i in drop_points)
        for t in list(ax.texts):
            s = t.get_text().strip()
            if s in keep:
                kept.append(s)
                continue
            if NUM.match(s) or RANGE.match(s) or any(re.search(p, s) for p in extra):
                if drop and hasattr(t, "xy"):
                    x0, y0 = t.xy
                    for ln in list(ax.lines):
                        xd, yd = ln.get_xdata(), ln.get_ydata()
                        if len(xd) == 1 and abs(float(xd[0]) - x0) < 1e-9 and abs(float(yd[0]) - y0) < 1e-9:
                            ln.remove()
                            removed.append(f"[point at {x0:g}, {y0:g}]")
                t.remove()
                removed.append(s.replace("\n", " | "))
            elif paren and PAREN.search(s):
                new = PAREN.sub("", s)
                t.set_text(new)
                removed.append(f"{s!r} -> {new!r}")
            elif re.search(r"[0-9]", s):
                kept.append(s.replace("\n", " | "))
        lg = ax.get_legend()
        if lg is not None:
            for lt in lg.get_texts():
                s = lt.get_text()
                if LEG.search(s):
                    lt.set_text(LEG.sub("", s))
                    removed.append(f"legend {s!r} -> {lt.get_text()!r}")
    print("removed:", removed)
    print("kept (contain digits):", kept)
    return removed


def run(module, name, **kw):
    orig = S.save

    def save(fig, _name, raster=False, folder=None):
        strip(fig, **kw)
        orig(fig, name, raster=raster, folder=folder)
    S.save = save
    try:
        importlib.import_module(module).main()
    finally:
        S.save = orig
