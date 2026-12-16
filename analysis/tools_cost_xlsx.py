"""Inspect the Busch et al. (2024) MAC-curve workbook.

The question is whether a per-region marginal abatement cost curve for reforestation exists in a
form the portfolio optimiser can read: a cost-quantity pair per spatial unit, not a single global number.
This prints the workbook's structure and, for the MAC sheet, the unit column and a per-unit summary.

The workbook is untrusted downloaded data. Run from the analysis directory with the path as an argument
(needs openpyxl from user site-packages, so -E -P rather than -I):

    python -E -P tools_cost_xlsx.py D:\\download\\CoaR\\refs\\cost_data\\11_MAC_curves_consolidated.xlsx
"""
import sys

import openpyxl

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
path = sys.argv[1]
wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
print(f"{len(wb.sheetnames)} sheets: {wb.sheetnames}\n")

for name in wb.sheetnames:
    ws = wb[name]
    rows = ws.iter_rows(values_only=True)
    head = []
    for i, r in enumerate(rows):
        head.append(r)
        if i >= 6:
            break
    ncol = max((len([c for c in r if c is not None]) for r in head), default=0)
    print(f"--- {name}  (max_row={ws.max_row}, max_col={ws.max_column}, non-empty cols in head={ncol})")
    for r in head:
        cells = ["" if c is None else (f"{c:.6g}" if isinstance(c, float) else str(c)) for c in r]
        line = " | ".join(cells[:14]).rstrip(" |")
        print("   ", line[:260])
    print()
