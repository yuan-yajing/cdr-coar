"""Figure 1 without the value labels that the axes already show. Runs fig1_units.py unchanged through fig_axisnum_e19.run, which removes the loss labels at 10, 50 and 90 years with their dots (a), the two CaR labels (b) and the ratio labels (c).
Output: paper/figures_draft/fig1_units_e19.{pdf,png}
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_axisnum_e19 as AX

if __name__ == "__main__":
    AX.run("fig1_units", "fig1_units_e19", extra=(r"^registry ",), drop_points=(0,))
