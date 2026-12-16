"""Figure 4 without the value labels that the axes already show. Runs fig4_coupling_lag.py unchanged through fig_axisnum_e19.run, which removes the change labels (a), the +5% label of the reference line (a), the kappa = 100 values (b) and the ratio labels of the inset (d).
Output: paper/figures_draft/fig4_coupling_e19.{pdf,png}
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_axisnum_e19 as AX

if __name__ == "__main__":
    AX.run("fig4_coupling_lag", "fig4_coupling_e19", extra=(r"= 100:",))
