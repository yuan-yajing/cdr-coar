"""Extended Data figure of the fuel ceilings without the value labels that the axes already show. Runs fig_ed3_saturation_lag.py unchanged through fig_axisnum_e19.run, which removes the 2080s medians (b) and the bar values (c).
Output: paper/figures_draft/fig_ed_saturation_e19.{pdf,png}
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_axisnum_e19 as AX

if __name__ == "__main__":
    AX.run("fig_ed3_saturation_lag", "fig_ed_saturation_e19")
