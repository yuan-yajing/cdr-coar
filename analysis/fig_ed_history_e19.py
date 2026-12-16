"""Extended Data figure of the disturbance history without the value labels that the axes already show. Runs fig_ed2_history_lag.py unchanged through fig_axisnum_e19.run, which removes the label of the multiplier at a 1% loss and its dot (b).
Output: paper/figures_draft/fig_ed_history_e19.{pdf,png}
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_axisnum_e19 as AX

if __name__ == "__main__":
    AX.run("fig_ed2_history_lag", "fig_ed_history_e19", extra=(r"^×",), drop_points=True)
