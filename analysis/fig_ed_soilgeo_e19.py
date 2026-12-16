"""Extended Data figure of the soil and geological evidence without the value labels that the axes already show. Runs fig_ed4_soilgeo.py unchanged through fig_axisnum_e19.run, which removes the CoaR95 values in brackets of the curve labels (c).
Output: paper/figures_draft/fig_ed_soilgeo_e19.{pdf,png}
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_axisnum_e19 as AX

if __name__ == "__main__":
    AX.run("fig_ed4_soilgeo", "fig_ed_soilgeo_e19", paren=True)
