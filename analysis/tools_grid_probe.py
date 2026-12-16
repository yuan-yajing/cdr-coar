import sys, os, importlib.util as ilu, numpy as np
sys.path.insert(0, r"D:\download\CoaR\analysis")
s = ilu.spec_from_file_location("m29", r"D:\download\CoaR\analysis\29_tail_dependence_region.py"); m29 = ilu.module_from_spec(s); sys.modules["m29"] = m29; s.loader.exec_module(m29)
for r in ("pilot", "se_australia", "mediterranean"):
    lat, lon, cat, st = m29.region_data(r)
    rr, cc_ = (lat - lat.min()) * 6, (lon - lon.min()) * 6
    print(r, len(lat), "lat", lat.min(), lat.max(), "lon", lon.min(), lon.max(), "row frac", np.abs(rr - np.round(rr)).max(), "col frac", np.abs(cc_ - np.round(cc_)).max(), "rows", int(np.round(rr).max()) + 1, "cols", int(np.round(cc_).max()) + 1, "cat", cat.shape)
