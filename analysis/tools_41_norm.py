"""Normalized booking shares w_j / sum w_j of 41 (perimeters vs MCD64A1), as they enter eq. (booking).
Usage: python -I tools_41_norm.py"""
import numpy as np
z = np.load(r"D:\download\CoaR\out\41_mcd64_booking.npz")
js = z["js"]
MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
for r in ("pilot", "se_australia", "mediterranean"):
    out = {}
    for rec in ("perimeters", "MCD64A1"):
        w = z[f"{r}_{rec}_w"]; b = z[f"{r}_{rec}_boot_w"]
        out[rec] = w / w.sum()
        nb = b / b.sum(1, keepdims=True)
        A = z[f"{r}_{rec}_A"]
        print(f"{r:14s} {rec:10s} season {'-'.join(MON[m-1] for m in z[f'{r}_{rec}_months'][[0,-1]])} "
              f"norm w " + " ".join(f"j={j:+d}:{v:.3f}" for j, v in zip(js, out[rec])) +
              "  90% " + " ".join(f"[{np.quantile(nb[:,i],.05):.3f},{np.quantile(nb[:,i],.95):.3f}]" for i in range(len(js))) +
              f"  JJAS share {A[5:9].sum()/A.sum():.3f} JJASO {A[5:10].sum()/A.sum():.3f} JASO {A[6:10].sum()/A.sum():.3f}")
    print(f"   max |diff| {np.abs(out['perimeters']-out['MCD64A1']).max():.3f}")
