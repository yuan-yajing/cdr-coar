"""Joint >= 5% pair-years behind the fitted/observed ratios of 39 (observed probability x pairs x years).
Usage: python -I tools_39_counts.py"""
import numpy as np
for r, T in (("pilot", 22), ("se_australia", 22), ("mediterranean", 22)):
    z = np.load(rf"D:\download\CoaR\out\39_copula_{r}.npz")
    print(r, "years", T)
    for k in (2, 3):
        print("  cat>=%d" % k, " ".join(f"{a}-{b}: {o * 1000:.3f}/1000" for (a, b), o in zip(z["classes"], z[f"obs{k}"])))
