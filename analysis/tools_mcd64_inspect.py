"""Read one MCD64A1 monthly burn-date shapefile from its tar.gz through GDAL's /vsitar/ (no extraction) and print
the CRS, fields, feature count, the BurnDate range and the burned area. Usage: python -I tools_mcd64_inspect.py <tar.gz>"""
import os
import sys
sys.path.append(r"C:\Users\DELL\AppData\Roaming\Python\Python312\site-packages")
import numpy as np  # noqa: E402
import pyogrio  # noqa: E402
import shapely  # noqa: E402

p = sys.argv[1]
shp = os.path.basename(p).replace(".shapefiles.tar.gz", ".shp")
v = "/vsitar/" + p.replace("\\", "/") + "/" + shp
info = pyogrio.read_info(v)
print("crs", info["crs"])
print("fields", list(info["fields"]), "dtypes", list(info["dtypes"]))
print("features", info["features"], "geometry", info["geometry_type"], "bounds", info.get("total_bounds"))
meta, _, wkb, arrs = pyogrio.raw.read(v)
a = dict(zip(meta["fields"], arrs))
for k, x in a.items():
    x = np.asarray(x)
    print(k, x.dtype, x[:5], (x.min(), x.max()) if x.dtype.kind in "if" else "")
g = shapely.from_wkb(wkb)
print("sum of polygon areas (native units)", float(shapely.area(g).sum()))
