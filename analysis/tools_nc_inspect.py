"""Print the dimensions, variables and attributes of a netCDF file (read as data).
Usage: python -I tools_nc_inspect.py <file.nc>"""
import sys
sys.path.append(r"C:\Users\DELL\AppData\Roaming\Python\Python312\site-packages")
import netCDF4  # noqa: E402

ds = netCDF4.Dataset(sys.argv[1])
print("global:", {k: str(ds.getncattr(k))[:200] for k in ds.ncattrs()})
print("dims:", {k: len(v) for k, v in ds.dimensions.items()})
for k, v in ds.variables.items():
    at = {a: str(v.getncattr(a))[:150] for a in v.ncattrs()}
    print(f"var {k} {v.dimensions} {v.dtype} {at}")
    if v.ndim == 1 and len(v) <= 40:
        print("   values:", v[:].tolist())
