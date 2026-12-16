"""Install the Natural Earth shapefiles that cartopy asks for, from zips already downloaded to a separate folder.

Why this is needed: cartopy 0.26 fetches Natural Earth from naturalearth.s3.amazonaws.com, which this machine
cannot reach (connection reset), while the Natural Earth CDN naciscdn.org answers normally. The zips are
therefore downloaded with curl into their own empty directory and installed here, into the layout cartopy
expects:
    {cartopy data_dir}/shapefiles/natural_earth/{category}/ne_{resolution}_{name}.{shp,dbf,shx,prj,cpg}
After this, ax.coastlines() and cartopy.feature work offline and nothing is downloaded at figure time.

The zips are untrusted downloads, so each member is checked before extraction: only the five shapefile
extensions are taken, a member whose name contains a path separator or '..' is refused, and every file is
written by basename into the target directory rather than by the path recorded in the archive.

Usage: python -I tools_ne_install.py <zip_dir>      (reads only, writes only into the cartopy data dir)
"""
import glob
import os
import sys
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EXT = (".shp", ".dbf", ".shx", ".prj", ".cpg")
# which Natural Earth category each name belongs to, in cartopy's layout
CATEGORY = {"coastline": "physical", "land": "physical", "ocean": "physical",
            "admin_0_countries": "cultural", "admin_1_states_provinces_lakes": "cultural"}

zip_dir = sys.argv[1]
# the cartopy data dir is read from cartopy itself, so the layout cannot drift from what it expects
import cartopy                                                      # noqa: E402
root = os.path.join(cartopy.config["data_dir"], "shapefiles", "natural_earth")
print(f"cartopy data dir: {cartopy.config['data_dir']}")

total = 0
for path in sorted(glob.glob(os.path.join(zip_dir, "*.zip"))):
    stem = os.path.splitext(os.path.basename(path))[0]              # ne_110m_coastline
    parts = stem.split("_", 2)
    if len(parts) != 3 or parts[0] != "ne":
        print(f"  skip {os.path.basename(path)}: name is not ne_<resolution>_<name>")
        continue
    _, resolution, name = parts
    cat = CATEGORY.get(name)
    if cat is None:
        print(f"  skip {stem}: no category known for '{name}'")
        continue
    dest = os.path.join(root, cat)
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad is not None:
            print(f"  FAIL {stem}: corrupt member {bad}")
            continue
        took = []
        for m in z.namelist():
            base = os.path.basename(m)
            if not base.lower().endswith(EXT):
                continue
            if ".." in m or base != m.replace("/", os.sep).split(os.sep)[-1]:
                print(f"  refuse member with a path: {m!r}")
                continue
            with z.open(m) as src, open(os.path.join(dest, base), "wb") as dst:
                dst.write(src.read())
            took.append(base)
            total += 1
        print(f"  {stem:<36} -> {cat}/  {len(took)} files: {', '.join(sorted(e[-3:] for e in took))}")

print(f"\n{total} files installed under {root}")
