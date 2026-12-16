"""Fetch the USDA Forest Service Insect and Disease Survey (IDS) damage areas with damage type 'Mortality' over the
pilot box (125-114 W, 32-49.5 N), survey years 2001-2022, from the public EDW map service
(apps.fs.usda.gov/arcx/rest/services/EDW/EDW_InsectandDiseaseSurvey_01/MapServer/1, the generalized layer), as GeoJSON
pages of 2,000 features into data_ext/ids_pilot/. Generic User-Agent; pages already on disk are skipped.
Found after the first run (2026-12-15): the service holds survey years 2021-2025 only (count by survey_year:
2021 90,567; 2022 117,393; 2023 108,810; 2024 108,811; 2025 65,469, all damage types, whole layer), so the first run
(2001-2022) returned 2021 and 2022. The years and the destination are arguments since then.
Usage: python -I tools_fetch_ids.py [first last dest]   (default 2001 2022 data_ext/ids_pilot)
"""
import sys
import json
import os
import time
import urllib.parse
import urllib.request

FIRST, LAST, DEST = (int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]) if len(sys.argv) > 3 else \
    (2001, 2022, r"D:\download\CoaR\data_ext\ids_pilot")
URL = "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_InsectandDiseaseSurvey_01/MapServer/1/query"
UA = "coar-data-check/0.1"
WHERE = f"survey_year>={FIRST} AND survey_year<={LAST} AND damage_type='Mortality'"
BASE = dict(where=WHERE, geometry="-125,32,-114,49.5", geometryType="esriGeometryEnvelope", inSR="4326",
            spatialRel="esriSpatialRelIntersects", outSR="4326")
FIELDS = ("objectid,survey_year,region_id,dca_code,dca_common_name,host_group,damage_type,percent_mid,"
          "percent_affected,legacy_severity,legacy_tpa,acres,area_type,us_area")


def get(params, tries=4):
    url = URL + "?" + urllib.parse.urlencode(params)
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=300) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            print(f"  retry {k + 1}: {e}", flush=True)
            time.sleep(10 * (k + 1))
    raise RuntimeError("giving up")


def main():
    os.makedirs(DEST, exist_ok=True)
    n = json.loads(get(dict(BASE, returnCountOnly="true", f="json")))["count"]
    print(f"{n} features", flush=True)
    step = 2000
    for off in range(0, n, step):
        f = os.path.join(DEST, f"ids_mortality_{off:06d}.geojson")
        if os.path.exists(f) and os.path.getsize(f) > 100:
            continue
        b = get(dict(BASE, outFields=FIELDS, returnGeometry="true", orderByFields="objectid", resultOffset=off,
                     resultRecordCount=step, maxAllowableOffset="0.0005", geometryPrecision="5", f="geojson"))
        d = json.loads(b)
        if "features" not in d:
            raise RuntimeError(f"offset {off}: {str(d)[:300]}")
        open(f, "wb").write(b)
        print(f"  offset {off}: {len(d['features'])} features, {len(b) / 1e6:.1f} MB", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
