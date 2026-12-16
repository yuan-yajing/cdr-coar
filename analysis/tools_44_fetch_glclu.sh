#!/usr/bin/env bash
# tools_44_fetch_glclu.sh - download the GLAD global land cover and land use 2000 tiles (v2; map values 25-48 = tree
# cover with height 3 m .. >25 m, legend.xlsx) of the two other fire regions into a new directory given as $1, and
# check each file against the size and MD5 that the server reports. Used by 44c (reference height of the regrowth
# curves of ref. 29, whose code takes the 2000 forest height of GLAD as the reference of every pixel).
# Tiles as tools_43_fetch.sh. Usage: bash tools_44_fetch_glclu.sh D:/download/CoaR/data_ext/glclu2000_v2
set -u
DST="$1"
URL="https://storage.googleapis.com/earthenginepartners-hansen/GLCLU2000-2020/v2/2000"
UA="coar-data-check/0.1"
TILES="20S_140E 20S_150E 30S_140E 30S_150E 40S_140E 40S_150E 50N_010W 50N_000E 50N_010E 50N_020E 40N_010W 40N_000E 40N_010E 40N_020E"
unset HTTPS_PROXY HTTP_PROXY https_proxy http_proxy
for t in $TILES; do
  f="${t}.tif"
  hdr=$(curl -sS -I -m 60 -A "$UA" "$URL/$f" | tr -d '\r')
  code=$(printf '%s\n' "$hdr" | head -1 | awk '{print $2}')
  if [ "$code" != "200" ]; then echo "$t HTTP $code (not in the release)"; continue; fi
  len=$(printf '%s\n' "$hdr" | awk -F': ' 'tolower($1)=="x-goog-stored-content-length"{print $2}')
  md5b64=$(printf '%s\n' "$hdr" | awk -F'md5=' '/x-goog-hash: md5=/{print $2}')
  if [ ! -f "$DST/$f" ]; then
    curl -sS --fail -m 3600 -A "$UA" -o "$DST/$f.part" "$URL/$f" && mv "$DST/$f.part" "$DST/$f"
  fi
  got=$(stat -c %s "$DST/$f" 2>/dev/null || echo 0)
  md5=$(md5sum "$DST/$f" | cut -d' ' -f1 | xxd -r -p | base64)
  if [ "$got" = "$len" ] && [ "$md5" = "$md5b64" ]; then st=OK; else st=FAIL; fi
  echo "$t size $got (server $len) md5 $md5 (server $md5b64) $st"
done
echo "done"
