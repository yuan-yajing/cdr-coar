#!/usr/bin/env bash
# tools_43_fetch.sh - download the GFC 2025 v1.13 lossyear tiles of the two other fire regions (script 43a)
# into a new directory given as $1, and check each file against the size and MD5 that the server reports.
# Tiles: south-east Australia 140-154 E, 28-44 S -> 20S/30S/40S x 140E/150E; Mediterranean 10 W-30 E, 34-46 N
# -> 50N/40N x 010W/000E/010E/020E (the v1.10 tiles of the same names are the ones script 113 used there).
# Usage: bash tools_43_fetch.sh D:/download/CoaR/data_ext/gfc_v113_lossyear
set -u
DST="$1"
URL="https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13"
UA="coar-data-check/0.1"
TILES="20S_140E 20S_150E 30S_140E 30S_150E 40S_140E 40S_150E 50N_010W 50N_000E 50N_010E 50N_020E 40N_010W 40N_000E 40N_010E 40N_020E"
unset HTTPS_PROXY HTTP_PROXY https_proxy http_proxy
for t in $TILES; do
  f="Hansen_GFC-2025-v1.13_lossyear_${t}.tif"
  hdr=$(curl -sS -I -m 60 -A "$UA" "$URL/$f" | tr -d '\r')
  len=$(printf '%s\n' "$hdr" | awk -F': ' 'tolower($1)=="x-goog-stored-content-length"{print $2}')
  md5b64=$(printf '%s\n' "$hdr" | awk -F'md5=' '/x-goog-hash: md5=/{print $2}')
  if [ ! -f "$DST/$f" ]; then
    curl -sS --fail -m 1800 -A "$UA" -o "$DST/$f.part" "$URL/$f" && mv "$DST/$f.part" "$DST/$f"
  fi
  got=$(stat -c %s "$DST/$f" 2>/dev/null || echo 0)
  md5=$(md5sum "$DST/$f" | cut -d' ' -f1 | xxd -r -p | base64)
  if [ "$got" = "$len" ] && [ "$md5" = "$md5b64" ]; then st=OK; else st=FAIL; fi
  echo "$t size $got (server $len) md5 $md5 (server $md5b64) $st"
done
echo "done"
