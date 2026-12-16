#!/bin/bash
# Fetch MCD64A1 C6.1 monthly burned-area shapefiles (University of Maryland public SFTP, user fire / password burnt,
# as documented in the MODIS C6.1 burned area user guide) for windows Win03 (conterminous USA), Win08 (Europe) and
# Win20 (Australia), years 2000-2023, into data_ext/mcd64a1_shp/<Win>/<year>/. Host key pinned (RSA SHA256 saved by
# the probe in refs/probe_d4). Files already present with the listed size are skipped.
set -u
DEST=/d/download/CoaR/data_ext/mcd64a1_shp
FP=$(cat /d/download/CoaR/refs/probe_d4/fuoco_rsa_sha256.txt)
S="curl -s --retry 3 -m 600 --hostpubsha256 $FP -u fire:burnt"
for w in Win03 Win08 Win20; do
  for y in $(seq 2000 2023); do
    mkdir -p "$DEST/$w/$y"
    $S "sftp://fuoco.geog.umd.edu/data/MODIS/C61/MCD64A1/SHP/$w/$y/" | awk 'NR>2 && $NF ~ /tar.gz$/ {print $5, $NF}' > "$DEST/$w/$y/listing.txt"
    while read -r size name; do
      f="$DEST/$w/$y/$name"
      if [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$size" ]; then continue; fi
      $S -o "$f" "sftp://fuoco.geog.umd.edu/data/MODIS/C61/MCD64A1/SHP/$w/$y/$name" || echo "FAIL $w $y $name"
    done < "$DEST/$w/$y/listing.txt"
    echo "done $w $y $(ls "$DEST/$w/$y" | grep -c tar.gz)"
  done
done
echo "ALL DONE"
