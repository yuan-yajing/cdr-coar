#!/usr/bin/env bash
# Fetch monthly CMIP6 tas aggregated on the AR6 reference regions (IPCC WGI Atlas, Iturbide et al. 2020 ESSD,
# https://github.com/IPCC-WG1/Atlas, datasets-aggregated-regionally) for the models of MSD-data script 53 that the
# Atlas has: land means (region WNA, which contains the pilot cells) and land+sea means (column "world" = global).
# 8 parallel downloads, short timeouts, repeated rounds until every file is complete (last month present).
# Files go to their own new directory and are read as data only (python -I).
# Usage: bash 14_fetch_atlas.sh
set -u
D=/d/download/CoaR/data_ext/ipcc_atlas
mkdir -p "$D/land" "$D/landsea"
BASE=https://raw.githubusercontent.com/IPCC-WG1/Atlas/main/datasets-aggregated-regionally/data/CMIP6
MODELS="ACCESS-ESM1-5_r1i1p1f1 BCC-CSM2-MR_r1i1p1f1 CESM2_r4i1p1f1 CESM2-WACCM_r1i1p1f1 CMCC-CM2-SR5_r1i1p1f1
CNRM-ESM2-1_r1i1p1f2 CanESM5_r1i1p1f1 EC-Earth3-Veg_r1i1p1f1 EC-Earth3-Veg-LR_r1i1p1f1 INM-CM4-8_r1i1p1f1
INM-CM5-0_r1i1p1f1 IPSL-CM6A-LR_r1i1p1f1 KIOST-ESM_r1i1p1f1 MIROC-ES2L_r1i1p1f2 MPI-ESM1-2-LR_r1i1p1f1
NorESM2-LM_r1i1p1f1 NorESM2-MM_r1i1p1f1 TaiESM1_r1i1p1f1 UKESM1-0-LL_r1i1p1f2"
complete() {   # $1 file, $2 experiment: the last data line must be 2014-12 (historical) or 2100-12
  [ -s "$1" ] || return 1
  local last; last=$(tail -n 1 "$1" | cut -c1-9)
  if [ "$2" = historical ]; then [ "$last" = '"2014-12"' ]; else [ "$last" = '"2100-12"' ]; fi
}
export -f complete
todo() {
  for mr in $MODELS; do
    m=${mr%_*}; r=${mr##*_}
    for e in historical ssp245 ssp370 ssp585; do
      for a in land landsea; do
        f="$D/$a/CMIP6_${m}_${e}_${r}.csv"
        complete "$f" "$e" || echo "$BASE/CMIP6_tas_$a/CMIP6_${m}_${e}_${r}.csv $f"
      done
    done
  done
}
for round in 1 2 3 4 5 6; do
  todo > "$D/todo.txt"
  n=$(wc -l < "$D/todo.txt")
  echo "round $round: $n files to fetch"
  [ "$n" -eq 0 ] && break
  xargs -P 8 -n 2 sh -c 'curl -s -f -A "Mozilla/5.0 (compatible; research-client)" --connect-timeout 15 --max-time 45 -o "$1.part" "$0" && mv "$1.part" "$1"; rm -f "$1.part"' < "$D/todo.txt"
done
# files that the Atlas does not have (404) stay in todo.txt; list them
todo > "$D/todo.txt"
echo "remaining: $(wc -l < "$D/todo.txt")"
sed 's#.*/##' "$D/todo.txt"
