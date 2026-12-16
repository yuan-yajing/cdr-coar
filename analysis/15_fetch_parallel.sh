#!/bin/bash
# Parallel segmented download of a ready CDS result (the object store sends accept-ranges: bytes, and a
# single stream is rate limited). Resumes: a part file that already has its full length is kept.
# Usage: bash 15_fetch_parallel.sh <jobID> <out.zip> [parts]
set -u
job="$1"; out="$2"; parts="${3:-6}"
dir="D:/download/CoaR/data_ext/cds_atlas_grid"
key=$(grep '^key:' ~/.cdsapirc | sed 's/key: *//')
py="$USERPROFILE/AppData/Local/Programs/Python/Python312/python.exe"

res=$(curl -s -m 60 -H "PRIVATE-TOKEN: $key" \
      "https://cds.climate.copernicus.eu/api/retrieve/v1/jobs/$job/results")
href=$(echo "$res" | "$py" -I -c "import json,sys; print(json.load(sys.stdin)['asset']['value']['href'])")
tot=$(echo "$res" | "$py" -I -c "import json,sys; print(json.load(sys.stdin)['asset']['value']['file:size'])")
[ -z "$href" ] && { echo "no href for $job"; exit 1; }
echo "$out: $tot bytes in $parts parts"

chunk=$(( (tot + parts - 1) / parts ))
pids=()
for i in $(seq 0 $((parts - 1))); do
    s=$((i * chunk)); e=$((s + chunk - 1)); [ "$e" -ge "$tot" ] && e=$((tot - 1))
    want=$((e - s + 1)); f="$dir/$out.part$i"
    if [ -f "$f" ] && [ "$(stat -c%s "$f")" -eq "$want" ]; then echo "  part $i complete"; continue; fi
    # resume this part from what it already holds
    got=0; [ -f "$f" ] && got=$(stat -c%s "$f")
    curl -s --retry 5 --retry-delay 5 -r "$((s + got))-$e" "$href" >> "$f" &
    pids+=($!)
done
for p in "${pids[@]:-}"; do [ -n "$p" ] && wait "$p"; done

ok=1
for i in $(seq 0 $((parts - 1))); do
    s=$((i * chunk)); e=$((s + chunk - 1)); [ "$e" -ge "$tot" ] && e=$((tot - 1))
    want=$((e - s + 1)); f="$dir/$out.part$i"; have=0; [ -f "$f" ] && have=$(stat -c%s "$f")
    [ "$have" -ne "$want" ] && { echo "  part $i incomplete: $have of $want"; ok=0; }
done
[ "$ok" -eq 0 ] && { echo "$out: parts missing, run again to resume"; exit 1; }

cat "$dir/$out".part* > "$dir/$out" && rm -f "$dir/$out".part*
echo "$out: $(stat -c%s "$dir/$out") bytes of $tot"
