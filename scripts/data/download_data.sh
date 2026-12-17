#!/usr/bin/env bash
# Download and unpack the raw files of KIT, CMU, Stanford NCA and NASA into data/raw/<dataset>/.
#
#   scripts/data/download_data.sh                 # all four (~27 GB downloaded)
#   scripts/data/download_data.sh nasa cmu        # named datasets
#
# Finished files are skipped and partial ones resume, so re-running is safe.
# Needs wget, unzip and 7z.
set -uo pipefail

RAW="$(cd "$(dirname "$0")/../.." && pwd)/data/raw"

# fetch <url> <output file>: skip finished files, resume partial ones where the
# host allows it, and retry on flaky or rate-limiting hosts.
fetch() {
    [[ -s "$2" ]] && return 0
    mkdir -p "$(dirname "$2")"
    wget -c -nv --tries=8 --waitretry=60 --retry-on-http-error=429,500,502,503 -O "$2.part" "$1" \
        && mv "$2.part" "$2" || echo "FAILED: $1" >&2
}

nasa() {  # 1.07 GB, a zip of seven zips of .mat files (RW1.mat ... RW28.mat)
    fetch "https://phm-datasets.s3.amazonaws.com/NASA/11.+Randomized+Battery+Usage+Data+Set.zip" "$RAW/nasa/randomized_battery_usage.zip"
    unzip -n -q "$RAW/nasa/randomized_battery_usage.zip" -d "$RAW/nasa/extracted"
    find "$RAW/nasa/extracted" -name "*.zip" | while read -r z; do unzip -n -q "$z" -d "$(dirname "$z")"; done
}

CMU_FILES="README.txt:26855063 VAH01:26855147 VAH02:26855078 VAH05:26855114 VAH06:26855138
VAH07:26855069 VAH09:26855105 VAH10:26855099 VAH11:26855117 VAH12:26855090 VAH13:26855252
VAH15:26855075 VAH16:26855126 VAH17:26855144 VAH20:26855120 VAH22:26855072 VAH23:26855066
VAH24:26855129 VAH25:26855102 VAH26:26855258 VAH27:26855141 VAH28:26855111 VAH30:26855096"

cmu() {  # 1.54 GB, one CSV per cell
    for entry in $CMU_FILES; do
        name="${entry%%:*}"; [[ "$name" == README.txt ]] || name="$name.csv"
        fetch "https://ndownloader.figshare.com/files/${entry##*:}" "$RAW/cmu/$name"
    done
}

NCA_URL="https://stacks.stanford.edu/file/druid:td676xr4322"

stanford_nca() {  # 17.1 GB, one CSV per cell; cells 018 and 083 do not exist
    for f in README.md Publishing_data/diagnostic_capacities.pkl Publishing_data/protocol_mapping_dic.json; do
        fetch "$NCA_URL/$f" "$RAW/stanford_nca/$(basename "$f")"
    done
    for n in $(seq -f "%03g" 3 96); do
        [[ "$n" == 018 || "$n" == 083 ]] && continue
        for kind in raw_data aging_summary; do
            fetch "$NCA_URL/Publishing_data/${kind}_cell_$n.csv" "$RAW/stanford_nca/${kind}_cell_$n.csv"
        done
    done
}

KIT_URL="https://radar.kit.edu/radar-backend/archives"

kit() {  # 7.2 GB. The 2-second ageing logs of the 36 driving-profile cells (P065 to P076) are unpacked to kit/log_age/.
         # The host answers 429 to quick successive requests, hence the pauses.
    fetch "$KIT_URL/CoNQplSNoVeXExyV/retrieveFile/15a3gtgdzdeffbr8" "$RAW/kit/cell_eocv2.zip"; sleep 60
    fetch "$KIT_URL/CoNQplSNoVeXExyV/retrieveFile/w049egbgr21pfcm2" "$RAW/kit/cfg.zip"; sleep 60
    fetch "$KIT_URL/CoNQplSNoVeXExyV/retrieveFile/47dn6826v0sgdd87" "$RAW/kit/data_structure.xlsx"; sleep 60
    fetch "$KIT_URL/CoNQplSNoVeXExyV/retrieveFile/0y6afbb5xwzvhk1h" "$RAW/kit/readme_v2.pdf"; sleep 60
    fetch "$KIT_URL/kww7jv8ajuvchcah/retrieveFile/n4wqt07cnxnkab9z" "$RAW/kit/cell_log_age.7z"
    patterns=()
    for p in $(seq 65 76); do patterns+=("cell_log_age_2s_P0${p}_*.csv"); done
    7z e -aos -r "$RAW/kit/cell_log_age.7z" -o"$RAW/kit/log_age" "${patterns[@]}" > /dev/null
}

targets=("$@"); [[ $# -eq 0 ]] && targets=(nasa cmu stanford_nca kit)
for target in "${targets[@]}"; do echo "== $target"; "$target"; done
du -sh "$RAW"/* 2>/dev/null
