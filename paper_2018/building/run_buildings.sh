#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: bash run_buildings.sh pilot|national NEW_OUTPUT_DIRECTORY [FULL_FLOOR_DIRECTORY]" >&2
    exit 2
fi
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
out="$2"
backend="${SHADE_BACKEND:-cuda}"
case "$1" in
    pilot)
        python -u "$here/buildings.py" pilot --floors "${3:-$here/pilot_floors}" --out "$out" --backend "$backend" --devices 0
        ;;
    national)
        floors="${3:?Specify the verified national 2018 floor directory}"
        python -u "$here/buildings.py" national --floors "$floors" --out "$out" --backend "$backend" --devices 0 1 2 3 4 5
        ;;
    *)
        echo "Expected pilot or national" >&2
        exit 2
        ;;
esac
