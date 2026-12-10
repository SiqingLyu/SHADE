#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
mode="${1:-start}"
china="__ROOT_LINUX_DATA__/2_Shadow/Shadow_buildings_2024/ChinaShadow"
out="${ROOF_V3_OUT:-$china/RoofArea_1km_2018_v3}"
if [[ "$mode" == status ]]; then
    if command -v python3 >/dev/null 2>&1; then
        exec python3 -S "$here/cli/status.py" "$out"
    fi
    exec python -S "$here/cli/status.py" "$out"
fi
if [[ "$mode" != start ]]; then
    echo 'Usage: bash run.sh start|status' >&2
    exit 2
fi
calc_python="${ROOF_PYTHON:-__ROOT_LINUX_HOME__/anaconda2/envs/shadow/bin/python}"
if [[ -z "${ROOF_PYTHON:-}" && ! -x "$calc_python" ]]; then
    calc_python=python
fi
mkdir -p -- "$out"
exec 9>"$out/.sequence.lock"
flock -n 9 || { echo "A v3 run already holds $out/.sequence.lock" >&2; exit 1; }
static="__ROOT_LINUX_PROJECT__/SourceData"
gub="${GUB_SHP:-}"
if [[ -z "$gub" ]]; then
    gub="$(find "$static/GUB2018" -type f -name 'GUB_China_wgs84.shp' -print -quit)"
fi
[[ -n "$gub" && -f "$gub" ]] || { echo 'Missing GUB_China_wgs84.shp; check GUB_SHP.' >&2; exit 1; }
fill_out="${TERRAIN_FILL_OUT:-${china}_roof2018_fill}"
args=(--out "$out" --cbra "${CBRA_ROOT:-$static/CBRA}" --euluc "${EULUC_ROOT:-$static/EULUC_10m}"
      --gub "$gub" --building "${BUILDING_ROOT:-$china/Building_only}"
      --terrain "${TERRAIN_ROOT:-$china/terrain_only}" --fill "$fill_out/terrain_only"
      --workers "${ROOF_WORKERS:-2}")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GDAL_CACHEMAX="${GDAL_CACHEMAX:-128}"
for stage in check pilot national; do
    echo "Starting $stage"
    "$calc_python" -u "$here/roof_area.py" "$stage" "${args[@]}"
done
