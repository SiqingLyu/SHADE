#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 GDAL_NUM_THREADS=1
export GDAL_CACHEMAX=128
# Arguments supplied after this script override defaults; GPU IDs are logical ordinals.
exec "${PYTHON:-python}" -u terrain_gpu_parallel.py "$@"
