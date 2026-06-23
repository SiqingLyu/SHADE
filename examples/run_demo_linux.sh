#!/usr/bin/env bash
set -euo pipefail

# Run from repository root after installing the private shadow_core wheel.
python run_demo.py \
  --input demo_data/sample_dem_117p5_27p3.tif \
  --output outputs/sample_dem_117p5_27p3_sunlit.tif \
  --datetime "2018-06-15 18:00:00" \
  --tz-offset 8

python scripts/compare_to_expected.py \
  --generated outputs/sample_dem_117p5_27p3_sunlit.tif \
  --expected demo_data/sample_dem_117p5_27p3_sunlit_expected.tif

python run_demo.py \
  --input demo_data/sample_dsm_jax_355.tif \
  --output outputs/sample_dsm_jax_355_sunlit.tif \
  --datetime "2014-10-05 16:01:38" \
  --tz-offset 0

python scripts/compare_to_expected.py \
  --generated outputs/sample_dsm_jax_355_sunlit.tif \
  --expected demo_data/sample_dsm_jax_355_sunlit_expected.tif
