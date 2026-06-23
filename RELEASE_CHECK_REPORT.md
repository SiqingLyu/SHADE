# Release Check Report

## 1. Directory Structure

- [x] Passed
- Notes: Required public demo structure is present. The repository uses two real demo samples instead of the older synthetic sample names:
  - `demo_data/sample_dem_117p5_27p3.tif`
  - `demo_data/sample_dem_117p5_27p3_sunlit_expected.tif`
  - `demo_data/sample_dsm_jax_355.tif`
  - `demo_data/sample_dsm_jax_355_sunlit_expected.tif`

## 2. Filename Consistency

- [x] Passed
- Notes: README, docs, scripts, examples, CLI defaults, and metadata now refer to existing real sample filenames. Old synthetic sample names were removed from public text and commands.

## 3. Import Safety

- [x] Passed
- Notes: Public code imports the private core only with `from shadow_core import project_shadows_graphical`. No public Python file imports `project_shadows_graphical_global_safe`.

## 4. Source Leakage Scan

- [x] Passed
- Notes: No private source files, private build directories, `.pyx`, `.c`, `.cpp`, or `.cu` implementation files are present in the public repository. Sensitive names only appear in `.gitignore` or release-safety documentation as "do not commit" warnings.

## 5. Environment Check

- [x] Passed
- Notes: Rechecked in the `pytorch` conda environment. Python 3.11.13, NumPy 1.24.4, rasterio 1.4.4, pyproj 3.6.1, torch 2.2.2+cpu, and `shadow_core.project_shadows_graphical` were all importable. CUDA was not visible in this environment, which is acceptable for this CPU test run.

## 6. Demo Execution

- [x] Passed
- Notes: Both real demo commands were executed successfully in the `pytorch` conda environment with the generated `shadow_core-0.1.0-cp311-cp311-win_amd64.whl` installed through a temporary test target. Both output GeoTIFFs and timing JSON files were generated.

## 7. Expected Output Comparison

- [x] Passed
- Notes: DEM comparison: 3,447,056 valid pixels, 3,447,056 matched, 0 different, OA=1.00000000. DSM comparison: 999,999 valid pixels, 999,999 matched, 0 different, OA=1.00000000. The DSM expected output was regenerated from the current public demo command and packaged wheel so the bundled example is exactly reproducible.

## 8. Raster Metadata Check

- [x] Passed
- Notes: Both real input/expected pairs are single-band GeoTIFFs with geospatial tags. Expected outputs are `uint8`, use NoData `255`, contain only `0`, `1`, and `255`, and match the corresponding input shape and geotags.

## 9. Documentation Consistency

- [x] Passed
- Notes: Public documentation is English-only and consistent with the real sample files. Wheel installation instructions now state that wheel files are distributed through GitHub Release assets and are not committed to the source repository.

## 10. Wheel Package Check

- [x] Skipped because no wheel is included
- Notes: `wheels/` contains only `.gitkeep` and `README.md`. `wheels/*.whl` is ignored by `.gitignore`. Wheel files should be uploaded to GitHub Release instead of committed to the repository.

## Final Decision

Ready for GitHub release: YES

## Remaining Issues

- Before publishing a GitHub Release, upload the matching `shadow_core-*.whl` files as Release assets.
- The public source repository intentionally does not include wheel files; local reviewers must download or receive the matching wheel before running the demo.

## Explicit Source-Safety Statement

- Does not include `project_shadows_graphical_global_safe.py`.
- Does not include `private_src/`.
- Does not include `shadow_core_windows_builder_private/`.
- Does not include core algorithm source code.
