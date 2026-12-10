# SHADE production source for the 2018 study

| Study output | Production entry point | CUDA source loaded at runtime | Time convention |
|---|---|---|---|
| National building sunlight | [building/buildings.py](building/buildings.py) | [building/vendor/shade_resident.cu](building/vendor/shade_resident.cu) | Beijing time, bit 0 = 00:00 |
| National terrain sunlight, including supplementary coverage | [terrain/terrain_gpu_parallel.py](terrain/terrain_gpu_parallel.py) | [terrain/shade_resident.cu](terrain/shade_resident.cu) | UTC, bit 0 = 00:00 |
| Building and terrain sunlight for the eight study cities | [city/experiment.py](city/experiment.py) and [city/produce.py](city/produce.py) | [city/vendor/shade_resident.cu](city/vendor/shade_resident.cu) | UTC, converted to Beijing time by [joint_reader.py](city/joint_reader.py) |

Each production driver loads its own kernel. The national building kernel accepts 8-bit heights in metres. The archived city kernel takes floating-point surfaces. Each directory contains its production solar and geometry routines. A set bit means sunlit. Interpret a zero together with the solar-eligibility and valid-pixel masks. The [single-time DEM/DSM demonstration](shade/run_demo.py) includes the earlier v0.2.0 NumPy/CuPy implementation and its own sample outputs. Use the three drivers above to reproduce the paper's hourly products.

## Source verification

From the repository root, run `(cd paper_2018 && sha256sum -c production_sha256.txt)`. The [manifest](production_sha256.txt) covers the current bytes of 48 files adapted from the following production archives, including all three CUDA kernels. City metadata uses portable input paths and retains the numerical parameters, tile identifiers and grid geometry from the archive.

| Original archive | SHA-256 |
|---|---|
| national_building_2018_uint8.tar.gz | `c0be868d378dc968ff0e812f885a1f7ec76c44be97e5aa80f3cff3c02e4ef334` |
| ChinaShadow_Terrain_20261110.zip | `ac2243be45fd04b2cc09b7a906254ab6444df2bbcce6029fe4f6246f1bfdb8ba` |
| NineCity_Shadow_Production_2018_6GPU_20261022.zip | `13048c7c9c8aa3be91801b20ee9efb9cba22d90083cdc301270c5da91188b61b` |

## Reproduce production

Use Linux with the per-directory requirements and an NVIDIA driver and NVRTC compatible with the chosen GPU. The original wrappers default to six devices for national production. Set `DATA` to the extracted Zenodo record, `DEM` to the buffered DEM directory, `FLOORS` to the original masked storey tiles for city production, and `OUT` and `FILL` to separate writable output directories. Use absolute paths for these variables. The national products use the 5th, 15th and 25th of each month of 2018.

```bash
# National buildings, using the published metre rasters to recover storeys.
mkdir -p work
cp -R paper_2018/building work/building
python paper_2018/prepare_floor_inputs.py "$DATA/China_building_height_2018_10m.zip" "$DATA/height_tiles.csv" "$PWD/work/floors" "$PWD/work/building/inventory.json"
bash work/building/run_buildings.sh pilot "$OUT/Building_only" "$PWD/work/floors"
bash work/building/run_buildings.sh national "$OUT/Building_only" "$PWD/work/floors"

# National terrain, main production and additional coverage.
bash paper_2018/terrain/plan_china.sh --dem-root "$DEM" --out-root "$OUT"
bash paper_2018/terrain/run_china.sh --dem-root "$DEM" --out-root "$OUT"
bash paper_2018/terrain/run_china.sh --mode missing --missing-list "$PWD/paper_2018/terrain/fill/03_all_for_producer.csv" --roi "$PWD/paper_2018/terrain/fill/04_patch_footprints.geojson" --dem-root "$DEM" --out-root "$FILL"

# Eight study cities, selected explicitly from the historical nine-city inventory.
cities=(南京 上海 重庆 北京 沈阳市 广州市 乌鲁木齐市 西安市)
bash paper_2018/city/plan_production.sh --cities "${cities[@]}" --building-root "$FLOORS" --dem-root "$DEM" --out-root "$OUT/cities"
bash paper_2018/city/run_6gpu.sh --cities "${cities[@]}" --building-root "$FLOORS" --dem-root "$DEM" --out-root "$OUT/cities"
```

The national building pilot checks the 36 daily arrays and their solar-eligibility bitmasks against the archived Beijing tile. Re-encoding the published heights changes TIFF file hashes. The preparation command records those hashes in a working inventory and verifies the recovered pixel values. The working inventory has its own run signature.

## Regression checks

- **National buildings.** Using the original nine input floor tiles, the released driver reproduced all 36 archived Beijing daily bitmaps on a Quadro P620. Each bitmap contains 30,980,356 pixels. The historical driver run signature was `f0f4a1e4003eb94b8a281e56a0082dd61f9cea803b74f556caf6d203e5fdbfab`.
- **National terrain.** Run `python paper_2018/terrain/test_resident.py --out /path/to/test-output`. All 120 GPU outputs across 24 test cases matched the CPU reference pixel for pixel.
- **Cities.** Run `(cd paper_2018/city && RUN_CUDA_TEST=1 python -m unittest test_experiment test_nine_city)`. All 28 tests passed, including the CUDA checks.
- **Standalone example.** Run `python paper_2018/shade/verify_examples.py --backend numpy` for the two archived DEM/DSM examples. Both reproduced the reference output grids pixel for pixel. The script `python paper_2018/shade/si2_workflow.py si2_demo.npz` exports the intermediate arrays illustrated in Supplementary Fig. 2.

Input and output locations are configurable. The default data root is the working directory. Set `SHADE_DATA_ROOT` or pass explicit paths at the command line. The production drivers also support `SHADE_PROJECT_ROOT`, `SHADE_INPUT_ROOT`, `SHADE_SERVER_ROOT` and `SHADE_MEDIA_ROOT`. Historical statistical scripts accept separate `SHADE_DRIVE_<letter>` roots. Relative paths in provenance and configuration tables refer to the corresponding data root. Materialize the RPV scripts with the bundled roots configuration before running them. `FIGURE_INPUTS` points to the archived figure inputs. Configure the national geometry archive with `GRID_ARCHIVE` and the folder containing the reference presentation with `FIGURE_DECK`. Path changes affect the driver run signature. Use a new output directory for the building pilot.
