# Shadow Simulation Demo

This is a public demo repository for single-time shadow simulation over DEM or DSM height rasters. The repository contains the runnable demo wrapper, raster IO, solar-position utilities, command-line scripts, real sample inputs, and expected outputs.

The core shadow projection algorithm is not open sourced in this repository. It must be installed separately as a precompiled `shadow_core` wheel.

## What Is Included

- Command-line demo for a single timestamp.
- Raster reading, NoData handling, CRS handling, pixel-size estimation, and GeoTIFF output.
- NOAA-style solar position and sun-vector utilities.
- A stable interface to the private compiled core.
- Two real demo samples:
  - A terrain DEM near lon/lat 117.5, 27.3.
  - A JAX_355 DSM sample that includes building heights.
- Expected simulation outputs for both samples.
- Timing JSON output for reproducibility and debugging.

## What Is Not Included

- Core shadow projection source code.
- Private build scripts such as `setup.py` or `prepare_core.py`.
- `private_src/` or `shadow_core_windows_builder_private/`.
- GPU projection internals, height-layering logic, scatter/gather internals, or other implementation details that could reveal the core algorithm.

The public code calls the closed core only through:

```python
from shadow_core import project_shadows_graphical
```

## Repository Layout

```text
shadow_demo_github_public/
|-- README.md
|-- LICENSE.md
|-- requirements.txt
|-- environment.yml
|-- pyproject.toml
|-- run_demo.py
|-- demo_data/
|   |-- sample_dem_117p5_27p3.tif
|   |-- sample_dem_117p5_27p3_sunlit_expected.tif
|   |-- sample_dsm_jax_355.tif
|   |-- sample_dsm_jax_355_sunlit_expected.tif
|   `-- sample_metadata.json
|-- docs/
|   |-- CORE_API.md
|   |-- INPUT_SPEC.md
|   `-- GITHUB_RELEASE_CHECKLIST.md
|-- examples/
|   |-- run_demo_windows.bat
|   `-- run_demo_linux.sh
|-- scripts/
|   |-- check_environment.py
|   `-- compare_to_expected.py
|-- src/
|   `-- shadow_demo/
|       |-- __init__.py
|       |-- cli.py
|       |-- core_interface.py
|       |-- raster_io.py
|       |-- solar.py
|       `-- timing.py
|-- wheels/
|   `-- README.md
`-- outputs/
    `-- .gitkeep
```

## Installation

Create the environment:

```bash
conda env create -f environment.yml
conda activate shadow-demo
```

Or install with pip:

```bash
pip install -r requirements.txt
pip install -e .
```

Install the private core wheel after the public dependencies are ready. Wheel files are not committed to this source repository; download the matching `shadow_core-*.whl` asset from the GitHub Release page or obtain it from the project owner, then place it in `wheels/`.

```bash
pip install wheels/shadow_core-0.1.0-<python-tag>-<platform-tag>.whl
```

Example after downloading a matching wheel from a Release:

```bash
pip install wheels/shadow_core-0.1.0-<python-tag>-<platform-tag>.whl
```

The exact wheel tag must match the local Python version, operating system, CPU architecture, and any CUDA/PyTorch requirements used by the private build.

Check the environment:

```bash
python scripts/check_environment.py
```

## Run The Real DEM Sample

This terrain DEM sample uses the Beijing-time simulation specified for June 15, 2018 at 18:00.

```bash
python run_demo.py \
  --input demo_data/sample_dem_117p5_27p3.tif \
  --output outputs/sample_dem_117p5_27p3_sunlit.tif \
  --datetime "2018-06-15 18:00:00" \
  --tz-offset 8
```

Compare against the bundled expected output:

```bash
python scripts/compare_to_expected.py \
  --generated outputs/sample_dem_117p5_27p3_sunlit.tif \
  --expected demo_data/sample_dem_117p5_27p3_sunlit_expected.tif
```

## Run The Real DSM Sample

This JAX_355 sample includes building heights. Its timestamp is read from `S_EO_shadow_validation_samples_v2/03_metadata/processed_shadow_dsm_native_10m_metadata_v7.json` for `crop_id=0`:

- Metadata timestamp: `20141005160138`
- Demo datetime: `2014-10-05 16:01:38`
- Metadata solar elevation: `50.8 deg`
- Metadata solar azimuth: `150.3 deg`

Use UTC offset `0` unless your project-specific metadata convention states otherwise.

```bash
python run_demo.py \
  --input demo_data/sample_dsm_jax_355.tif \
  --output outputs/sample_dsm_jax_355_sunlit.tif \
  --datetime "2014-10-05 16:01:38" \
  --tz-offset 0
```

Compare against the bundled expected output:

```bash
python scripts/compare_to_expected.py \
  --generated outputs/sample_dsm_jax_355_sunlit.tif \
  --expected demo_data/sample_dsm_jax_355_sunlit_expected.tif
```

Windows users can run both examples with:

```bat
examples\run_demo_windows.bat
```

Linux/macOS users can run both examples with:

```bash
bash examples/run_demo_linux.sh
```

## Output Encoding

The demo writes a single-band `uint8` GeoTIFF:

```text
0   = shadow
1   = sunlit
255 = nodata / invalid
```

The private core returns the opposite internal binary convention:

```text
1 = shadow
0 = non-shadow / sunlit
```

The public wrapper converts the core output into the public `0/1/255` encoding.

## Input Data Requirements

Input rasters must be single-band height GeoTIFFs with CRS and transform metadata. DEM, DSM, building-height rasters, and other meter-based height surfaces are supported.

For geographic CRS inputs such as EPSG:4326, the demo estimates meter-scale pixel size from the center latitude. For projected CRS inputs, transform units are assumed to be meters.

More details are in [docs/INPUT_SPEC.md](docs/INPUT_SPEC.md).

## Private Core API

The private wheel must expose:

```python
from shadow_core import project_shadows_graphical
```

See [docs/CORE_API.md](docs/CORE_API.md) for the expected function signature and data conventions.

## Release Safety

Before publishing to GitHub, run through [docs/GITHUB_RELEASE_CHECKLIST.md](docs/GITHUB_RELEASE_CHECKLIST.md). The public repository must not contain private source code, private build directories, or build intermediates.

Wheel distribution options:

- Upload the closed wheel as a GitHub Release asset. This is the recommended release mode for this repository.
- Provide the wheel privately to reviewers or collaborators.
- Use a private package index.
- Do not commit wheel files into the source repository unless you explicitly accept binary redistribution risk.
