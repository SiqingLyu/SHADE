# SHADE v0.2.0

SHADE simulates terrain and building shadows from a single-band height raster and a solar direction. Version 0.2.0 uses a CuPy fused CUDA kernel for shadow-envelope updates, adaptive height sampling, and a final height-step deduction coefficient of **1.0**.

This repository provides the command-line interface, raster and solar utilities, two real example inputs, and version-specific reference outputs. The `shadow_core` projection engine is distributed as a compiled wheel in [GitHub Releases](https://github.com/SiqingLyu/SHADE/releases/tag/v0.2.0).

## Requirements

- 64-bit Windows or Linux and Python 3.11 for the supplied wheels.
- An NVIDIA GPU with a compatible driver, CUDA Toolkit, and NVRTC.
- One CuPy distribution matching the installed CUDA Toolkit.

PyTorch is not required. CuPy compiles the CUDA kernel on first use and caches it for subsequent runs. First-call elapsed time includes compilation and should not be interpreted as warmed-up kernel timing.

## Installation

```bash
git clone --branch v0.2.0 https://github.com/SiqingLyu/SHADE.git
cd SHADE
conda create -n shade python=3.11 pip -y
conda activate shade
python -m pip install -r requirements.txt
```

Install **one** CuPy package for your CUDA installation:

```bash
# CUDA 11.2–11.8
python -m pip install "cupy-cuda11x>=12,<14"
```

```bash
# CUDA 12.x
python -m pip install "cupy-cuda12x>=12,<14"
```

Download the matching `shadow_core-0.2.0` wheel from the release assets and place it in `wheels/`.

Windows, Python 3.11:

```bat
python -m pip install wheels\shadow_core-0.2.0-cp311-cp311-win_amd64.whl
```

Linux, Python 3.11:

```bash
python -m pip install wheels/shadow_core-0.2.0-cp311-cp311-manylinux_2_17_x86_64.whl
```

Run the environment check. It compiles and executes a small CuPy projection and compares its output with the CPU reference:

```bash
python scripts/check_environment.py
```

See the [CuPy installation guide](https://docs.cupy.dev/en/v13.5.1/install.html) for driver, CUDA Toolkit, NVRTC, and library-path configuration. Do not install multiple CuPy distributions in one environment.

## Examples

Terrain DEM, 15 June 2018 at 18:00 UTC+8:

```bash
python run_demo.py --input demo_data/sample_dem_117p5_27p3.tif --output outputs/sample_dem_117p5_27p3_sunlit.tif --datetime "2018-06-15 18:00:00" --tz-offset 8
```

Urban DSM, 5 October 2014 at 16:01:38 UTC:

```bash
python run_demo.py --input demo_data/sample_dsm_jax_355.tif --output outputs/sample_dsm_jax_355_sunlit.tif --datetime "2014-10-05 16:01:38" --tz-offset 0
```

Run and verify both examples with one command:

```bash
python scripts/verify_examples.py
```

The reference rasters in this version use `deduction=1.0`, adaptive height steps without a fixed minimum, and the v0.2.0 coordinate conventions. They are software regression references, not independent shadow observations.

## Parameters and output

The command line defaults to `--backend cupy --device 0 --deduction 1.0 --min-height-bin 0`. A CUDA failure stops execution; it does not silently switch to a CPU or PyTorch implementation. `--backend numpy` explicitly selects the CPU reference implementation, which is intended for verification and small inputs.

`--deduction` controls the final envelope correction in units of the adaptive height step. Its default is **1.0**. `--min-height-bin 0` leaves the step fully adaptive to solar direction and pixel dimensions. A positive minimum is an explicit legacy option and can skip spatial samples at low solar elevations. `--max-iterations` optionally limits the number of height samples; exceeding it raises an error rather than returning a partial result.

The output is a single-band `uint8` GeoTIFF with the input grid and georeferencing:

| Value | Meaning |
|---|---|
| 0 | Shadow |
| 1 | Sunlit |
| 255 | NoData |

Timing JSON records the backend, version, parameters, solar geometry, and elapsed stages. Projection elapsed time includes data transfers and kernel initialization where applicable.

## Input conventions

Use a north-up, single-band DEM, DSM, or building-height GeoTIFF with CRS metadata. Heights must be in metres; convert storey counts before use. Projected horizontal units are converted to metres, and solar azimuth is corrected for grid convergence. Geographic pixel dimensions are estimated at the raster centre.

NoData cells are filled with the minimum valid height during projection and restored to 255 in the output. This fill cannot reconstruct missing obstacles. Shadows from outside the supplied raster are not modelled; include a suitable surrounding buffer when edge shadows matter.

The default core cutoff is `sun_vector[2] > 0.03`, approximately 1.72° elevation. Unsupported positive daylight angles raise an error. The CLI writes all valid pixels as shadow at or below the horizon.

See [Input specification](docs/INPUT_SPEC.md), [Core API](docs/CORE_API.md), and [Changes](CHANGELOG.md).

## Other workflows

Building-storey estimation, radiation estimation, and statistical/RPV examples are available separately on the [public-release-demos branch](https://github.com/SiqingLyu/SHADE/tree/public-release-demos).

## License

See [LICENSE.md](LICENSE.md). The projection engine is supplied as a compiled binary. Third-party software and data retain their respective terms.
