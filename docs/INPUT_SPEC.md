# Input Data Specification

This document describes the input rasters, time parameters, sun-vector convention, and output encoding used by the public demo.

## Input Raster Type

The input must be a single-band height GeoTIFF. It may be any of the following:

- DEM: terrain elevation in meters.
- Building-height raster: usually `0` background with building pixels in meters.
- DSM: a height surface that includes terrain and above-ground objects.
- Experimental height surface: any raster whose values represent height in meters.

## Required Geospatial Metadata

Each input raster must include:

- CRS.
- Affine transform.
- Pixel size.
- NoData metadata if invalid cells are present.
- A normal north-up grid is recommended.

The demo uses the raster metadata to:

- Estimate the center longitude and latitude for solar-position calculation.
- Estimate `dx` and `dy` in meters before calling the compiled core package.

For projected CRS inputs, transform units are assumed to be meters. For geographic CRS inputs such as EPSG:4326, longitude/latitude resolution is converted approximately to meters at the raster center latitude.

## Height Array Passed To The Core

Before calling the private core, the demo converts the input to:

```python
height_array: np.ndarray, shape=(rows, cols), dtype=float32
valid_mask:   np.ndarray, shape=(rows, cols), dtype=bool
```

Rules:

- Height values are interpreted as meters.
- NaN and Inf are invalid.
- NoData cells are invalid.
- Invalid cells are temporarily filled with the valid minimum height before core execution.
- Invalid cells are written as `255` in the final output.
- Negative terrain values are allowed.

## Time Parameters

`--datetime` is the input clock time:

```text
YYYY-MM-DD HH:MM:SS
```

`--tz-offset` is the offset from UTC in hours:

```text
UTC      -> --tz-offset 0
Beijing  -> --tz-offset 8
Japan    -> --tz-offset 9
```

The DEM sample uses:

```text
2018-06-15 18:00:00, UTC+8
```

The JAX_355 DSM sample uses the timestamp read from the metadata table:

```text
metadata_acquisition_date = 20141005160138
demo datetime             = 2014-10-05 16:01:38
tz offset                 = 0
```

Use a different `--tz-offset` only if the source metadata defines a project-specific local-time convention.

## Sun Vector Convention

The public demo calculates a sun vector:

```python
sun_vector = [vx, vy, vz]
```

Coordinate convention:

```text
x = east
y = south
z = up
```

Azimuth convention:

```text
north = 0 deg
east  = 90 deg
south = 180 deg
west  = 270 deg
```

If the solar elevation is below `--min-sun-alt-deg`, all valid cells are written as shadow without calling the private core.

## Core Parameters

The demo forwards:

- `dx`: pixel width in meters.
- `dy`: pixel height in meters.
- `min_sun_z`: low-sun threshold for the private core.
- `min_height_bin`: height discretization interval in meters.
- `max_iterations`: execution cap for core package execution.
- `return_envelope=False`: binary shadow output.

## Output Raster

The output is a single-band `uint8` GeoTIFF with the same CRS, transform, width, and height as the input raster.

Public output encoding:

```text
0   = shadow
1   = sunlit
255 = nodata / invalid
```

Core package output convention:

```text
1 = shadow
0 = non-shadow / sunlit
```

The public demo converts the core package convention to the public output encoding.

## Bundled Real Samples

DEM sample:

```text
demo_data/sample_dem_117p5_27p3.tif
demo_data/sample_dem_117p5_27p3_sunlit_expected.tif
```

Run:

```bash
python run_demo.py --input demo_data/sample_dem_117p5_27p3.tif --output outputs/sample_dem_117p5_27p3_sunlit.tif --datetime "2018-06-15 18:00:00" --tz-offset 8
```

DSM sample:

```text
demo_data/sample_dsm_jax_355.tif
demo_data/sample_dsm_jax_355_sunlit_expected.tif
```

Run:

```bash
python run_demo.py --input demo_data/sample_dsm_jax_355.tif --output outputs/sample_dsm_jax_355_sunlit.tif --datetime "2014-10-05 16:01:38" --tz-offset 0
```

Compare outputs:

```bash
python scripts/compare_to_expected.py --generated outputs/sample_dem_117p5_27p3_sunlit.tif --expected demo_data/sample_dem_117p5_27p3_sunlit_expected.tif
```
