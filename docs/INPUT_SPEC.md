# Input specification

Inputs are single-band, north-up GeoTIFFs with CRS, affine transform, and optional NoData metadata. Rotated or south-up grids must be reprojected before use. Heights are metres, including negative terrain elevations. Building storey counts must be converted to metres before simulation.

Projected horizontal units are converted using the CRS linear-unit factor. Solar azimuth from true north is converted to grid azimuth by subtracting meridian convergence. Geographic rasters use approximate horizontal pixel dimensions at the centre latitude. One solar direction represents the entire raster.

The time string is `YYYY-MM-DD HH:MM:SS`. `--tz-offset` is the clock's offset from UTC in hours: Beijing=8, UTC=0. The terrain example uses `2018-06-15 18:00:00` with offset 8. The JAX_355 DSM example uses acquisition timestamp `20141005160138`, expressed as `2014-10-05 16:01:38` with offset 0. Its solar direction is computed from that timestamp and raster position; recorded acquisition angles are not substituted.

NaN, infinity, and NoData are invalid. The wrapper fills invalid cells with the minimum valid height during projection and restores them to 255 in the output. Missing heights are not treated as observed clear ground. Obstructions outside the supplied extent are unavailable; include a buffer when required.

The core receives a finite float32 height array, an east/south/up unit sun vector, and positive metre-scale pixel dimensions. The default height step is fully adaptive (`min_height_bin=0`); the final correction coefficient is `deduction=1.0`. A positive `--min-height-bin` enables an explicit minimum, and `--max-iterations` sets an optional cap that raises on incomplete computation.

At or below the horizon the CLI writes all valid pixels as shadow. Positive solar elevations with `vz <= min_sun_z` are unsupported and raise an error. The default cutoff `min_sun_z=0.03` corresponds to approximately 1.72°.

Outputs retain the input extent, CRS, transform, dimensions, and invalid mask. Values are 0=shadow, 1=sunlit, 255=NoData. The adjacent JSON records version, execution backend, device, coefficient, height-step settings, solar direction, grid convergence, and timing stages.
