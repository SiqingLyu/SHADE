# Core API

```python
from shadow_core import __version__, project_shadows_graphical

shadow = project_shadows_graphical(
    dem, sun_vector, dx, dy=None,
    min_sun_z=0.03,
    component_eps=1e-8,
    horizontal_eps=1e-8,
    min_height_bin=0.0,
    max_iterations=None,
    return_envelope=False,
    deduction=1.0,
    backend="cupy",
    device=0,
)
```

`dem` is a non-empty, finite 2-D NumPy array of heights in metres. The CuPy backend also accepts a CuPy array and returns a NumPy result after synchronization. Input values are copied and internally shifted by their minimum; input arrays are not modified. Fill invalid cells before calling the core.

`sun_vector` is a finite unit vector with axes east, south, and up, expressed relative to the raster grid. `dx` and `dy` are positive pixel dimensions in metres. With `dy=None`, both dimensions equal `dx`.

`backend="cupy"` selects fused CUDA updates and requires CuPy, a compatible NVIDIA GPU, and NVRTC. `device` is the CUDA device index. There is no automatic fallback. `backend="numpy"` explicitly selects the CPU reference.

The adaptive height step is half the minimum of `abs(vz*dx/vx)` and `abs(vz*dy/vy)` for horizontal vector components exceeding `component_eps`. With the default `min_height_bin=0`, no fixed height floor is applied. Height samples descend from the maximum relative height. Rounded integer displacements retain the first sample of each consecutive repeated displacement. Samples without raster overlap are omitted. The final envelope subtracts `deduction * height_step`, with **deduction=1.0 by default**.

`max_iterations=None` permits the full height-sample sequence. A positive integer sets an explicit cap; exceeding it raises `RuntimeError`. Invalid geometry, non-finite values, non-unit sun vectors, and daylight vectors at or below `min_sun_z` raise errors. Near-vertical sun or a flat surface produces an empty shadow mask.

The default result is a `numpy.uint8` mask: **1=shadow, 0=sunlit**. With `return_envelope=True`, the result is the corrected relative `numpy.float32` envelope at shadowed cells and zero elsewhere. The GeoTIFF wrapper converts the mask to **0=shadow, 1=sunlit, 255=NoData**.

Version 0.2.0 preserves the height-slice sampling convention while changing the default execution engine and removing the fixed 0.5 m height floor. Results can differ from v1.0 reference files. The supplied v0.2.0 reference outputs use the new defaults.
