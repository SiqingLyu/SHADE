# Private Core API

This document defines the minimum API that the private `shadow_core` wheel must expose for the public demo.

## Import Contract

The public demo imports the core function as:

```python
from shadow_core import project_shadows_graphical
```

The installed wheel must therefore provide a Python package or extension module named `shadow_core`.

## Function Signature

The private package must expose a callable function compatible with:

```python
project_shadows_graphical(
    dem,
    sun_vector,
    dx,
    dy=None,
    *,
    min_sun_z=0.03,
    component_eps=1e-8,
    horizontal_eps=1e-8,
    min_height_bin=0.5,
    max_iterations=20000,
    return_envelope=False,
)
```

The public demo currently forwards `dem`, `sun_vector`, `dx`, `dy`, `min_sun_z`, `min_height_bin`, `max_iterations`, and `return_envelope`.

## Inputs

`dem` is a 2D NumPy array:

```python
np.ndarray, dtype=float32, shape=(rows, cols)
```

Values are height values in meters. Invalid cells are filled before calling the core and restored to `255` in the public output.

`sun_vector` is a length-3 unit vector:

```python
[vx, vy, vz]
```

Coordinate convention:

```text
x = east
y = south
z = up
```

`dx` and `dy` are pixel sizes in meters. If `dy=None`, the core should treat `dy` as equal to `dx`.

## Parameters

`min_sun_z` is a low-sun filter threshold. The public default is `0.03`.

`min_height_bin` is the minimum height discretization interval in meters. The public default is `0.5`.

`max_iterations` is a safety cap for the private core. The public default is `20000`.

`return_envelope` controls the return type:

- `False`: return a binary shadow mask.
- `True`: return the core-defined height envelope.

## Return Values

When `return_envelope=False`, return a 2D array convertible to `numpy.uint8` with:

```text
1 = shadow
0 = non-shadow / sunlit
```

The public demo converts this to:

```text
0   = shadow
1   = sunlit
255 = nodata / invalid
```

When `return_envelope=True`, return the core-defined envelope array, typically `numpy.float32`.

## Error Handling

The private core should raise clear exceptions for invalid inputs, unsupported devices, CUDA/PyTorch mismatches, memory exhaustion, invalid sun vectors, non-positive pixel sizes, and iteration safety failures.

The public demo records major runtime stages in a timing JSON file to help diagnose failures without exposing core implementation details.

## Do Not Publish

Do not include the following in the public repository:

- Core projection source code.
- Build scripts that reconstruct the wheel from private source.
- `.pyx`, `.cpp`, `.cu`, `.h`, or similar implementation files.
- Detailed pseudocode that reveals the private algorithm.
- Production scheduling or optimization scripts that expose core implementation strategy.
