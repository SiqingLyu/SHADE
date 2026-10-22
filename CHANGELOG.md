# Changes

## v0.2.0

- Use a CuPy fused CUDA kernel for shadow-envelope updates, with explicit float32 subtraction order.
- Apply solar-direction-dependent height sampling without a fixed minimum step by default.
- Retain a default final deduction coefficient of **1.0**.
- Provide an explicit NumPy CPU reference backend; CUDA errors do not trigger an automatic fallback.
- Remove the PyTorch dependency from the projection engine.
- Reject incomplete computations when an iteration cap is exceeded.
- Correct projected-grid solar azimuth for meridian convergence and convert horizontal units to metres.
- Update the DEM and DSM reference rasters and automated example verification.
- Provide compiled Python 3.11 wheels for Windows and Linux x86-64.
