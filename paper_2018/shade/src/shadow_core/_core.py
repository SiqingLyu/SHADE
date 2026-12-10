"""SHADE height-slice projection with CuPy fused CUDA updates."""
import math
import operator
import numpy as np

_CUDA_SOURCE = r'''
extern "C" __global__ void shade_offset(const float* z, float* env,
    const int n, const int rows, const int cols, const int dx, const int dy,
    const float peak, const float threshold, const float inverse) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    int r = i / cols, c = i - r * cols, sr = r + dy, sc = c + dx;
    float candidate = 0.0f;
    if (sr >= 0 && sr < rows && sc >= 0 && sc < cols) {
        float source = z[sr * cols + sc];
        if (source > threshold)
            candidate = __fsub_rn(inverse, __fsub_rn(peak, source));
    }
    env[i] = fmaxf(env[i], candidate);
}
'''
_kernel = None


def _plan(shape, peak, vector, dx, dy, min_height_bin, max_iterations,
          component_eps):
    vx, vy, vz = vector
    candidates = []
    if abs(vx) > component_eps:
        candidates.append(abs(vz * dx / vx))
    if abs(vy) > component_eps:
        candidates.append(abs(vz * dy / vy))
    if not candidates or peak < 1e-4:
        return [], 0.0
    hb = max(min(candidates) / 2.0, min_height_bin)
    if not math.isfinite(hb) or hb <= 0:
        raise ValueError('Invalid adaptive height step.')
    h, inverse = float(peak), 0.0
    shifts, previous, count = [], None, 0
    while h > 0.0:
        count += 1
        if max_iterations is not None and count > max_iterations:
            raise RuntimeError('max_iterations exceeded; increase the limit or use None.')
        old_h = h
        inverse += hb
        h -= hb
        if h == old_h:
            raise ValueError('Height step is below floating-point resolution.')
        sx = int(round((vx * h / vz) / dx))
        sy = int(round((vy * h / vz) / dy))
        if previous == (sx, sy):
            continue
        previous = (sx, sy)
        if abs(sx) < shape[1] and abs(sy) < shape[0]:
            shifts.append((sx, sy, float(h), float(inverse)))
    return shifts, hb


def _numpy_envelope(z, peak, shifts):
    raw = np.zeros_like(z, dtype=np.float32)
    rows, cols = z.shape
    for sx, sy, threshold, inverse in shifts:
        r0, r1 = max(0, -sy), min(rows, rows - sy)
        c0, c1 = max(0, -sx), min(cols, cols - sx)
        src = z[r0 + sy:r1 + sy, c0 + sx:c1 + sx]
        candidate = np.float32(inverse) - (np.float32(peak) - src)
        candidate = np.where(src > np.float32(threshold), candidate, np.float32(0))
        target = raw[r0:r1, c0:c1]
        np.maximum(target, candidate, out=target)
    return raw


def _cupy_envelope(cp, z, peak, shifts):
    global _kernel
    if _kernel is None:
        _kernel = cp.RawKernel(_CUDA_SOURCE, 'shade_offset',
                              options=('--fmad=false', '--std=c++11'))
    raw = cp.zeros_like(z, dtype=cp.float32)
    n, rows, cols = z.size, z.shape[0], z.shape[1]
    for sx, sy, threshold, inverse in shifts:
        _kernel(((n + 255) // 256,), (256,),
                (z, raw, np.int32(n), np.int32(rows), np.int32(cols),
                 np.int32(sx), np.int32(sy), np.float32(peak),
                 np.float32(threshold), np.float32(inverse)))
    return raw


def _positive(value, name, allow_zero=False):
    value = float(value)
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(name + ' must be finite and ' + ('non-negative.' if allow_zero else 'positive.'))
    return value


def project_shadows_graphical(dem, sun_vector, dx, dy=None, *,
        min_sun_z=0.03, component_eps=1e-8, horizontal_eps=1e-8,
        min_height_bin=0.0, max_iterations=None, return_envelope=False,
        deduction=1.0, backend='cupy', device=0):
    """Return a NumPy shadow mask (1=shadow) or relative height envelope.

    Heights and pixel dimensions are in metres. The unit sun vector uses
    east/south/up axes. The default backend requires a CUDA GPU and CuPy.
    backend='numpy' is an explicitly selected CPU reference implementation.
    """
    if backend not in ('cupy', 'numpy'):
        raise ValueError("backend must be 'cupy' or 'numpy'.")
    dx = _positive(dx, 'dx')
    dy = dx if dy is None else _positive(dy, 'dy')
    floor = _positive(min_height_bin, 'min_height_bin', True)
    alpha = _positive(deduction, 'deduction', True)
    eps = _positive(component_eps, 'component_eps')
    heps = _positive(horizontal_eps, 'horizontal_eps')
    cutoff = _positive(min_sun_z, 'min_sun_z', True)
    if cutoff >= 1:
        raise ValueError('min_sun_z must be below 1.')
    if max_iterations is not None:
        max_iterations = operator.index(max_iterations)
        if max_iterations < 1:
            raise ValueError('max_iterations must be a positive integer or None.')
    vector = np.asarray(sun_vector, dtype=np.float64).reshape(-1)
    if vector.size != 3 or not np.isfinite(vector).all():
        raise ValueError('sun_vector must contain three finite components.')
    norm = float(np.linalg.norm(vector))
    if abs(norm - 1.0) > 1e-6:
        raise ValueError('sun_vector must be a unit vector.')
    if vector[2] <= cutoff:
        raise ValueError('Sun vector is below min_sun_z; use a supported daylight angle.')

    cp = None
    if backend == 'cupy':
        try:
            import cupy as cp
        except ImportError as exc:
            raise RuntimeError('CuPy is required. Install one CUDA-compatible CuPy package; see README.md.') from exc
        device = operator.index(device)
        with cp.cuda.Device(device):
            z = cp.array(dem, dtype=cp.float32, order='C', copy=True)
            if z.ndim != 2 or z.size == 0 or z.size > 2147483647:
                raise ValueError('dem must be a non-empty 2-D raster with at most 2147483647 cells.')
            if not bool(cp.isfinite(z).all().item()):
                raise ValueError('dem must be finite; fill NoData before calling the core.')
            z -= cp.min(z)
            peak = float(cp.max(z).item())
            if not math.isfinite(peak):
                raise ValueError('Height range exceeds float32 capacity.')
            shifts, hb = _plan(z.shape, peak, vector, dx, dy, floor, max_iterations, eps)
            if math.hypot(vector[0], vector[1]) <= heps:
                shifts, hb = [], 0.0
            raw = _cupy_envelope(cp, z, peak, shifts)
            corrected = raw - np.float32(alpha * hb)
            mask = (corrected > z) & (corrected > 0)
            result = cp.where(mask, corrected, cp.float32(0)) if return_envelope else mask.astype(cp.uint8)
            return cp.asnumpy(result)
    z = np.array(dem, dtype=np.float32, order='C', copy=True)
    if z.ndim != 2 or z.size == 0 or z.size > 2147483647:
        raise ValueError('dem must be a non-empty 2-D raster with at most 2147483647 cells.')
    if not np.isfinite(z).all():
        raise ValueError('dem must be finite; fill NoData before calling the core.')
    z -= np.min(z)
    peak = float(np.max(z))
    if not math.isfinite(peak):
        raise ValueError('Height range exceeds float32 capacity.')
    shifts, hb = _plan(z.shape, peak, vector, dx, dy, floor, max_iterations, eps)
    if math.hypot(vector[0], vector[1]) <= heps:
        shifts, hb = [], 0.0
    raw = _numpy_envelope(z, peak, shifts)
    corrected = raw - np.float32(alpha * hb)
    mask = (corrected > z) & (corrected > 0)
    if return_envelope:
        return np.where(mask, corrected, np.float32(0))
    return mask.astype(np.uint8)
