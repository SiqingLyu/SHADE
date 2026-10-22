"""Check dependencies and execute the CuPy projection engine."""
import sys
import numpy as np
import rasterio
import pyproj
import shadow_core

def main():
    import cupy as cp
    if shadow_core.__version__ != '0.2.0':
        raise RuntimeError('shadow_core 0.2.0 is required.')
    z = np.zeros((17, 19), np.float32)
    z[8, 9] = 12.0
    gpu = shadow_core.project_shadows_graphical(z, (0.6, 0.0, 0.8), 1.0)
    cpu = shadow_core.project_shadows_graphical(z, (0.6, 0.0, 0.8), 1.0, backend='numpy')
    np.testing.assert_array_equal(gpu, cpu)
    name = cp.cuda.runtime.getDeviceProperties(0)['name']
    if isinstance(name, bytes): name = name.decode()
    print(f'Python {sys.version.split()[0]}; shadow_core {shadow_core.__version__}; CuPy {cp.__version__}')
    print(f'GPU: {name}')
    print(f'NumPy {np.__version__}; Rasterio {rasterio.__version__}; PyProj {pyproj.__version__}')
    print('PASS: CuPy kernel execution and CPU reference agree; deduction=1.0.')

if __name__ == '__main__': main()
