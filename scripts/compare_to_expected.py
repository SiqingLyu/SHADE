"""Require exact raster geometry, validity masks, and pixel values."""
import argparse
import numpy as np
import rasterio

def compare(generated, expected):
    with rasterio.open(generated) as g, rasterio.open(expected) as e:
        if g.shape != e.shape or g.crs != e.crs or g.transform != e.transform:
            raise RuntimeError('Raster geometry differs from the reference.')
        ga, ea = g.read(1), e.read(1)
        if not np.isin(ga, [0, 1, 255]).all():
            raise RuntimeError('Generated raster has invalid output values.')
        if not np.array_equal(g.read_masks(1), e.read_masks(1)):
            raise RuntimeError('Raster validity masks differ.')
        diff = int(np.count_nonzero(ga != ea))
        if diff: raise RuntimeError(f'{diff} pixels differ from the reference.')
        print(f'PASS: {int(np.count_nonzero(ea != 255))} valid pixels; 0 differences.')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generated', '--actual', dest='generated', required=True)
    p.add_argument('--expected', required=True)
    a = p.parse_args()
    compare(a.generated, a.expected)

if __name__ == '__main__': main()
