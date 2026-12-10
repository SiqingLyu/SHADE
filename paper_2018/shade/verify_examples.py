"""Compare source-based simulations with both archived output grids."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from shadow_demo.cli import run_single_time_shadow

def verify(backend):
    data = ROOT / 'demo_data'
    metadata = json.loads((data / 'sample_metadata.json').read_text())
    with TemporaryDirectory() as scratch:
        for sample in metadata['samples']:
            result = Path(scratch) / sample['expected_output']
            run_single_time_shadow(data / sample['input'], result,
                                   sample['recommended_datetime'], sample['recommended_tz_offset'],
                                   backend=backend)
            with rasterio.open(result) as got, rasterio.open(data / sample['expected_output']) as ref:
                assert (got.crs, got.transform, got.nodata) == (ref.crs, ref.transform, ref.nodata)
                np.testing.assert_array_equal(got.read(1), ref.read(1))
                print(sample['id'], got.shape, 'pixel-exact')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('numpy','cupy'), default='numpy')
    verify(parser.parse_args().backend)
