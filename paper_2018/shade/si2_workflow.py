"""Export the stages illustrated in Supplementary Fig. 2 for a small building scene."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from shadow_core import project_shadows_graphical
from shadow_demo.solar import sun_vector_utc

def run(target):
    heights = np.zeros((41, 41), np.float32)
    heights[12:16, 16:20] = 12
    heights[22:26, 22:28] = 24
    sun = np.asarray(sun_vector_utc(datetime(2018, 1, 15, 4, tzinfo=timezone.utc), latitude=39.9, longitude=116.4))
    envelope = project_shadows_graphical(heights, sun, 2, backend='numpy', return_envelope=True)
    mask = project_shadows_graphical(heights, sun, 2, backend='numpy')
    assert mask.any() and not mask.all()
    levels = np.array([6,12,18,24])
    np.savez_compressed(target, building_height_m=heights, demonstration_slice_levels_m=levels,
                        slice_footprints=heights[None,:,:] >= levels[:,None,None], sun_vector=sun,
                        shadow_height_envelope_m=envelope, shadow_mask=mask)
    print(f'Wrote {target}. The four displayed slices illustrate the procedure; the mask uses the full core.')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    run(p.parse_args().output)
