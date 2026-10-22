"""Check the binary API, validation rules, and height-slice regression fixtures."""
import argparse
from pathlib import Path
import numpy as np
from shadow_core import __version__, project_shadows_graphical


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['numpy', 'cupy'], default='cupy')
    a = p.parse_args()
    assert __version__ == '0.2.0'
    count = 0
    path = Path(__file__).resolve().parents[1] / 'demo_data/core_regression.npz'
    with np.load(path, allow_pickle=False) as fixtures:
        dx, dy = fixtures['pixel_size_m']
        for z, v, mask, expected_envelope in zip(fixtures['heights'], fixtures['sun_vectors'],
                fixtures['masks'], fixtures['envelopes']):
            before = z.copy()
            actual = project_shadows_graphical(z, v, dx, dy, backend=a.backend)
            np.testing.assert_array_equal(actual, mask)
            np.testing.assert_array_equal(z, before)
            envelope = project_shadows_graphical(z, v, dx, dy, backend=a.backend, return_envelope=True)
            np.testing.assert_array_equal(envelope, expected_envelope)
            np.testing.assert_array_equal(actual, (envelope > 0).astype(np.uint8))
            count += 1
    z = np.zeros((17, 19), np.float32); z[8, 9] = 12.
    try:
        project_shadows_graphical(z, (0.6, 0., 0.8), 1., max_iterations=1, backend=a.backend)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Iteration cap did not fail.')
    for kw in [dict(dx=0.), dict(deduction=-1.), dict(sun_vector=(1.,1.,1.)),
               dict(dem=np.full((3, 3), np.nan)), dict(sun_vector=(0.,1.,0.))]:
        args = dict(dem=z, sun_vector=(0.6,0.,0.8), dx=1., backend=a.backend)
        args.update(kw)
        try:
            project_shadows_graphical(**args)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid input was accepted.')
    print(f'PASS: {count} numerical cases and binary API validation; backend={a.backend}; deduction=1.0.')


if __name__ == '__main__':
    main()
