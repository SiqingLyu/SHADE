# GitHub Release Checklist

Use this checklist before publishing the public demo repository.

## Private Materials Must Not Be Committed

Confirm the repository does not contain:

- `project_shadows_graphical_global_safe.py`
- `project_shadows_graphical.py`
- `private_src/`
- `shadow_core_windows_builder_private/`
- `setup.py` or `prepare_core.py` used to build the private wheel
- Core source directories for `shadow_core`
- `.pyx`, `.cu`, `.cuh`, `.cpp`, `.cxx`, `.h`, or `.hpp` implementation files
- Build intermediates that reveal the private algorithm
- Detailed pseudocode for the core projection algorithm

## Import Safety

The public code must import the core only through:

```python
from shadow_core import project_shadows_graphical
```

There must be no import from `project_shadows_graphical_global_safe`.

## Suggested Checks

Run from the repository root:

```bash
python scripts/check_environment.py
```

Search for sensitive names:

```bash
grep -R "project_shadows_graphical_global_safe" . || true
grep -R "from project_shadows_graphical_global_safe import" . || true
grep -R "private_src" . || true
grep -R "shadow_core_windows_builder_private" . || true
```

Only documentation or `.gitignore` references that explicitly say "do not commit" are acceptable.

## Demo Verification

After installing a matching private `shadow_core` wheel, run:

```bash
python run_demo.py --input demo_data/sample_dem_117p5_27p3.tif --output outputs/sample_dem_117p5_27p3_sunlit.tif --datetime "2018-06-15 18:00:00" --tz-offset 8
python scripts/compare_to_expected.py --generated outputs/sample_dem_117p5_27p3_sunlit.tif --expected demo_data/sample_dem_117p5_27p3_sunlit_expected.tif
```

Then run the DSM sample:

```bash
python run_demo.py --input demo_data/sample_dsm_jax_355.tif --output outputs/sample_dsm_jax_355_sunlit.tif --datetime "2014-10-05 16:01:38" --tz-offset 0
python scripts/compare_to_expected.py --generated outputs/sample_dsm_jax_355_sunlit.tif --expected demo_data/sample_dsm_jax_355_sunlit_expected.tif
```

## Wheel Distribution

This repository uses the following distribution method:

- Upload the wheel as a GitHub Release asset.
- Keep `wheels/*.whl` ignored in `.gitignore`.
- Do not commit wheel files into the source repository.

Alternative private distribution channels may be used for reviewers or collaborators, but wheel files should still stay out of the source repository.

## Documentation

Confirm that all public-facing documentation is in English and clearly explains:

- The repository is a public demo wrapper.
- The core algorithm source is not included.
- Users must install the private `shadow_core` wheel.
- Input raster requirements.
- Time and timezone parameter meaning.
- Output encoding.
- Release safety requirements.
