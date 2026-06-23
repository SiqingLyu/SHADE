# Private Shadow Core Wheel Staging Directory

Wheel files are intentionally not committed to this public source repository.

Download a matching `shadow_core-*.whl` asset from the GitHub Release page or obtain it from the project owner, then place it in this directory before running the demo locally.

Example filename pattern:

```text
shadow_core-0.1.0-<python-tag>-<platform-tag>.whl
```

Install the wheel that matches your Python version and platform after downloading it:

```bash
pip install wheels/shadow_core-0.1.0-<python-tag>-<platform-tag>.whl
```

The expected package API is:

```python
from shadow_core import project_shadows_graphical
```

The wheel must expose:

```python
shadow = project_shadows_graphical(
    height_array,
    sun_vector,
    dx,
    dy=None,
    min_sun_z=0.03,
    min_height_bin=0.5,
    max_iterations=20000,
    return_envelope=False,
)
```

Do not commit wheel files, private source code, build scripts, `.pyx`, `.c`, `.cpp`, or `.cu` files to the public source repository.
