#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check whether the public dependencies and the private core are available."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
src_dir = repo_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

MODULES = ["numpy", "rasterio", "pyproj", "torch"]

print("Python:", sys.version.replace("\n", " "))
for name in MODULES:
    try:
        mod = importlib.import_module(name)
        print(f"[OK] {name}: {getattr(mod, '__version__', 'unknown')}")
        if name == "torch":
            cuda_available = bool(mod.cuda.is_available())
            print(f"     torch CUDA visible: {cuda_available}")
            if cuda_available:
                print(f"     CUDA device count : {mod.cuda.device_count()}")
    except Exception as exc:
        print(f"[FAIL] {name}: {exc}")

try:
    from shadow_demo.core_interface import get_projector
    projector = get_projector()
    print(f"[OK] shadow_core.project_shadows_graphical: {projector}")
except Exception as exc:
    print("[WARN] private shadow core is not ready:")
    print(exc)
    print("Download a matching shadow_core-*.whl from GitHub Release, place it in wheels/, then install it:")
    print("  pip install wheels/shadow_core-0.1.0-<python-tag>-<platform-tag>.whl")
