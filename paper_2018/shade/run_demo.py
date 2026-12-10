#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repository-root entry script for the shadow demo."""

from __future__ import annotations

from pathlib import Path
import sys

# Allow running directly from a cloned repository without pip install -e .
repo_root = Path(__file__).resolve().parent
src_dir = repo_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from shadow_demo.cli import main


if __name__ == "__main__":
    main()
