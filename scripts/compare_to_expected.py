#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare a generated demo output with the bundled expected output."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare generated and expected sunlit/shadow rasters.")
    parser.add_argument("--generated", "--actual", dest="generated", default="outputs/sample_dem_117p5_27p3_sunlit.tif")
    parser.add_argument("--expected", default="demo_data/sample_dem_117p5_27p3_sunlit_expected.tif")
    args = parser.parse_args()

    generated = Path(args.generated)
    expected = Path(args.expected)
    if not generated.exists():
        raise FileNotFoundError(f"Generated output not found: {generated}")
    if not expected.exists():
        raise FileNotFoundError(f"Expected output not found: {expected}")

    with rasterio.open(generated) as g, rasterio.open(expected) as e:
        ga = g.read(1)
        ea = e.read(1)
        if ga.shape != ea.shape:
            raise RuntimeError(f"Shape mismatch: generated={ga.shape}, expected={ea.shape}")
        valid = (ga != 255) & (ea != 255)
        if not np.any(valid):
            raise RuntimeError("No valid pixels to compare.")
        total = int(np.sum(valid))
        match = int(np.sum(ga[valid] == ea[valid]))
        diff = total - match
        oa = match / total

    print(f"Valid pixels : {total}")
    print(f"Matched      : {match}")
    print(f"Different    : {diff}")
    print(f"OA           : {oa:.8f}")


if __name__ == "__main__":
    main()
