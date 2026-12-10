#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Timing and filename-tag helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .solar import parse_input_datetime_naive


def coord_tag(value: float, prefix: str, decimals: int = 6) -> str:
    """Convert lon/lat to a safe filename tag."""

    sign = "m" if float(value) < 0 else "p"
    number = f"{abs(float(value)):0{3 + decimals + 1}.{decimals}f}".replace(".", "p")
    return f"{prefix}_{sign}{number}"


def tz_tag(tz_offset: float) -> str:
    """Convert timezone offset to a filename tag."""

    sign = "p" if float(tz_offset) >= 0 else "m"
    value = f"{abs(float(tz_offset)):.2f}".rstrip("0").rstrip(".").replace(".", "p")
    return f"UTC{sign}{value}"


def datetime_tag(datetime_str: str) -> str:
    """Convert input datetime to YYYYMMDD_HHMMSS tag."""

    return parse_input_datetime_naive(datetime_str).strftime("%Y%m%d_%H%M%S")


def build_timing_json_path(
    output_tif: Path,
    lon: float,
    lat: float,
    datetime_str: str,
    tz_offset: float,
    timing_dir: Optional[str] = None,
) -> Path:
    """Build timing JSON path from center lon/lat and input clock time."""

    out_dir = Path(timing_dir) if timing_dir else output_tif.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "timing_{lon}_{lat}_{dt}_{tz}.json".format(
        lon=coord_tag(lon, "lon"),
        lat=coord_tag(lat, "lat"),
        dt=datetime_tag(datetime_str),
        tz=tz_tag(tz_offset),
    )
    return out_dir / name


def write_json(path: str | Path, payload: dict) -> None:
    """Write a JSON file with UTF-8 encoding."""

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
