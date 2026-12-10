#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Raster IO helpers for the public shadow demo."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

OUT_NODATA = 255


def get_raster_center_lonlat(src) -> tuple[float, float]:
    """Return raster center lon/lat. Input raster must have a CRS."""

    center_row = src.height // 2
    center_col = src.width // 2
    x_center, y_center = src.xy(center_row, center_col, offset="center")

    if src.crs is None:
        raise ValueError("Input raster has no CRS; solar geometry cannot be computed.")

    if src.crs.to_epsg() == 4326:
        lon, lat = float(x_center), float(y_center)
    else:
        from pyproj import Transformer

        transformer = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
        lon, lat = transformer.transform(x_center, y_center)
        lon, lat = float(lon), float(lat)

    return lon, lat


def estimate_pixel_size_meters(src, center_lat: float) -> tuple[float, float]:
    """
    Estimate x/y pixel size in meters.

    Projected CRS: transform units are assumed to be meters.
    Geographic CRS: degree size is converted to meters at the center latitude.
    """

    transform = src.transform
    xres = abs(transform.a)
    yres = abs(transform.e)

    if src.crs is not None and src.crs.is_projected:
        _, factor = src.crs.linear_units_factor
        return float(xres * factor), float(yres * factor)

    lat_rad = math.radians(center_lat)
    meters_per_degree_lat = (
        111132.92
        - 559.82 * math.cos(2 * lat_rad)
        + 1.175 * math.cos(4 * lat_rad)
        - 0.0023 * math.cos(6 * lat_rad)
    )
    meters_per_degree_lon = (
        111412.84 * math.cos(lat_rad)
        - 93.5 * math.cos(3 * lat_rad)
        + 0.118 * math.cos(5 * lat_rad)
    )

    return float(xres * meters_per_degree_lon), float(yres * meters_per_degree_lat)


def read_height_raster(src) -> tuple[np.ndarray, np.ndarray]:
    """
    Read a single-band DEM/building-height raster.

    Returns:
        height_array: float32 2-D array. Invalid cells are filled with the finite
            minimum of valid cells before calling the core algorithm.
        valid_mask: bool 2-D array. True means valid input/output cell.
    """

    if src.count != 1:
        raise ValueError('Input must have exactly one band.')
    if src.crs is None:
        raise ValueError('Input must have CRS metadata.')
    t = src.transform
    if t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
        raise ValueError('Input must use a north-up grid; reproject rotated or south-up rasters.')
    arr = src.read(1).astype(np.float32)
    valid = src.read_masks(1) > 0

    if src.nodata is not None:
        valid &= arr != src.nodata

    valid &= np.isfinite(arr)
    if not np.any(valid):
        raise RuntimeError("Input raster has no valid cells.")

    fill_value = float(np.nanmin(arr[valid]))
    arr[~valid] = fill_value
    return arr, valid


def save_sunlit_tif(out_path: str | Path, sunlit: np.ndarray, valid_mask: np.ndarray, src_profile: dict) -> None:
    """
    Save a sunlit/shadow binary GeoTIFF.

    Output coding:
        0   = shadow
        1   = sunlit
        255 = nodata / invalid
    """

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    out = np.full(sunlit.shape, OUT_NODATA, dtype=np.uint8)
    out[valid_mask] = sunlit[valid_mask].astype(np.uint8)

    profile = src_profile.copy()
    profile.update(
        dtype="uint8",
        count=1,
        nodata=OUT_NODATA,
        compress="deflate",
        BIGTIFF="IF_SAFER",
    )

    import rasterio

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(out, 1)
