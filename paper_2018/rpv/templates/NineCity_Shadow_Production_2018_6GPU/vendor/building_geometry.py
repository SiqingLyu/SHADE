"""Grid helpers copied verbatim from the historical pure Building v2 script."""
from __future__ import annotations
import math
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, List
import numpy as np
import rasterio
from rasterio.transform import Affine, from_origin
WGS84 = 'EPSG:4326'


@dataclass(frozen=True)
class GridSpec:
    bounds: Tuple[float, float, float, float]
    transform: Affine
    width: int
    height: int
    xres_deg: float
    yres_deg: float
    xres_m: float
    yres_m: float
    crs: str = WGS84


def meters_per_degree_lat(lat_deg: float) -> float:
    lat = math.radians(lat_deg)
    return 111132.92 - 559.82 * math.cos(2 * lat) + 1.175 * math.cos(4 * lat) - 0.0023 * math.cos(6 * lat)


def meters_per_degree_lon(lat_deg: float) -> float:
    lat = math.radians(lat_deg)
    return 111412.84 * math.cos(lat) - 93.5 * math.cos(3 * lat) + 0.118 * math.cos(5 * lat)


def make_approx_10m_wgs84_grid(bounds: Tuple[float, float, float, float], res_m: float) -> GridSpec:
    xmin, ymin, xmax, ymax = bounds
    lat_c = (ymin + ymax) / 2.0
    mpd_lon = max(1e-9, abs(meters_per_degree_lon(lat_c)))
    mpd_lat = max(1e-9, abs(meters_per_degree_lat(lat_c)))
    xres_deg = res_m / mpd_lon
    yres_deg = res_m / mpd_lat
    width = int(math.ceil((xmax - xmin) / xres_deg))
    height = int(math.ceil((ymax - ymin) / yres_deg))
    transform = from_origin(xmin, ymax, xres_deg, yres_deg)
    return GridSpec(bounds, transform, width, height, xres_deg, yres_deg, xres_deg * mpd_lon, yres_deg * mpd_lat, WGS84)


def grid_from_raster(path: Path) -> GridSpec:
    with rasterio.open(path) as src:
        b = src.bounds
        transform = src.transform
        xres_deg = abs(float(transform.a))
        yres_deg = abs(float(transform.e))
        lat_c = (float(b.bottom) + float(b.top)) / 2.0
        xres_m = xres_deg * max(1e-9, abs(meters_per_degree_lon(lat_c)))
        yres_m = yres_deg * max(1e-9, abs(meters_per_degree_lat(lat_c)))
        crs = str(src.crs or WGS84)
        return GridSpec(
            bounds=(float(b.left), float(b.bottom), float(b.right), float(b.top)),
            transform=transform,
            width=int(src.width),
            height=int(src.height),
            xres_deg=xres_deg,
            yres_deg=yres_deg,
            xres_m=xres_m,
            yres_m=yres_m,
            crs=crs,
        )


def intersects(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or ax0 >= bx1 or ay1 <= by0 or ay0 >= by1)


def patch_start_range(bounds: Tuple[float, float, float, float], step: float = 0.5) -> List[Tuple[float, float]]:
    xmin, ymin, xmax, ymax = bounds
    ix0 = math.floor(xmin / step)
    ix1 = math.ceil(xmax / step) - 1
    iy0 = math.floor(ymin / step)
    iy1 = math.ceil(ymax / step) - 1
    out: List[Tuple[float, float]] = []
    for iy in range(int(iy0), int(iy1) + 1):
        lat = round(iy * step, 1)
        for ix in range(int(ix0), int(ix1) + 1):
            lon = round(ix * step, 1)
            pb = (lon, lat, lon + 0.5, lat + 0.5)
            if intersects(bounds, pb):
                out.append((lon, lat))
    return out


def compact_building_height_uint8(height_m: np.ndarray, max_height_m: float = 255.0) -> np.ndarray:
    h0 = np.asarray(height_m)
    valid = np.isfinite(h0) & (h0 > 0)
    out = np.zeros(h0.shape, dtype=np.uint8)
    if not np.any(valid):
        return out
    h = np.rint(h0[valid].astype(np.float32, copy=False))
    h[h < 1] = 1
    h[h > max_height_m] = max_height_m
    out[valid] = h.astype(np.uint8)
    return out
