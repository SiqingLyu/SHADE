# -*- coding: utf-8 -*-
"""
National building-shadow validation: pybdshadow versus SHADE slicing over a central 10 km × 10 km crop per city, with configurable output resolution. v14: embedded solar_utc, single-city single-time test, multi-resolution evaluation, Shapefile outputs and per-building pybdshadow fallback.

Scope:
1) Building vector files may be irregularly nested under one root directory, for example:
   Validation/Shps/<city>/<city>.shp
   shp/gpkg/geojson/json files are searched recursively.
2) The input field Floor is converted to height = Floor × 3, used as the building height for both pybdshadow and SHADE.
3) Each city is cropped to 10 km × 10 km around the centre of its building vectors for simulation and evaluation.
4) Default times are 09:00–15:00 local time on 15 March, June, September and December (4 × 7 = 28 times per city).
5) --test-one runs one time for one city for debugging.
6) Multi-resolution output: --resolution may be 2.5, 5, 10, etc.; pybdshadow, SHADE and confusion maps are evaluated at that resolution, and file names use the 2p5m/5m/10m suffix automatically.

Output encoding:
- height_from_Floor_x*_{res}.tif      : building height; 0 = non-building/ground (valid); NoData = -9999
- building_footprint_{res}.tif       : 1 = building, 0 = non-building; no NoData
- pybdshadow_shadow_ground_{res}.tif : 1 = ground shadow, 0 = non-shadow; no NoData
- pybdshadow_shadow_roof_{res}.tif   : 1 = roof shadow, 0 = non-shadow; no NoData
- pybdshadow_shadow_all_{res}.tif    : 1 = ground or roof shadow, 0 = non-shadow; no NoData; diagnostic only
- pybdshadow_shadow_topdown_{res}.tif: 1 = shadow visible from above, 0 = non-shadow; ground shadow outside buildings and roof shadow on buildings; no NoData; default reference
- ours_sunlit_{res}.tif              : 1 = sunlit, 0 = shadow; no NoData; ShadowCover encoding
- ours_shadow_{res}.tif              : 1 = shadow, 0 = non-shadow; no NoData; used for evaluation
- confusion_{res}.tif                : 0 = TN, 1 = TP, 2 = FP (SHADE-only shadow), 3 = FN (pybdshadow-only shadow), 255 = invalid
{res} follows --resolution, e.g. 2.5 m -> 2p5m, 10 m -> 10m.

Version notes:
v10: the sun-vector functions of solar_utc.py are embedded; SHADE slicing no longer depends on python_dem_shadows.solar_utc.
v11: --test-one mode; output/evaluation resolution is controlled by --resolution only.
v12: intermediate vector outputs are ESRI Shapefiles (.shp) for ArcMap compatibility; GPKG remains a supported input format.
v13: --pybdshadow-mode per-building calls pybdshadow per building and writes a status table for diagnosing missing buildings.
v14: --pybdshadow-ensure-every-building uses a geometric projection fallback for buildings where pybdshadow returns empty/fails, marked fallback_manual in the status table.
With roof=True, pybdshadow may return both ground and roof shadows, and with include_building=True the building outlines may also be merged.
To keep buildings and roof shadows separate from ground shadows, include_building=False is used and ground, roof and all reference shadows are split by the type/height fields.
The default reference is topdown. Since v9, ground and roof shadows are not combined by union: ground shadow applies outside buildings; inside building footprints pixels are non-shadow unless marked by roof shadow. For 1 = shadow:
    topdown_shadow = where(building_footprint == 1, roof_shadow, ground_shadow)
Equivalently for 1 = sunlit, 0 = shadow: py_ground outside buildings; inside buildings no shadow except py_roof. Roof shadow and raw all shadow are kept as diagnostics.

Dependencies:
    conda install -c conda-forge geopandas rasterio shapely pyproj pandas numpy tqdm openpyxl -y
    pip install pybdshadow torch

Linux example:
    python national_62city_center10km_pybdshadow_ours_eval_v12_shp_outputs.py \
      --input-root Validation/Shps \
      --out-root Validation/Pybdshadow_Ours_62city_center10km \
      --floor-field Floor \
      --floor-height-m 3 \
      --year 2022 \
      --months 3,6,9,12 \
      --hours 9-15 \
      --local-tz Asia/Shanghai \
      --device cuda \
      --skip-existing

Single-city test:
    python national_62city_center10km_pybdshadow_ours_eval_v12_shp_outputs.py \
      --input-root Validation/Shps \
      --out-root Validation/Pybdshadow_Ours_test \
      --test-one \
      --test-month 3 \
      --test-hour 9 \
      --resolution 2.5 \
      --tile-size 1000 \
      --tile-overlap 512 \
      --device cuda
"""

import argparse
import json
import math
import os
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

import geopandas as gpd
from shapely.geometry import box, Polygon, MultiPolygon, GeometryCollection
from shapely.affinity import translate as shapely_translate
from shapely.ops import unary_union

# Shapely version compatibility:
# - Shapely >= 1.8/2.0 usually provides shapely.validation.make_valid
# - older versions lack make_valid; buffer(0) is used as a geometry-repair fallback
try:
    from shapely.validation import make_valid as _shapely_make_valid
except Exception:  # older shapely fallback
    _shapely_make_valid = None

try:
    from shapely import set_precision
except Exception:  # shapely < 2.0 fallback
    set_precision = None

def make_valid_geom(geom):
    if geom is None:
        return None
    try:
        if _shapely_make_valid is not None:
            return _shapely_make_valid(geom)
        return geom.buffer(0)
    except Exception:
        try:
            return geom.buffer(0)
        except Exception:
            return geom

import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.enums import MergeAlg
from rasterio.crs import CRS

import torch

try:
    import pybdshadow
except Exception as exc:  # pragma: no cover
    pybdshadow = None
    PYBDSHADOW_IMPORT_ERROR = exc
else:
    PYBDSHADOW_IMPORT_ERROR = None

# =============================================================================
# Embedded solar-vector utilities
# =============================================================================
# v10 change:
# The original script imported python_dem_shadows.solar_utc here.  In some
# environments that external package/module is not available, which makes the
# workflow stop after pybdshadow finishes but before ours shadow slicing starts.
# The UTC solar-vector code is embedded below so this script is self-contained
# for the sun-vector calculation.
from numpy import sin, cos, tan, arcsin
from datetime import timezone

SECONDS_PER_DAY = 86400.0
JD_UNIX_EPOCH = 2440587.5


def to_juliandate_utc(dt):
    """Convert a timezone-aware datetime to Julian date in UTC."""
    if dt.tzinfo is None:
        raise ValueError(
            "datetime must be timezone-aware. "
            "Use timezone.utc for UTC time, or provide local timezone explicitly."
        )

    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.timestamp() / SECONDS_PER_DAY + JD_UNIX_EPOCH


def to_juliandate_from_local_clock(dt_local, timezone_offset):
    """Convert local clock time to Julian date using an explicit UTC offset."""
    if dt_local.tzinfo is not None:
        raise ValueError(
            "dt_local should be naive local clock time here. "
            "If it already has tzinfo, use to_juliandate_utc(dt_local)."
        )

    dt_fake_utc = dt_local.replace(tzinfo=timezone.utc)
    jd_local_clock = dt_fake_utc.timestamp() / SECONDS_PER_DAY + JD_UNIX_EPOCH
    return jd_local_clock - np.asarray(timezone_offset, dtype=np.float64) / 24.0


def sun_vector_utc(dt_utc, latitude, longitude):
    """
    Calculate sun unit vector for a ground point using UTC time.

    Coordinate convention is consistent with the original script:
    x = east, y = south, z = up.
    """
    jd = to_juliandate_utc(dt_utc)
    return sun_vector_from_jd_utc(jd, latitude, longitude)


def sun_vector_local(dt_local, latitude, longitude, timezone_offset):
    """Calculate sun unit vector from local clock time and explicit UTC offset."""
    jd = to_juliandate_from_local_clock(dt_local, timezone_offset)
    return sun_vector_from_jd_utc(jd, latitude, longitude)


def sun_vector_from_jd_utc(julian_date, latitude, longitude):
    """Calculate sun unit vector from UTC Julian date."""
    omega_r = _hour_angle_utc(julian_date, longitude)
    delta_r = np.deg2rad(sun_declination(julian_date))
    lambda_r = np.deg2rad(latitude)

    svx = -sin(omega_r) * cos(delta_r)
    svy = (
        sin(lambda_r) * cos(omega_r) * cos(delta_r)
        - cos(lambda_r) * sin(delta_r)
    )
    svz = (
        cos(lambda_r) * cos(omega_r) * cos(delta_r)
        + sin(lambda_r) * sin(delta_r)
    )

    return np.stack([svx, svy, svz], axis=-1)


def _hour_angle_utc(julian_date, longitude):
    """Solar hour angle using UTC time and longitude."""
    hour_utc = ((julian_date - np.floor(julian_date)) * 24.0 + 12.0) % 24.0
    time_offset = _equation_of_time(julian_date)  # minutes

    true_solar_time = hour_utc + np.asarray(longitude) / 15.0 + time_offset / 60.0
    true_solar_time = true_solar_time % 24.0

    omega_deg = 15.0 * (true_solar_time - 12.0)
    omega_r = np.deg2rad(omega_deg)
    omega_r = (omega_r + np.pi) % (2.0 * np.pi) - np.pi
    return omega_r


def sun_declination(julian_date):
    """Compute solar declination in degrees."""
    jdc = (julian_date - 2451545.0) / 36525.0

    sec = 21.448 - jdc * (46.8150 + jdc * (0.00059 - jdc * 0.001813))
    e0 = 23.0 + (26.0 + sec / 60.0) / 60.0
    oblcorr = e0 + 0.00256 * cos(np.deg2rad(125.04 - 1934.136 * jdc))

    l0 = 280.46646 + jdc * (36000.76983 + jdc * 0.0003032)
    l0 = l0 % 360.0

    gmas = 357.52911 + jdc * (35999.05029 - 0.0001537 * jdc)
    gmas = np.deg2rad(gmas)

    seqcent = (
        sin(gmas) * (1.914602 - jdc * (0.004817 + 0.000014 * jdc))
        + sin(2.0 * gmas) * (0.019993 - 0.000101 * jdc)
        + sin(3.0 * gmas) * 0.000289
    )

    suntl = l0 + seqcent
    sal = suntl - 0.00569 - 0.00478 * sin(np.deg2rad(125.04 - 1934.136 * jdc))
    delta = arcsin(sin(np.deg2rad(oblcorr)) * sin(np.deg2rad(sal)))
    return np.rad2deg(delta)


def _equation_of_time(julian_date):
    """Calculate equation of time, in minutes."""
    jdc = (julian_date - 2451545.0) / 36525.0

    sec = 21.448 - jdc * (46.8150 + jdc * (0.00059 - jdc * 0.001813))
    e0 = 23.0 + (26.0 + sec / 60.0) / 60.0
    oblcorr = e0 + 0.00256 * cos(np.deg2rad(125.04 - 1934.136 * jdc))

    l0 = 280.46646 + jdc * (36000.76983 + jdc * 0.0003032)
    l0 = l0 % 360.0

    gmas = 357.52911 + jdc * (35999.05029 - 0.0001537 * jdc)
    gmas = np.deg2rad(gmas)

    ecc = 0.016708634 - jdc * (0.000042037 + 0.0000001267 * jdc)
    y = tan(np.deg2rad(oblcorr) / 2.0) ** 2
    rl0 = np.deg2rad(l0)

    eq_time = (
        y * sin(2.0 * rl0)
        - 2.0 * ecc * sin(gmas)
        + 4.0 * ecc * y * sin(gmas) * cos(2.0 * rl0)
        - 0.5 * y * y * sin(4.0 * rl0)
        - 1.25 * ecc * ecc * sin(2.0 * gmas)
    )
    return np.rad2deg(eq_time) * 4.0


# =============================================================================
# Containers
# =============================================================================
@dataclass
class CityVector:
    city: str
    path: Path
    layer: Optional[str] = None


@dataclass
class GridSpec:
    crs: CRS
    transform: rasterio.Affine
    width: int
    height: int
    bounds: Tuple[float, float, float, float]  # left, bottom, right, top, in projected CRS
    resolution: float


# =============================================================================
# Basic utilities
# =============================================================================
def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_name(name: str) -> str:
    s = str(name).strip()
    s = re.sub(r"[\\/:*?\"<>|\s]+", "_", s)
    s = s.strip("._-")
    return s[:160] if len(s) > 160 else (s or "unknown")


def resolution_tag(resolution: float) -> str:
    """Return a filename-safe resolution tag, e.g. 10 -> 10m, 2.5 -> 2p5m."""
    value = float(resolution)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"resolution must be a positive finite number, got {resolution!r}")
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value))}m"
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text.replace(".", "p") + "m"


def parse_int_list(text: str, lo: int, hi: int, name: str) -> List[int]:
    """Parse '3,6,9,12', '9-15', or '9'."""
    text = str(text).strip()
    vals: List[int] = []
    if not text:
        raise ValueError(f"Empty {name}")
    for part in re.split(r"[,;\s]+", text):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            vals.extend(list(range(int(a), int(b) + 1)))
        else:
            vals.append(int(part))
    vals = sorted(set(vals))
    bad = [v for v in vals if v < lo or v > hi]
    if bad:
        raise ValueError(f"Invalid {name}: {bad}; expected [{lo}, {hi}]")
    return vals


def infer_city_name(path: Path, input_root: Path) -> str:
    """Infer a stable city name from irregular nested paths.

    The file name is preferred; if it is a short pinyin/English name and the parent directory name is Chinese, both are combined to avoid ambiguity.
    """
    stem = path.stem
    try:
        rel = path.relative_to(input_root)
        parents = list(rel.parts[:-1])
    except Exception:
        parents = list(path.parts[:-1])

    # filter directory keywords that are not city names
    generic_tokens = ["建筑", "轮廓", "数据", "模型", "shp", "shps", "vector", "vectors", "building"]
    parent_candidates = []
    for p in parents[::-1]:
        pp = str(p)
        if not pp or pp.startswith("."):
            continue
        if any(tok.lower() in pp.lower() for tok in generic_tokens):
            continue
        parent_candidates.append(pp)

    parent = parent_candidates[0] if parent_candidates else ""
    # if stem is mainly ASCII and parent is Chinese, use parent_stem so that such files remain identifiable
    stem_ascii = all(ord(ch) < 128 for ch in stem)
    parent_has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in parent)
    if stem_ascii and parent_has_cjk:
        return safe_name(f"{parent}_{stem}")
    return safe_name(stem)


def is_probably_output_vector(path: Path) -> bool:
    low = str(path).lower()
    bad_tokens = [
        "pybdshadow", "shadow", "ours", "evaluation", "eval", "confusion",
        "clipped_buildings", "crop_boundary", "center10km", "output", "result"
    ]
    return any(tok in low for tok in bad_tokens)


def discover_city_vectors(input_root: Path, vector_list_csv: Optional[Path], layer: Optional[str]) -> List[CityVector]:
    if vector_list_csv is not None:
        df = pd.read_csv(vector_list_csv)
        lower = {c.lower(): c for c in df.columns}
        file_col = lower.get("file") or lower.get("path") or lower.get("filepath") or lower.get("vector")
        city_col = lower.get("city") or lower.get("city_name") or lower.get("name")
        layer_col = lower.get("layer")
        if file_col is None:
            raise ValueError("--vector-list-csv must contain a file/path/filepath/vector column.")
        out: List[CityVector] = []
        for _, row in df.iterrows():
            p = Path(str(row[file_col]))
            if not p.is_absolute():
                p = input_root / p
            city = str(row[city_col]) if city_col else infer_city_name(p, input_root)
            lyr = str(row[layer_col]) if layer_col and pd.notna(row[layer_col]) else layer
            out.append(CityVector(city=safe_name(city), path=p, layer=lyr))
        return out

    exts = {".shp", ".gpkg", ".geojson", ".json"}
    paths = [p for p in sorted(input_root.rglob("*")) if p.suffix.lower() in exts]
    paths = [p for p in paths if not is_probably_output_vector(p)]
    return [CityVector(city=infer_city_name(p, input_root), path=p, layer=layer) for p in paths]


def find_field_case_insensitive(gdf: gpd.GeoDataFrame, field: str) -> str:
    if field in gdf.columns:
        return field
    target = field.lower()
    for c in gdf.columns:
        if str(c).lower() == target:
            return c
    raise ValueError(f"Field '{field}' not found. Existing columns={list(gdf.columns)}")


# =============================================================================
# Vector reading, height construction and center crop
# =============================================================================
def safe_explode_gdf(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """GeoPandas-version-safe explode for MultiPolygon / GeometryCollection outputs."""
    if gdf.empty:
        return gdf
    try:
        return gdf.explode(index_parts=False).reset_index(drop=True)
    except TypeError:  # older geopandas has no index_parts
        return gdf.explode().reset_index(drop=True)


def valid_geom_mask(gdf: gpd.GeoDataFrame) -> pd.Series:
    """GeoPandas-version-safe valid geometry mask.

    Avoids GeoSeries.notna() warnings on empty geometries in newer GeoPandas.
    """
    geom = gdf.geometry
    return (~geom.isna()) & (~geom.is_empty)


def keep_polygon_only(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """pybdshadow internally expects Polygon-like geometries with .exterior.

    Some city files or clipping operations produce MultiPolygon/GeometryCollection.
    After safe_explode_gdf(), keep only simple Polygon geometries to avoid:
    AttributeError: 'MultiPolygon' object has no attribute 'exterior'.
    """
    if gdf.empty:
        return gdf
    gdf = gdf[valid_geom_mask(gdf)].copy()
    if gdf.empty:
        return gdf
    # First explode multipart geometries. GeometryCollection is also split by most GeoPandas versions.
    gdf = safe_explode_gdf(gdf)
    gdf = gdf[valid_geom_mask(gdf)].copy()
    if gdf.empty:
        return gdf
    # Some repair/buffer operations can still return MultiPolygon; explode once more after repair.
    non_poly = ~gdf.geometry.geom_type.isin(["Polygon"])
    if bool(non_poly.any()):
        gdf = safe_explode_gdf(gdf)
    gdf = gdf[valid_geom_mask(gdf)].copy()
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon"])].copy()
    return gdf.reset_index(drop=True)


def clean_geometries(gdf: gpd.GeoDataFrame, precision: float, explode_multipart: bool) -> gpd.GeoDataFrame:
    gdf = gdf[(~gdf.geometry.isna())].copy()
    gdf["geometry"] = gdf.geometry.apply(make_valid_geom)
    gdf = gdf[valid_geom_mask(gdf)].copy()
    if explode_multipart:
        gdf = keep_polygon_only(gdf)
    if set_precision is not None and precision is not None and precision > 0:
        gdf["geometry"] = gdf.geometry.apply(lambda geom: set_precision(geom, precision) if geom is not None else geom)
    # buffer(0) can convert invalid Polygon to MultiPolygon, so polygonize/explode again afterwards.
    gdf["geometry"] = gdf.geometry.apply(lambda geom: geom.buffer(0) if geom is not None else geom)
    gdf = gdf[valid_geom_mask(gdf)].copy()
    if explode_multipart:
        gdf = keep_polygon_only(gdf)
    return gdf.reset_index(drop=True)


def read_full_city_buildings(
    city_vec: CityVector,
    floor_field: str,
    floor_height_m: float,
    input_crs_if_missing: str,
    geometry_precision: float,
    explode_multipart: bool,
) -> gpd.GeoDataFrame:
    if city_vec.layer:
        gdf = gpd.read_file(city_vec.path, layer=city_vec.layer)
    else:
        gdf = gpd.read_file(city_vec.path)

    # Some Shapefiles carry duplicated attribute names after DBF truncation or previous processing.
    # Pandas/GeoPandas operations used by pybdshadow may fail on duplicated columns,
    # so keep the first occurrence immediately after reading.
    gdf = gdf.loc[:, ~gdf.columns.duplicated()].copy()

    if gdf.empty:
        raise ValueError(f"Empty vector file: {city_vec.path}")
    if gdf.crs is None:
        warnings.warn(f"{city_vec.path} has no CRS. Use --input-crs-if-missing={input_crs_if_missing}.")
        gdf = gdf.set_crs(input_crs_if_missing)

    real_floor_field = find_field_case_insensitive(gdf, floor_field)
    gdf["Floor"] = pd.to_numeric(gdf[real_floor_field], errors="coerce")
    gdf["height"] = gdf["Floor"] * float(floor_height_m)
    gdf = gdf[np.isfinite(gdf["height"].values) & (gdf["height"].values > 0)].copy()
    if gdf.empty:
        raise ValueError(f"No valid features after Floor/height filtering: {city_vec.path}")

    gdf = clean_geometries(gdf, precision=geometry_precision, explode_multipart=explode_multipart)
    if gdf.empty:
        raise ValueError(f"No valid geometries after cleaning: {city_vec.path}")

    if "building_id" not in gdf.columns:
        gdf["building_id"] = np.arange(1, len(gdf) + 1, dtype=np.int64)

    # convert to WGS84 as pybdshadow input and basis for UTM estimation
    if str(gdf.crs).upper() not in ["EPSG:4326", "WGS84"]:
        gdf = gdf.to_crs("EPSG:4326")
    else:
        gdf = gdf.set_crs("EPSG:4326", allow_override=True)

    keep = ["building_id", "Floor", "height", "geometry"]
    return gdf[keep].copy()


def estimate_projected_crs(buildings_wgs84: gpd.GeoDataFrame, fallback_epsg: str = "EPSG:3857") -> CRS:
    try:
        crs = buildings_wgs84.estimate_utm_crs()
        if crs is not None:
            return CRS.from_user_input(crs)
    except Exception:
        pass
    return CRS.from_user_input(fallback_epsg)


def center_from_projected_bounds(gdf_proj: gpd.GeoDataFrame) -> Tuple[float, float]:
    b = gdf_proj.total_bounds
    return float((b[0] + b[2]) / 2.0), float((b[1] + b[3]) / 2.0)


def centroid_lonlat(gdf_wgs84: gpd.GeoDataFrame) -> Tuple[float, float]:
    b = gdf_wgs84.total_bounds
    return float((b[0] + b[2]) / 2.0), float((b[1] + b[3]) / 2.0)


def make_center_crop_and_grid(
    full_buildings_wgs84: gpd.GeoDataFrame,
    target_crs: CRS,
    crop_size_m: float,
    resolution: float,
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, GridSpec, Tuple[float, float]]:
    """Return clipped buildings in WGS84/projected CRS and a fixed square grid."""
    bproj = full_buildings_wgs84.to_crs(target_crs).copy()
    cx, cy = center_from_projected_bounds(bproj)
    half = float(crop_size_m) / 2.0
    left, bottom, right, top = cx - half, cy - half, cx + half, cy + half
    crop_geom = box(left, bottom, right, top)

    # Fast bbox prefilter before exact clip.
    bproj_sub = bproj.cx[left:right, bottom:top].copy()
    if bproj_sub.empty:
        raise ValueError("No buildings inside the center crop bbox.")
    crop_gdf = gpd.GeoDataFrame({"geometry": [crop_geom]}, crs=target_crs)
    try:
        bproj_clip = gpd.clip(bproj_sub, crop_gdf)
    except Exception:
        bproj_clip = bproj_sub[bproj_sub.intersects(crop_geom)].copy()
        bproj_clip["geometry"] = bproj_clip.geometry.intersection(crop_geom)

    bproj_clip = bproj_clip[valid_geom_mask(bproj_clip)].copy()
    bproj_clip = bproj_clip[np.isfinite(bproj_clip["height"].values) & (bproj_clip["height"].values > 0)].copy()
    # Clipping a Polygon by the 10 km square can create MultiPolygon/GeometryCollection.
    # Normalize again before saving and before passing the WGS84 copy to pybdshadow.
    bproj_clip = clean_geometries(bproj_clip, precision=0.0, explode_multipart=True)
    bproj_clip = bproj_clip[np.isfinite(bproj_clip["height"].values) & (bproj_clip["height"].values > 0)].copy()
    if bproj_clip.empty:
        raise ValueError("No valid buildings after exact center crop and polygon normalization.")

    width = int(round(float(crop_size_m) / float(resolution)))
    height = int(round(float(crop_size_m) / float(resolution)))
    # keep a strict crop_size_m × crop_size_m crop; pixel counts follow resolution
    transform = from_origin(left, top, float(resolution), float(resolution))
    grid = GridSpec(
        crs=target_crs,
        transform=transform,
        width=width,
        height=height,
        bounds=(left, bottom, right, top),
        resolution=float(resolution),
    )
    bwgs_clip = bproj_clip.to_crs("EPSG:4326").copy()
    return bwgs_clip, bproj_clip, grid, (cx, cy)


# =============================================================================
# Shapefile writing utilities
# =============================================================================
_SHAPEFILE_SIDE_SUFFIXES = [
    ".shp", ".shx", ".dbf", ".prj", ".cpg", ".qpj", ".sbn", ".sbx", ".fix",
    ".shp.xml",
]


def remove_shapefile_family(path: Path) -> None:
    """Remove all sidecar files belonging to a Shapefile before overwriting."""
    base = path.with_suffix("")
    for suf in _SHAPEFILE_SIDE_SUFFIXES:
        side = Path(str(base) + suf)
        if side.exists():
            try:
                side.unlink()
            except Exception as exc:
                warnings.warn(f"Failed to remove existing Shapefile sidecar {side}: {exc}")


def _short_unique_field_names(columns: Sequence[str]) -> Dict[str, str]:
    """Make ArcMap/Shapefile-safe DBF field names, max 10 chars and unique."""
    preferred = {
        "building_id": "bldg_id",
        "Floor": "Floor",
        "floor": "floor",
        "height": "height",
        "type": "type",
        "city": "city",
        "width_m": "width_m",
        "height_m": "height_m",
    }
    used = set()
    mapping: Dict[str, str] = {}
    for i, col in enumerate(columns, start=1):
        c = str(col)
        if c == "geometry":
            continue
        cand = preferred.get(c, None)
        if cand is None:
            cand = re.sub(r"[^0-9A-Za-z_]", "_", c)
            if not cand:
                cand = f"f{i}"
            if cand[0].isdigit():
                cand = "f_" + cand
            cand = cand[:10]
        cand = cand[:10]
        base = cand[:8] if len(cand) > 8 else cand
        out = cand
        k = 1
        while out.lower() in used:
            suffix = str(k)
            out = f"{base[:10-len(suffix)]}{suffix}"
            k += 1
        used.add(out.lower())
        mapping[c] = out
    return mapping


def prepare_gdf_for_shapefile(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Sanitize fields so GeoPandas/Fiona can write an ArcMap-readable Shapefile.

    Shapefile/DBF limitations are annoying but real: field names are limited to
    10 characters, long objects/dicts/lists are unsupported, and datetime columns
    can be fragile across ArcMap versions.  This function keeps geometry and
    converts attributes to simple DBF-friendly types.
    """
    if gdf is None:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
    out = gdf.copy()
    if out.crs is None:
        out = out.set_crs("EPSG:4326")
    out = out.loc[:, ~out.columns.duplicated()].copy()
    if out.geometry.name != "geometry":
        out = out.rename_geometry("geometry")
    out = out[valid_geom_mask(out)].copy()
    out = out.reset_index(drop=True)

    # Drop non-geometry duplicate/empty columns and normalize unsupported dtypes.
    attr_cols = [c for c in out.columns if c != "geometry"]
    for c in attr_cols:
        s = out[c]
        if pd.api.types.is_bool_dtype(s):
            out[c] = s.astype("uint8")
        elif pd.api.types.is_datetime64_any_dtype(s):
            out[c] = s.astype(str).str.slice(0, 254)
        elif pd.api.types.is_numeric_dtype(s):
            # Keep numeric as-is where possible.
            pass
        else:
            out[c] = s.apply(lambda v: "" if pd.isna(v) else str(v)[:254])

    mapping = _short_unique_field_names([c for c in out.columns if c != "geometry"])
    out = out.rename(columns=mapping)
    return out


def write_shapefile(path: Path, gdf: gpd.GeoDataFrame) -> None:
    """Write a GeoDataFrame to ESRI Shapefile, replacing existing sidecars."""
    ensure_dir(path.parent)
    if path.suffix.lower() != ".shp":
        path = path.with_suffix(".shp")
    remove_shapefile_family(path)
    clean = prepare_gdf_for_shapefile(gdf)
    if clean.empty:
        path.with_suffix(".empty.json").write_text(
            json.dumps({"empty": True, "shapefile": str(path)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return
    clean.to_file(path, driver="ESRI Shapefile", encoding="UTF-8")


def save_crop_boundary(path: Path, grid: GridSpec, city: str) -> None:
    ensure_dir(path.parent)
    geom = box(*grid.bounds)
    gdf = gpd.GeoDataFrame({"city": [city], "width_m": [grid.bounds[2] - grid.bounds[0]], "height_m": [grid.bounds[3] - grid.bounds[1]]}, geometry=[geom], crs=grid.crs)
    write_shapefile(path, gdf)


# =============================================================================
# pybdshadow
# =============================================================================
def _first_series_by_name(gdf: gpd.GeoDataFrame, name: str) -> pd.Series:
    """Return the first column named `name` even if duplicate columns exist."""
    obj = gdf[name]
    if isinstance(obj, pd.DataFrame):
        return obj.iloc[:, 0]
    return obj


def sanitize_buildings_for_pybdshadow(buildings_wgs84: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Build a minimal, duplicate-free GeoDataFrame for pybdshadow.

    pybdshadow internally stacks/transforms the input attribute table in some versions.
    If a source Shapefile has duplicated DBF field names, pandas raises:
    ValueError: Columns with duplicate values are not supported in stack.

    To make the simulation robust, pass only three fields to pybdshadow:
    building_id, height, geometry.
    """
    bds = buildings_wgs84.copy()
    bds = bds.loc[:, ~bds.columns.duplicated()].copy()
    if bds.crs is None:
        bds = bds.set_crs("EPSG:4326")
    else:
        bds = bds.to_crs("EPSG:4326")

    if "height" not in bds.columns:
        raise ValueError("Input buildings for pybdshadow have no 'height' column.")

    h = pd.to_numeric(_first_series_by_name(bds, "height"), errors="coerce").astype(float)

    # original building_id values are not reused
    # pybdshadow internally runs:
    #   buildingshadow = buildingshadow.set_index(["building_id"])
    #   buildingshadow.apply(...).unstack()
    # in pandas 2.2.x, duplicated building_id values make unstack/stack fail:
    #   ValueError: Columns with duplicate values are not supported in stack
    # clipping, explode and buffer(0) can make building_id non-unique, so only height+geometry are kept first,
    # and unique building_id values 1..N are rebuilt after geometry cleaning.
    out = gpd.GeoDataFrame(
        {"height": h.values},
        geometry=bds.geometry.values,
        crs="EPSG:4326",
    )
    out = out[np.isfinite(out["height"].values) & (out["height"].values > 0)].copy()
    out = clean_geometries(out, precision=1e-6, explode_multipart=True)
    out = out.loc[:, ["height", "geometry"]].copy()
    out = out.loc[:, ~out.columns.duplicated()].copy()
    out = out[np.isfinite(out["height"].values) & (out["height"].values > 0)].copy()
    out = out.reset_index(drop=True)
    out.insert(0, "building_id", np.arange(1, len(out) + 1, dtype=np.int64))
    out = out.loc[:, ["building_id", "height", "geometry"]].copy()
    if len(set(out.columns)) != len(out.columns):
        raise ValueError(f"Duplicate columns remain before pybdshadow: {list(out.columns)}")
    if out["building_id"].duplicated().any():
        raise ValueError("Duplicate building_id remains before pybdshadow; this should never happen in v6.")
    return out


def normalize_shadow_gdf(obj, crs: str = "EPSG:4326") -> gpd.GeoDataFrame:
    """Return a valid GeoDataFrame with an explicit CRS.

    pybdshadow / GeoPandas operations sometimes return empty objects or
    intermediate GeoDataFrames whose CRS metadata is missing.  This function
    normalizes those outputs before saving, splitting or rasterizing.
    """
    if obj is None:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=crs)
    if isinstance(obj, gpd.GeoDataFrame):
        gdf = obj.copy()
    else:
        try:
            gdf = gpd.GeoDataFrame(obj.copy(), geometry="geometry")
        except Exception:
            gdf = gpd.GeoDataFrame(geometry=list(obj), crs=crs)

    if "geometry" not in gdf.columns:
        try:
            gdf = gdf.set_geometry(gdf.geometry)
        except Exception:
            return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=crs)

    if gdf.crs is None:
        gdf = gdf.set_crs(crs, allow_override=True)
    else:
        gdf = gdf.to_crs(crs)
    gdf = gdf.loc[:, ~gdf.columns.duplicated()].copy()
    gdf = gdf[valid_geom_mask(gdf)].copy()
    if not gdf.empty:
        gdf = clean_geometries(gdf, precision=1e-6, explode_multipart=True)
        if gdf.crs is None:
            gdf = gdf.set_crs(crs, allow_override=True)
        else:
            gdf = gdf.to_crs(crs)
    return gdf


def concat_shadow_gdfs(gdfs: List[gpd.GeoDataFrame], crs: str = "EPSG:4326") -> gpd.GeoDataFrame:
    """CRS-safe concat for shadow GeoDataFrames."""
    valid_parts = []
    for g in gdfs:
        gg = normalize_shadow_gdf(g, crs=crs)
        if not gg.empty:
            valid_parts.append(gg)
    if not valid_parts:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=crs)
    out = gpd.GeoDataFrame(pd.concat(valid_parts, ignore_index=True), geometry="geometry", crs=crs)
    if out.crs is None:
        out = out.set_crs(crs, allow_override=True)
    else:
        out = out.to_crs(crs)
    return out




def estimate_local_utm_crs_from_lonlat(lon: float, lat: float) -> CRS:
    """Estimate a metric UTM CRS from lon/lat for fallback vector shadow geometry."""
    zone = int(math.floor((float(lon) + 180.0) / 6.0) + 1)
    zone = max(1, min(60, zone))
    epsg = (32600 + zone) if float(lat) >= 0 else (32700 + zone)
    return CRS.from_epsg(epsg)


def polygon_sweep_shadow_projected(poly: Polygon, dx: float, dy: float):
    """Create a simple ground-shadow polygon by sweeping a footprint along a displacement.

    This is a robust fallback, not a replacement for pybdshadow.  It projects the
    building top footprint to the ground by translating it by (dx, dy), then unions
    that translated polygon with quadrilateral side sweeps.  The original footprint
    is removed so the result represents ground shadow outside the building footprint.
    """
    if poly is None or poly.is_empty:
        return None
    poly = make_valid_geom(poly)
    if poly is None or poly.is_empty:
        return None
    if poly.geom_type == "MultiPolygon":
        parts = [polygon_sweep_shadow_projected(g, dx, dy) for g in poly.geoms]
        parts = [g for g in parts if g is not None and not g.is_empty]
        return unary_union(parts).buffer(0) if parts else None
    if poly.geom_type != "Polygon":
        return None

    translated = shapely_translate(poly, xoff=float(dx), yoff=float(dy))
    pieces = [translated]

    def add_ring_sweeps(coords):
        pts = list(coords)
        for a, b in zip(pts[:-1], pts[1:]):
            ax, ay = a[0], a[1]
            bx, by = b[0], b[1]
            quad = Polygon([
                (ax, ay),
                (bx, by),
                (bx + dx, by + dy),
                (ax + dx, ay + dy),
                (ax, ay),
            ])
            if quad.is_valid and (not quad.is_empty) and quad.area > 0:
                pieces.append(quad)

    add_ring_sweeps(poly.exterior.coords)
    # interior rings are scanned as well to avoid broken polygons with holes
    for interior in poly.interiors:
        add_ring_sweeps(interior.coords)

    swept = unary_union(pieces).buffer(0)
    shadow = swept.difference(poly).buffer(0)
    if shadow.is_empty:
        return None
    return shadow


def manual_fallback_shadow_one_building(
    one_wgs84: gpd.GeoDataFrame,
    utc_ts: pd.Timestamp,
    building_id: int,
    height_m: float,
) -> gpd.GeoDataFrame:
    """Generate a fallback ground shadow for one building using the embedded solar vector.

    Returned schema intentionally uses type='ground' so split_pybdshadow_output()
    classifies it as ground shadow.  This fallback is only used when pybdshadow
    returns empty or fails for a building, and is flagged by fallback_manual=1.
    """
    if one_wgs84 is None or one_wgs84.empty or height_m <= 0:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
    one_wgs84 = one_wgs84.to_crs("EPSG:4326") if one_wgs84.crs else one_wgs84.set_crs("EPSG:4326")
    # Use representative point to avoid centroid falling outside odd polygons.
    rp = one_wgs84.geometry.iloc[0].representative_point()
    lon, lat = float(rp.x), float(rp.y)
    sv = get_sun_vector_utc(utc_ts, lat=lat, lon=lon)
    vx, vy_south, vz = [float(x) for x in sv]
    if (not np.isfinite(vz)) or vz <= 1.0e-8:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")

    local_crs = estimate_local_utm_crs_from_lonlat(lon, lat)
    one_proj = one_wgs84.to_crs(local_crs)
    # Sun vector convention: x=east, y=south, z=up.  Projected CRS uses x=east, y=north.
    # Shadow goes opposite the sun vector: dx_east=-vx/vz*h; dy_north=+vy_south/vz*h.
    dx = -vx / vz * float(height_m)
    dy =  vy_south / vz * float(height_m)

    shadows = []
    for geom in one_proj.geometry:
        sh = polygon_sweep_shadow_projected(geom, dx=dx, dy=dy)
        if sh is not None and (not sh.is_empty):
            shadows.append(sh)
    if not shadows:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")

    out = gpd.GeoDataFrame({
        "building_id": [int(building_id)] * len(shadows),
        "source_bid": [int(building_id)] * len(shadows),
        "source_h": [float(height_m)] * len(shadows),
        "height": [0.0] * len(shadows),
        "type": ["ground"] * len(shadows),
        "fallback": [1] * len(shadows),
    }, geometry=shadows, crs=local_crs).to_crs("EPSG:4326")
    return normalize_shadow_gdf(out, crs="EPSG:4326")


def run_pybdshadow(
    buildings_wgs84: gpd.GeoDataFrame,
    utc_ts: pd.Timestamp,
    roof: bool,
    include_building: bool,
    out_vector: Path,
    skip_existing: bool,
    fallback_no_roof_on_stack_error: bool = False,
    mode: str = "batch",
    ensure_every_building: bool = False,
) -> Tuple[gpd.GeoDataFrame, float, bool]:
    """Run pybdshadow and return (shadow_gdf_wgs84, elapsed_seconds, reused_existing)."""
    if pybdshadow is None:
        raise ImportError(f"Cannot import pybdshadow. Original error: {PYBDSHADOW_IMPORT_ERROR}")

    if skip_existing and out_vector.exists() and out_vector.stat().st_size > 0:
        try:
            gdf = gpd.read_file(out_vector, layer="shadow")
        except Exception:
            gdf = gpd.read_file(out_vector)
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        else:
            gdf = gdf.to_crs("EPSG:4326")
        return gdf, float("nan"), True

    # Use a minimal duplicate-free input table for pybdshadow.
    # This avoids pandas stack errors caused by duplicated DBF/Shapefile field names.
    bds = sanitize_buildings_for_pybdshadow(buildings_wgs84)
    if bds.empty:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326"), 0.0, False
    geom_counts = bds.geometry.geom_type.value_counts().to_dict()
    print(f"[pybdshadow input] buildings={len(bds):,}, geom_types={geom_counts}, columns={list(bds.columns)}")

    t0 = time.perf_counter()
    fallback_no_roof_used = False
    mode = str(mode).lower()
    if ensure_every_building and mode == "batch":
        print("[pybdshadow] --pybdshadow-ensure-every-building requires per-building tracing; switch mode=batch -> per-building for this run.")
        mode = "per-building"

    if mode == "batch":
        try:
            shadows = pybdshadow.bdshadow_sunlight(
                bds,
                utc_ts,
                height="height",
                roof=roof,
                include_building=include_building,
            )
        except ValueError as exc:
            msg = str(exc)
            if ("duplicate" in msg.lower()) and ("stack" in msg.lower()):
                raise ValueError(
                    "pybdshadow failed with pandas duplicate-column stack error even after unique building_id rebuild. "
                    "Please check full traceback and package versions; do not use roof=False for this experiment. "
                    f"Original error: {exc}"
                )
            raise
        shadows = normalize_shadow_gdf(shadows, crs="EPSG:4326")

    elif mode == "per-building":
        # Slow but robust diagnostic mode: each building is simulated independently.
        # This makes it possible to find which buildings failed or returned empty shadows.
        parts: List[gpd.GeoDataFrame] = []
        status_rows: List[Dict[str, object]] = []
        for _, row in tqdm(bds.iterrows(), total=len(bds), desc="pybdshadow buildings", leave=False):
            bid = int(row["building_id"])
            bh = float(row["height"])
            one = gpd.GeoDataFrame(
                {"building_id": [bid], "height": [bh]},
                geometry=[row.geometry],
                crs="EPSG:4326",
            )
            try:
                sh = pybdshadow.bdshadow_sunlight(
                    one,
                    utc_ts,
                    height="height",
                    roof=roof,
                    include_building=include_building,
                )
                sh = normalize_shadow_gdf(sh, crs="EPSG:4326")
                n_shadow = int(len(sh))
                if not sh.empty:
                    sh["source_bid"] = bid
                    sh["source_h"] = bh
                    sh["fallback"] = 0
                    parts.append(sh)
                    status_rows.append(dict(
                        building_id=bid,
                        height=bh,
                        status="ok",
                        n_shadow_features=n_shadow,
                        fallback_features=0,
                        error="",
                    ))
                else:
                    fb = manual_fallback_shadow_one_building(one, utc_ts=utc_ts, building_id=bid, height_m=bh) if ensure_every_building else gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
                    if not fb.empty:
                        parts.append(fb)
                        status_rows.append(dict(
                            building_id=bid,
                            height=bh,
                            status="fallback_manual",
                            n_shadow_features=0,
                            fallback_features=int(len(fb)),
                            error="pybdshadow returned empty; manual swept-footprint fallback used",
                        ))
                    else:
                        status_rows.append(dict(
                            building_id=bid,
                            height=bh,
                            status="ok_empty",
                            n_shadow_features=0,
                            fallback_features=0,
                            error="",
                        ))
            except Exception as exc:
                fb = manual_fallback_shadow_one_building(one, utc_ts=utc_ts, building_id=bid, height_m=bh) if ensure_every_building else gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
                if not fb.empty:
                    parts.append(fb)
                    status_rows.append(dict(
                        building_id=bid,
                        height=bh,
                        status="fallback_manual",
                        n_shadow_features=0,
                        fallback_features=int(len(fb)),
                        error=f"pybdshadow failed; manual fallback used after {type(exc).__name__}: {exc}",
                    ))
                else:
                    status_rows.append(dict(
                        building_id=bid,
                        height=bh,
                        status="failed",
                        n_shadow_features=0,
                        fallback_features=0,
                        error=f"{type(exc).__name__}: {exc}",
                    ))
        shadows = concat_shadow_gdfs(parts, crs="EPSG:4326")
        status_csv = out_vector.with_name(out_vector.stem + "_per_building_status.csv")
        ensure_dir(status_csv.parent)
        pd.DataFrame(status_rows).to_csv(status_csv, index=False, encoding="utf-8-sig")
        n_failed = sum(1 for r in status_rows if r["status"] == "failed")
        n_empty = sum(1 for r in status_rows if r["status"] == "ok_empty")
        n_fallback = sum(1 for r in status_rows if r["status"] == "fallback_manual")
        print(f"[pybdshadow per-building] total={len(status_rows):,}, failed={n_failed:,}, empty={n_empty:,}, fallback={n_fallback:,}, status_csv={status_csv}")
    else:
        raise ValueError(f"Unknown --pybdshadow-mode: {mode}; expected batch or per-building")

    elapsed = time.perf_counter() - t0

    shadows = normalize_shadow_gdf(shadows, crs="EPSG:4326")
    shadows.attrs["pybdshadow_roof_requested"] = bool(roof)
    shadows.attrs["pybdshadow_roof_fallback_no_roof_used"] = bool(fallback_no_roof_used)

    ensure_dir(out_vector.parent)
    if not shadows.empty:
        write_shapefile(out_vector, shadows)
    else:
        # write an empty marker to avoid failures when writing empty Shapefiles
        out_vector.with_suffix(".empty.json").write_text(
            json.dumps({"empty": True, "utc_time": str(utc_ts), "elapsed_seconds": elapsed}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return shadows, elapsed, False



# =============================================================================
# pybdshadow output splitting
# =============================================================================
def _lower_str_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().fillna("")


def split_pybdshadow_output(shadows_wgs84: gpd.GeoDataFrame) -> Dict[str, gpd.GeoDataFrame]:
    """Split pybdshadow output into ground / roof / building / all_shadow.

    pybdshadow's exact attribute schema differs across versions. In the public docs
    and examples, the output has a 'type' column used for plotting ground/roof
    shadows. Some builds also carry a height-like column where ground shadow is
    height==0 and rooftop shadow is height>0. This function uses both signals and
    falls back conservatively when neither is available.
    """
    base = shadows_wgs84
    if base is None or base.empty:
        empty = gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
        return {"ground": empty.copy(), "roof": empty.copy(), "building": empty.copy(), "all_shadow": empty.copy()}

    gdf = base.copy()
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")
    gdf = gdf[valid_geom_mask(gdf)].copy()
    if gdf.empty:
        empty = gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
        return {"ground": empty.copy(), "roof": empty.copy(), "building": empty.copy(), "all_shadow": empty.copy()}

    cols_lower = {str(c).lower(): c for c in gdf.columns}
    type_col = cols_lower.get("type")

    is_ground = pd.Series(False, index=gdf.index)
    is_roof = pd.Series(False, index=gdf.index)
    is_building = pd.Series(False, index=gdf.index)

    if type_col is not None:
        t = _lower_str_series(gdf[type_col])
        is_ground |= t.str.contains("ground|floor|land", regex=True)
        is_roof |= t.str.contains("roof|rooftop", regex=True)
        is_building |= t.str.contains("building|bd|outline", regex=True)
        # Many pybdshadow examples only use values like "ground" and "roof";
        # keep a looser branch for strings ending with " shadow" after user edits.
        is_ground |= t.eq("ground shadow") | t.eq("ground_shadow")
        is_roof |= t.eq("roof shadow") | t.eq("roof_shadow")

    # Height-like fallback: public docs describe rooftop shadow as height>0 and ground shadow as height==0.
    height_candidates = [
        cols_lower.get(k) for k in ["height", "h", "shadow_height", "shadowheight", "z", "ground"] if cols_lower.get(k) is not None
    ]
    for hc in height_candidates:
        vals = pd.to_numeric(gdf[hc], errors="coerce")
        finite = np.isfinite(vals.values)
        if finite.any():
            # Use only if it separates at least some rows.
            is_ground |= pd.Series(finite & (np.abs(vals.values) <= 1e-9), index=gdf.index)
            is_roof |= pd.Series(finite & (vals.values > 1e-9), index=gdf.index)
            break

    # If no schema signal exists, treat all features as ground shadow. This is the safest
    # fallback for roof=False/include_building=False output.
    if not bool((is_ground | is_roof | is_building).any()):
        is_ground[:] = True

    ground = gdf[is_ground & (~is_building)].copy()
    roof = gdf[is_roof & (~is_building)].copy()
    building = gdf[is_building].copy()
    all_shadow = gdf[(is_ground | is_roof) & (~is_building)].copy()

    # Preserve CRS even for empty subsets.
    for sub in (ground, roof, building, all_shadow):
        if sub.crs is None:
            sub.set_crs("EPSG:4326", inplace=True)
    return {"ground": ground, "roof": roof, "building": building, "all_shadow": all_shadow}


def save_pybdshadow_split_vectors(split: Dict[str, gpd.GeoDataFrame], out_dir: Path, city: str, tag: str) -> Dict[str, str]:
    """Save ground/roof/all pybdshadow outputs separately for diagnostics."""
    ensure_dir(out_dir)
    out_paths = {}
    for key, gdf in split.items():
        out_path = out_dir / f"{city}_{tag}_pybdshadow_{key}.shp"
        out_paths[key] = str(out_path)
        if gdf is None or gdf.empty:
            out_path.with_suffix(".empty.json").write_text(
                json.dumps({"empty": True, "type": key}, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            try:
                write_shapefile(out_path, gdf)
            except Exception as exc:
                warnings.warn(f"Failed to save pybdshadow split vector {key}: {exc}")
    return out_paths


def combine_pybdshadow_topdown_shadow(
    ground_shadow: np.ndarray,
    roof_shadow: np.ndarray,
    building_footprint: np.ndarray,
) -> np.ndarray:
    """Construct the corrected top-down shadow reference from pybdshadow outputs.

    This implements the user's raster logic from the screenshot.  In the screenshot
    encoding, 1 means sunlit/non-shadow and 0 means shadow; the building-height
    raster uses 255 as background and non-255 as building pixels.  Translated to
    this script's standard shadow encoding (1=shadow, 0=non-shadow):

        topdown_shadow = where(building_footprint == 1, roof_shadow, ground_shadow)

    Meaning:
    - outside building footprints, use pybdshadow ground shadow;
    - inside building footprints, ignore ground shadow because that planar ground
      projection can be hidden/occupied by higher buildings;
    - inside building footprints, use pybdshadow roof shadow to determine which
      roof pixels are truly shaded from the top view.

    All inputs are binary arrays with 1=True/shadow or building and 0=False.
    Output is uint8, 1=shadow, 0=non-shadow.
    """
    g = (np.asarray(ground_shadow) > 0)
    r = (np.asarray(roof_shadow) > 0)
    b = (np.asarray(building_footprint) > 0)
    return np.where(b, r, g).astype(np.uint8)


def make_domain_mask(eval_domain: str, height_arr: np.ndarray) -> Optional[np.ndarray]:
    """Return valid evaluation domain mask.

    ground: only non-building pixels; roof: only building pixels; all: all grid pixels.
    """
    domain = str(eval_domain).lower()
    building = np.asarray(height_arr) > 0
    if domain == "ground":
        return ~building
    if domain == "roof":
        return building
    if domain == "all":
        return None
    raise ValueError(f"Unknown eval domain: {eval_domain}")

# =============================================================================
# Rasterization
# =============================================================================
def write_raster(path: Path, arr: np.ndarray, grid: GridSpec, dtype: str, nodata: Optional[float] = None, compress: str = "deflate") -> None:
    ensure_dir(path.parent)
    profile = dict(
        driver="GTiff",
        height=grid.height,
        width=grid.width,
        count=1,
        dtype=dtype,
        crs=grid.crs,
        transform=grid.transform,
        compress=compress,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        BIGTIFF="IF_SAFER",
    )
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(dtype), 1)



def print_raster_quick_stats(label: str, arr: np.ndarray, nodata_value: Optional[float] = None) -> None:
    """Print lightweight diagnostics for 0/1 and height rasters."""
    a = np.asarray(arr)
    valid = np.isfinite(a)
    if nodata_value is not None:
        valid &= (a != nodata_value)
    if not np.any(valid):
        print(f"[RASTER STATS] {label}: valid=0, ALL NODATA/INVALID")
        return
    vals = a[valid]
    if vals.size <= 2_000_000:
        uniq, cnt = np.unique(vals, return_counts=True)
        pairs = ", ".join([f"{u:g}:{c}" for u, c in zip(uniq[:10], cnt[:10])])
        if len(uniq) > 10:
            pairs += ", ..."
        print(f"[RASTER STATS] {label}: valid={vals.size}, min={float(np.min(vals)):.3f}, max={float(np.max(vals)):.3f}, unique={{ {pairs} }}")
    else:
        print(f"[RASTER STATS] {label}: valid={vals.size}, min={float(np.min(vals)):.3f}, max={float(np.max(vals)):.3f}, mean={float(np.mean(vals)):.6f}")

def rasterize_height(buildings_proj: gpd.GeoDataFrame, grid: GridSpec, all_touched: bool) -> np.ndarray:
    bproj = buildings_proj.copy()
    bproj["height"] = pd.to_numeric(bproj["height"], errors="coerce")
    bproj = bproj[np.isfinite(bproj["height"].values) & (bproj["height"].values > 0)].copy()
    # low buildings are written first and tall buildings last; overlaps keep the maximum height
    bproj = bproj.sort_values("height", ascending=True)
    shapes = ((geom, float(h)) for geom, h in zip(bproj.geometry, bproj["height"]) if geom is not None and not geom.is_empty)
    arr = rasterize(
        shapes=shapes,
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0.0,
        dtype="float32",
        all_touched=all_touched,
        merge_alg=MergeAlg.replace,
    )
    return arr.astype(np.float32)


def rasterize_shadow(shadows_wgs84: gpd.GeoDataFrame, grid: GridSpec, all_touched: bool) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    if shadows_wgs84 is None or shadows_wgs84.empty:
        return np.zeros((grid.height, grid.width), dtype=np.uint8), time.perf_counter() - t0
    sproj = shadows_wgs84.to_crs(grid.crs)
    # keep only shadows intersecting the 10 km grid
    grid_poly = box(*grid.bounds)
    sproj = sproj[valid_geom_mask(sproj)].copy()
    sproj = sproj[sproj.intersects(grid_poly)].copy()
    if sproj.empty:
        return np.zeros((grid.height, grid.width), dtype=np.uint8), time.perf_counter() - t0
    # clip to the grid extent to avoid slow rasterization of very large shadow geometries
    try:
        crop_gdf = gpd.GeoDataFrame({"geometry": [grid_poly]}, crs=grid.crs)
        sproj = gpd.clip(sproj, crop_gdf)
    except Exception:
        sproj["geometry"] = sproj.geometry.intersection(grid_poly)
        sproj = sproj[valid_geom_mask(sproj)].copy()

    shapes = ((geom, 1) for geom in sproj.geometry if geom is not None and not geom.is_empty)
    arr = rasterize(
        shapes=shapes,
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0,
        dtype="uint8",
        all_touched=all_touched,
    )
    arr[arr > 0] = 1
    return arr.astype(np.uint8), time.perf_counter() - t0


# =============================================================================
# Ours shadow slicing, adapted from ShadowCoverProducter_forbuildings_single.py
# =============================================================================
def get_sun_vector_utc(dt_utc: pd.Timestamp, lat: float, lon: float):
    """Wrapper used by the main workflow; calls the embedded UTC solar-vector function."""
    return sun_vector_utc(dt_utc=dt_utc.to_pydatetime(), latitude=lat, longitude=lon)


def project_shadows_graphical_torch(
    dem_np: np.ndarray,
    sun_vector,
    dx: float,
    dy: Optional[float] = None,
    device: str = "cuda",
    min_height_bin: float = 0.1,
    min_height_for_shadow: float = 0.1,
) -> np.ndarray:
    """Return shadow binary: 1=shadow, 0=sunlit/non-shadow.

    Follows the graphical slicing logic of ShadowCoverProducter_forbuildings_single.py,
    with protection for vx/vy close to 0 and a CPU fallback.
    """
    if dy is None:
        dy = dx
    arr = np.asarray(dem_np, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0 or np.nanmax(arr) <= min_height_for_shadow:
        return np.zeros(arr.shape, dtype=np.uint8)

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    dem = torch.as_tensor(arr, dtype=torch.float32, device=dev)
    dem_background = torch.min(dem)
    dem = dem - dem_background
    peak = torch.max(dem)
    plain = torch.min(dem)

    v_x, v_y, v_z = [float(x) for x in sun_vector]
    if (not np.isfinite(v_z)) or v_z <= 0:
        return np.zeros(arr.shape, dtype=np.uint8)

    eps = 1.0e-8
    height_bins = []
    if abs(v_x) > eps:
        height_bins.append(abs(v_z * dx / v_x))
    if abs(v_y) > eps:
        height_bins.append(abs(v_z * dy / v_y))
    if not height_bins:
        return np.zeros(arr.shape, dtype=np.uint8)

    # the original converts to integers at 0.01 m precision and takes min/20; an approximately equal discrete step is kept here
    height_bin = float(min(height_bins)) / 2.0
    if not np.isfinite(height_bin) or height_bin < min_height_bin:
        height_bin = min_height_bin

    y_len, x_len = dem.shape
    x = torch.arange(0, x_len, device=dev)
    y = torch.arange(0, y_len, device=dev)
    X, Y = torch.meshgrid(x, y, indexing="xy")

    h = peak.clone()
    h_inverse = plain.clone()
    Z = dem
    x_distance_before = None
    y_distance_before = None
    shad = torch.zeros_like(dem, dtype=torch.float32)

    max_iter = int(max(1, math.ceil(float((peak - plain).detach().cpu()) / max(height_bin, min_height_bin))) + 5)
    n_iter = 0
    while bool((h > plain).detach().cpu()):
        n_iter += 1
        if n_iter > max_iter:
            break
        h_inverse = h_inverse + height_bin
        h = h - height_bin

        x_distance = torch.round((v_x * h / v_z) / dx)
        y_distance = torch.round((v_y * h / v_z) / dy)
        if x_distance_before is not None:
            dx_step = abs(float((x_distance - x_distance_before).detach().cpu()))
            dy_step = abs(float((y_distance - y_distance_before).detach().cpu()))
            if dx_step < 1 and dy_step < 1:
                continue
        x_distance_before = x_distance.clone()
        y_distance_before = y_distance.clone()

        mask_h = Z > h
        if not bool(torch.any(mask_h).detach().cpu()):
            continue

        X_ = torch.round(X[mask_h] - x_distance)
        Y_ = torch.round(Y[mask_h] - y_distance)
        Z_gap = peak - Z[mask_h]
        Z_h_inverse = h_inverse - Z_gap

        inside = (X_ >= 0) & (X_ < x_len) & (Y_ >= 0) & (Y_ < y_len)
        if not bool(torch.any(inside).detach().cpu()):
            continue

        X_ALL = X_[inside].to(torch.long)
        Y_ALL = Y_[inside].to(torch.long)
        Z_ALL = Z_h_inverse[inside].to(torch.float32)
        shad_ = torch.zeros_like(dem, dtype=torch.float32)
        shad_[Y_ALL, X_ALL] = Z_ALL
        shad = torch.where(shad_ > shad, shad_, shad)

    shad = shad - height_bin
    shad = torch.where(shad <= Z, torch.zeros_like(shad), torch.ones_like(shad))
    out = shad.detach().cpu().numpy().astype(np.uint8)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def simulate_ours_shadow(
    height_arr: np.ndarray,
    sun_vector,
    resolution: float,
    device: str,
    tile_size: int,
    tile_overlap: int,
    min_sun_z: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (sunlit, shadow, elapsed_seconds). sunlit follows original convention: 1=sunlit, 0=shadow."""
    t0 = time.perf_counter()
    v_z = float(sun_vector[2])
    if (not np.isfinite(v_z)) or v_z <= min_sun_z:
        shadow = np.zeros(height_arr.shape, dtype=np.uint8)
        sunlit = np.ones(height_arr.shape, dtype=np.uint8)
        return sunlit, shadow, time.perf_counter() - t0

    h, w = height_arr.shape
    if tile_size is None or int(tile_size) <= 0 or int(tile_size) >= max(h, w):
        shadow = project_shadows_graphical_torch(height_arr, sun_vector, dx=resolution, dy=resolution, device=device)
        sunlit = (1 - shadow).astype(np.uint8)
        return sunlit, shadow.astype(np.uint8), time.perf_counter() - t0

    tile_size = int(tile_size)
    tile_overlap = max(0, int(tile_overlap))
    sunlit_full = np.ones((h, w), dtype=np.uint8)
    pairs = [(r, c) for r in range(0, h, tile_size) for c in range(0, w, tile_size)]
    for row0, col0 in tqdm(pairs, desc="ours tiles", leave=False):
        row1 = min(h, row0 + tile_size)
        col1 = min(w, col0 + tile_size)
        er0 = max(0, row0 - tile_overlap)
        ec0 = max(0, col0 - tile_overlap)
        er1 = min(h, row1 + tile_overlap)
        ec1 = min(w, col1 + tile_overlap)
        patch = height_arr[er0:er1, ec0:ec1]
        if np.nanmax(patch) <= 0:
            patch_shadow = np.zeros(patch.shape, dtype=np.uint8)
        else:
            patch_shadow = project_shadows_graphical_torch(patch, sun_vector, dx=resolution, dy=resolution, device=device)
        patch_sunlit = (1 - patch_shadow).astype(np.uint8)
        cr0, cc0 = row0 - er0, col0 - ec0
        cr1, cc1 = cr0 + (row1 - row0), cc0 + (col1 - col0)
        sunlit_full[row0:row1, col0:col1] = np.minimum(sunlit_full[row0:row1, col0:col1], patch_sunlit[cr0:cr1, cc0:cc1])
    shadow_full = (1 - sunlit_full).astype(np.uint8)
    return sunlit_full, shadow_full, time.perf_counter() - t0


# =============================================================================
# Metrics
# =============================================================================
def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def compute_binary_metrics(ref_shadow: np.ndarray, pred_shadow: np.ndarray, active_mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    ref_arr = np.asarray(ref_shadow)
    pred_arr = np.asarray(pred_shadow)
    valid = np.isfinite(ref_arr) & np.isfinite(pred_arr) & (ref_arr != 255) & (pred_arr != 255)
    if active_mask is not None:
        valid &= active_mask.astype(bool)
    ref = ref_arr[valid].astype(np.uint8) > 0
    pred = pred_arr[valid].astype(np.uint8) > 0
    n = int(ref.size)
    if n == 0:
        return dict(n_valid=0)

    tp = int(np.count_nonzero(ref & pred))
    fp = int(np.count_nonzero(~ref & pred))
    fn = int(np.count_nonzero(ref & ~pred))
    tn = int(np.count_nonzero(~ref & ~pred))
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall) if np.isfinite(precision) and np.isfinite(recall) else float("nan")
    iou = safe_div(tp, tp + fp + fn)
    specificity = safe_div(tn, tn + fp)
    oa = safe_div(tp + tn, n)
    balanced_accuracy = float(np.nanmean([recall, specificity])) if (np.isfinite(recall) or np.isfinite(specificity)) else float("nan")
    iou_nonshadow = safe_div(tn, tn + fp + fn)
    miou = float(np.nanmean([iou, iou_nonshadow])) if (np.isfinite(iou) or np.isfinite(iou_nonshadow)) else float("nan")
    po = oa
    pe = safe_div((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn), n * n)
    kappa = safe_div(po - pe, 1 - pe) if np.isfinite(pe) else float("nan")

    return dict(
        n_valid=n,
        tp_shadow=tp,
        fp_shadow=fp,
        fn_shadow=fn,
        tn_nonshadow=tn,
        iou_shadow=iou,
        f1_shadow=f1,
        precision_shadow=precision,
        recall_shadow=recall,
        specificity_nonshadow=specificity,
        overall_accuracy=oa,
        balanced_accuracy=balanced_accuracy,
        iou_nonshadow=iou_nonshadow,
        miou=miou,
        kappa=kappa,
        ref_shadow_fraction=float(np.mean(ref)),
        pred_shadow_fraction=float(np.mean(pred)),
        shadow_fraction_bias=float(np.mean(pred) - np.mean(ref)),
    )


def make_confusion_raster(ref_shadow: np.ndarray, pred_shadow: np.ndarray) -> np.ndarray:
    ref_arr = np.asarray(ref_shadow)
    pred_arr = np.asarray(pred_shadow)
    valid = np.isfinite(ref_arr) & np.isfinite(pred_arr) & (ref_arr != 255) & (pred_arr != 255)
    ref = ref_arr.astype(np.uint8) > 0
    pred = pred_arr.astype(np.uint8) > 0
    out = np.full(ref.shape, 255, dtype=np.uint8)
    out[valid & (~ref) & (~pred)] = 0  # TN
    out[valid & ref & pred] = 1        # TP
    out[valid & (~ref) & pred] = 2     # FP
    out[valid & ref & (~pred)] = 3     # FN
    return out


# =============================================================================
# Time generation
# =============================================================================
def iter_local_times(year: int, months: Sequence[int], hours: Sequence[int], local_tz: str) -> List[Tuple[pd.Timestamp, pd.Timestamp, str]]:
    rows = []
    for month in months:
        for hour in hours:
            local_ts = pd.Timestamp(f"{year:04d}-{month:02d}-15 {hour:02d}:00:00").tz_localize(local_tz)
            utc_ts = local_ts.tz_convert("UTC")
            tag = local_ts.strftime("%Y%m%d_%H%M%S")
            rows.append((local_ts, utc_ts, tag))
    return rows


# =============================================================================
# Per-city workflow
# =============================================================================
def process_city(city_vec: CityVector, args, months: List[int], hours: List[int]) -> List[Dict[str, object]]:
    city = safe_name(city_vec.city)
    city_root = ensure_dir(Path(args.out_root) / city)
    input_dir = ensure_dir(city_root / "00_input_crop")
    vec_dir = ensure_dir(city_root / "01_pybdshadow_vectors")
    grid_dir = ensure_dir(city_root / "02_grid_and_height")
    py_raster_dir = ensure_dir(city_root / "03_pybdshadow_shadow_rasters")
    ours_dir = ensure_dir(city_root / "04_ours_shadow_rasters")
    eval_dir = ensure_dir(city_root / "05_evaluation")
    res_tag = resolution_tag(float(args.resolution))

    print(f"\n{'=' * 96}\n[CITY] {city}\n  vector: {city_vec.path}\n{'=' * 96}")
    t_city0 = time.perf_counter()

    t0 = time.perf_counter()
    full_wgs = read_full_city_buildings(
        city_vec=city_vec,
        floor_field=args.floor_field,
        floor_height_m=float(args.floor_height_m),
        input_crs_if_missing=args.input_crs_if_missing,
        geometry_precision=float(args.geometry_precision),
        explode_multipart=not args.keep_multipart,
    )
    read_seconds = time.perf_counter() - t0

    target_crs = CRS.from_user_input(args.target_crs) if args.target_crs else estimate_projected_crs(full_wgs)
    clipped_wgs, clipped_proj, grid, center_xy = make_center_crop_and_grid(
        full_buildings_wgs84=full_wgs,
        target_crs=target_crs,
        crop_size_m=float(args.crop_size_m),
        resolution=float(args.resolution),
    )
    lon, lat = centroid_lonlat(clipped_wgs)
    print(f"[INFO] full_buildings={len(full_wgs):,}, clipped_buildings={len(clipped_wgs):,}")
    print(f"[INFO] center lon/lat=({lon:.6f}, {lat:.6f}), target_crs={grid.crs.to_string()}")
    print(f"[GRID] {grid.width} x {grid.height}, res={grid.resolution} m, bounds={grid.bounds}")

    # Save clipped input and crop boundary.
    clipped_wgs_path = input_dir / f"{city}_clipped_buildings_wgs84.shp"
    clipped_proj_path = input_dir / f"{city}_clipped_buildings_projected.shp"
    crop_path = input_dir / f"{city}_center_{int(args.crop_size_m/1000)}km_boundary.shp"
    if not (args.skip_existing and clipped_wgs_path.exists()):
        write_shapefile(clipped_wgs_path, clipped_wgs)
    if not (args.skip_existing and clipped_proj_path.exists()):
        write_shapefile(clipped_proj_path, clipped_proj)
    if not (args.skip_existing and crop_path.exists()):
        save_crop_boundary(crop_path, grid, city)

    # Rasterize height once.
    height_tif = grid_dir / f"{city}_height_from_Floor_x{args.floor_height_m:g}_{res_tag}.tif"
    footprint_tif = grid_dir / f"{city}_building_footprint_{res_tag}.tif"
    if args.skip_existing and height_tif.exists() and height_tif.stat().st_size > 0:
        with rasterio.open(height_tif) as src:
            height_arr = src.read(1).astype(np.float32)
    else:
        print(f"[RASTERIZE] height = Floor × floor_height -> {args.resolution:g} m")
        t0 = time.perf_counter()
        height_arr = rasterize_height(clipped_proj, grid, all_touched=args.all_touched)
        height_rasterize_seconds = time.perf_counter() - t0
        # 0 in the height raster denotes non-building/ground and is valid; 0 is not set as NoData,
        # otherwise large areas would appear as NoData in GIS.
        write_raster(height_tif, height_arr, grid, dtype="float32", nodata=-9999.0)
        fp = (height_arr > 0).astype(np.uint8)
        # footprint values 0/1 are both valid classes; no NoData is set.
        write_raster(footprint_tif, fp, grid, dtype="uint8", nodata=None)
    if args.skip_existing and footprint_tif.exists() and footprint_tif.stat().st_size > 0:
        pass
    elif not footprint_tif.exists():
        fp = (height_arr > 0).astype(np.uint8)
        write_raster(footprint_tif, fp, grid, dtype="uint8", nodata=None)
    print_raster_quick_stats(f"height_{res_tag}", height_arr, nodata_value=-9999.0)

    # Grid metadata.
    grid_json = grid_dir / f"{city}_grid_metadata.json"
    grid_json.write_text(json.dumps({
        "city": city,
        "source_vector": str(city_vec.path),
        "floor_field": args.floor_field,
        "height_formula": f"height = {args.floor_field} * {float(args.floor_height_m)}",
        "input_crs_if_missing": args.input_crs_if_missing,
        "target_crs": grid.crs.to_string(),
        "transform": list(grid.transform),
        "width": grid.width,
        "height": grid.height,
        "bounds_projected": grid.bounds,
        "center_xy_projected": center_xy,
        "center_lonlat_clipped": [lon, lat],
        "crop_size_m": float(args.crop_size_m),
        "resolution_m": float(args.resolution),
        "resolution_tag": res_tag,
        "full_buildings": int(len(full_wgs)),
        "clipped_buildings": int(len(clipped_wgs)),
        "read_full_vector_seconds": read_seconds,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    time_rows = iter_local_times(args.year, months, hours, args.local_tz)
    records: List[Dict[str, object]] = []
    city_partial_csv = eval_dir / f"{city}_time_metrics_partial.csv"

    for local_ts, utc_ts, tag in time_rows:
        print(f"\n[TIME] {city} {local_ts} local / {utc_ts} UTC")
        date_vec_dir = ensure_dir(vec_dir / tag)
        date_py_dir = ensure_dir(py_raster_dir / tag)
        date_ours_dir = ensure_dir(ours_dir / tag)
        date_eval_dir = ensure_dir(eval_dir / tag)

        py_vector = date_vec_dir / f"{city}_{tag}_pybdshadow_raw.shp"
        py_shadow_ground_tif = date_py_dir / f"{city}_{tag}_pybdshadow_shadow_ground_{res_tag}.tif"
        py_shadow_roof_tif = date_py_dir / f"{city}_{tag}_pybdshadow_shadow_roof_{res_tag}.tif"
        py_shadow_all_tif = date_py_dir / f"{city}_{tag}_pybdshadow_shadow_all_raw_{res_tag}.tif"
        py_shadow_topdown_tif = date_py_dir / f"{city}_{tag}_pybdshadow_shadow_topdown_{res_tag}.tif"
        py_shadow_tif = {
            "ground": py_shadow_ground_tif,
            "roof": py_shadow_roof_tif,
            "all": py_shadow_all_tif,
            "topdown": py_shadow_topdown_tif,
        }[args.pybdshadow_reference]
        ours_sunlit_tif = date_ours_dir / f"{city}_{tag}_ours_sunlit_{res_tag}.tif"
        ours_shadow_tif = date_ours_dir / f"{city}_{tag}_ours_shadow_{res_tag}.tif"
        confusion_tif = date_eval_dir / f"{city}_{tag}_confusion_{res_tag}.tif"

        # 1) pybdshadow vector simulation.
        shadows, pybd_seconds, pybd_reused = run_pybdshadow(
            buildings_wgs84=clipped_wgs,
            utc_ts=utc_ts,
            roof=args.pybdshadow_roof,
            include_building=args.pybdshadow_include_building,
            out_vector=py_vector,
            skip_existing=args.skip_existing,
            fallback_no_roof_on_stack_error=args.pybdshadow_fallback_no_roof_on_stack_error,
            mode=args.pybdshadow_mode,
            ensure_every_building=bool(args.pybdshadow_ensure_every_building),
        )

        # 2) pybdshadow vector -> split ground/roof/all -> raster.
        split = split_pybdshadow_output(shadows)
        split_paths = save_pybdshadow_split_vectors(split, date_vec_dir, city, tag)

        py_rasterize_seconds = 0.0
        py_shadow_rasters = {}
        for key, tif_path in [("ground", py_shadow_ground_tif), ("roof", py_shadow_roof_tif), ("all_shadow", py_shadow_all_tif)]:
            if args.skip_existing and tif_path.exists() and tif_path.stat().st_size > 0:
                with rasterio.open(tif_path) as src:
                    arr = src.read(1).astype(np.uint8)
                sec = float("nan")
            else:
                arr, sec = rasterize_shadow(split[key], grid, all_touched=args.all_touched)
                # shadow values 0/1 are both valid classes; no NoData is set.
                write_raster(tif_path, arr, grid, dtype="uint8", nodata=None)
            py_shadow_rasters[key] = arr
            if np.isfinite(sec):
                py_rasterize_seconds += float(sec)

        footprint_arr = (height_arr > 0).astype(np.uint8)
        py_shadow_topdown = combine_pybdshadow_topdown_shadow(py_shadow_rasters["ground"], py_shadow_rasters["roof"], footprint_arr)
        if not (args.skip_existing and py_shadow_topdown_tif.exists() and py_shadow_topdown_tif.stat().st_size > 0):
            write_raster(py_shadow_topdown_tif, py_shadow_topdown, grid, dtype="uint8", nodata=None)

        py_shadow_lookup = {
            "ground": py_shadow_rasters["ground"],
            "roof": py_shadow_rasters["roof"],
            "all": py_shadow_rasters["all_shadow"],
            "topdown": py_shadow_topdown,
        }
        py_shadow = py_shadow_lookup[args.pybdshadow_reference]

        # 3) ours shadow slicing.
        sun_vec = get_sun_vector_utc(utc_ts, lat=lat, lon=lon)
        if args.skip_existing and ours_shadow_tif.exists() and ours_shadow_tif.stat().st_size > 0 and ours_sunlit_tif.exists():
            with rasterio.open(ours_shadow_tif) as src:
                ours_shadow = src.read(1).astype(np.uint8)
            with rasterio.open(ours_sunlit_tif) as src:
                ours_sunlit = src.read(1).astype(np.uint8)
            ours_seconds = float("nan")
            ours_reused = True
        else:
            ours_sunlit, ours_shadow, ours_seconds = simulate_ours_shadow(
                height_arr=height_arr,
                sun_vector=sun_vec,
                resolution=float(args.resolution),
                device=args.device,
                tile_size=int(args.tile_size),
                tile_overlap=int(args.tile_overlap),
                min_sun_z=float(args.min_sun_z),
            )
            ours_reused = False
            # SHADE outputs are complete 0/1 classes over the 10 km grid; no NoData is set.
            write_raster(ours_sunlit_tif, ours_sunlit, grid, dtype="uint8", nodata=None)
            write_raster(ours_shadow_tif, ours_shadow, grid, dtype="uint8", nodata=None)

        # 4) evaluation.
        t0 = time.perf_counter()
        domain_mask = make_domain_mask(args.eval_domain, height_arr)
        confusion = make_confusion_raster(py_shadow, ours_shadow)
        if domain_mask is not None:
            confusion = np.where(domain_mask, confusion, 255).astype(np.uint8)
        if not (args.skip_existing and confusion_tif.exists() and confusion_tif.stat().st_size > 0):
            write_raster(confusion_tif, confusion, grid, dtype="uint8", nodata=255)
        metrics_all = compute_binary_metrics(py_shadow, ours_shadow, active_mask=domain_mask)
        active_mask = ((height_arr > 0) | (py_shadow > 0) | (ours_shadow > 0))
        if domain_mask is not None:
            active_mask &= domain_mask
        metrics_active = {f"active_{k}": v for k, v in compute_binary_metrics(py_shadow, ours_shadow, active_mask=active_mask).items()}
        eval_seconds = time.perf_counter() - t0

        print_raster_quick_stats(f"pybdshadow_reference_shadow_{res_tag}", py_shadow, nodata_value=None)
        print_raster_quick_stats(f"ours_shadow_{res_tag}", ours_shadow, nodata_value=None)

        record = dict(
            city=city,
            source_vector=str(city_vec.path),
            year=int(args.year),
            month=int(local_ts.month),
            day=int(local_ts.day),
            hour_local=int(local_ts.hour),
            local_time=str(local_ts),
            utc_time=str(utc_ts),
            local_tz=args.local_tz,
            lon_center=lon,
            lat_center=lat,
            target_crs=grid.crs.to_string(),
            crop_size_m=float(args.crop_size_m),
            resolution_m=float(args.resolution),
            resolution_tag=res_tag,
            width=grid.width,
            height=grid.height,
            full_buildings=int(len(full_wgs)),
            clipped_buildings=int(len(clipped_wgs)),
            building_pixels=int(np.count_nonzero(height_arr > 0)),
            floor_field=args.floor_field,
            floor_height_m=float(args.floor_height_m),
            pybdshadow_roof=bool(args.pybdshadow_roof),
            pybdshadow_fallback_no_roof_on_stack_error=bool(args.pybdshadow_fallback_no_roof_on_stack_error),
            pybdshadow_roof_fallback_no_roof_used=bool(getattr(shadows, "attrs", {}).get("pybdshadow_roof_fallback_no_roof_used", False)),
            pybdshadow_include_building=bool(args.pybdshadow_include_building),
            pybdshadow_mode=args.pybdshadow_mode,
            pybdshadow_ensure_every_building=bool(args.pybdshadow_ensure_every_building),
            pybdshadow_reference=args.pybdshadow_reference,
            pybdshadow_topdown_formula="topdown_shadow = where(building_footprint == 1, roof_shadow, ground_shadow)",
            eval_domain=args.eval_domain,
            sun_vector_x=float(sun_vec[0]),
            sun_vector_y=float(sun_vec[1]),
            sun_vector_z=float(sun_vec[2]),
            read_full_vector_seconds=float(read_seconds),
            pybdshadow_seconds=float(pybd_seconds),
            pybdshadow_reused=bool(pybd_reused),
            pybdshadow_rasterize_seconds=float(py_rasterize_seconds),
            ours_seconds=float(ours_seconds),
            ours_reused=bool(ours_reused),
            evaluation_seconds=float(eval_seconds),
            pybdshadow_ground_shadow_pixels=int(np.count_nonzero(py_shadow_rasters["ground"] > 0)),
            pybdshadow_roof_shadow_pixels=int(np.count_nonzero(py_shadow_rasters["roof"] > 0)),
            pybdshadow_all_raw_shadow_pixels=int(np.count_nonzero(py_shadow_rasters["all_shadow"] > 0)),
            pybdshadow_topdown_shadow_pixels=int(np.count_nonzero(py_shadow_topdown > 0)),
            pybdshadow_topdown_ground_outside_building_pixels=int(np.count_nonzero((py_shadow_rasters["ground"] > 0) & (footprint_arr == 0))),
            pybdshadow_topdown_roof_inside_building_pixels=int(np.count_nonzero((py_shadow_rasters["roof"] > 0) & (footprint_arr > 0))),
            pybdshadow_reference_shadow_pixels=int(np.count_nonzero(py_shadow > 0)),
            ours_shadow_pixels=int(np.count_nonzero(ours_shadow > 0)),
            clipped_buildings_wgs84=str(clipped_wgs_path),
            clipped_buildings_projected=str(clipped_proj_path),
            crop_boundary=str(crop_path),
            height_raster=str(height_tif),
            footprint_raster=str(footprint_tif),
            pybdshadow_vector_raw=str(py_vector),
            pybdshadow_vector_ground=split_paths.get("ground", ""),
            pybdshadow_vector_roof=split_paths.get("roof", ""),
            pybdshadow_vector_all=split_paths.get("all_shadow", ""),
            pybdshadow_shadow_ground_raster=str(py_shadow_ground_tif),
            pybdshadow_shadow_roof_raster=str(py_shadow_roof_tif),
            pybdshadow_shadow_all_raw_raster=str(py_shadow_all_tif),
            pybdshadow_shadow_topdown_raster=str(py_shadow_topdown_tif),
            pybdshadow_reference_shadow_raster=str(py_shadow_tif),
            ours_sunlit_raster=str(ours_sunlit_tif),
            ours_shadow_raster=str(ours_shadow_tif),
            confusion_raster=str(confusion_tif),
            **metrics_all,
            **metrics_active,
        )
        records.append(record)
        pd.DataFrame(records).to_csv(city_partial_csv, index=False, encoding="utf-8-sig")
        print(
            f"[METRICS] IoU={record.get('iou_shadow', np.nan):.4f}, "
            f"F1={record.get('f1_shadow', np.nan):.4f}, "
            f"pybd={record['pybdshadow_seconds']:.2f}s, ours={record['ours_seconds']:.2f}s"
        )

    city_df = pd.DataFrame(records)
    city_csv = eval_dir / f"{city}_time_metrics.csv"
    city_xlsx = eval_dir / f"{city}_time_metrics.xlsx"
    city_df.to_csv(city_csv, index=False, encoding="utf-8-sig")
    try:
        city_df.to_excel(city_xlsx, index=False)
    except Exception as exc:
        warnings.warn(f"Failed to write Excel for {city}: {exc}")

    print(f"[CITY DONE] {city}: {time.perf_counter() - t_city0:.1f}s")
    return records


# =============================================================================
# CLI
# =============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="62-city center-10km pybdshadow vs ours multi-resolution shadow validation")
    p.add_argument("--input-root", type=str, default=os.path.join(os.environ.get('SHADE_SERVER_ROOT', os.environ.get('SHADE_DATA_ROOT', '.')), 'Validation/Shps'), help="Root folder containing irregular nested city vector files.")
    p.add_argument("--out-root", type=str, required=True, help="Output root folder.")
    p.add_argument("--vector-list-csv", type=str, default=None, help="Optional CSV with columns city,file[,layer].")
    p.add_argument("--layer", type=str, default=None, help="Optional layer name for GPKG input files if needed. Generated outputs are Shapefiles.")
    p.add_argument("--floor-field", type=str, default="Floor", help="Floor-count field. Default: Floor.")
    p.add_argument("--floor-height-m", type=float, default=3.0, help="Height per floor, m. height = Floor × this value.")
    p.add_argument("--input-crs-if-missing", type=str, default="EPSG:4326", help="CRS used if vector has no CRS.")
    p.add_argument("--target-crs", type=str, default=None, help="Optional fixed projected CRS. Default: estimate UTM per city.")

    p.add_argument("--year", type=int, default=2022, help="Simulation year.")
    p.add_argument("--months", type=str, default="3,6,9,12", help="Months, default 3,6,9,12.")
    p.add_argument("--hours", type=str, default="9-15", help="Local hours, default 9-15 inclusive.")
    p.add_argument("--local-tz", type=str, default="Asia/Shanghai", help="Local timezone before converting to UTC.")

    p.add_argument("--crop-size-m", type=float, default=10000.0, help="Square crop size around vector center, m. Default 10000.")
    p.add_argument("--resolution", type=float, default=10.0, help="Output/evaluation raster resolution in meters, e.g. 10, 5, 2.5. Default 10.")
    p.add_argument("--all-touched", action="store_true", help="Rasterize using all touched pixels; default uses pixel center.")

    p.add_argument("--pybdshadow-roof", action=argparse.BooleanOptionalAction, default=True, help="Pass roof=True/False to pybdshadow.bdshadow_sunlight. Default True so ground and roof shadows can be split.")
    p.add_argument("--pybdshadow-fallback-no-roof-on-stack-error", action=argparse.BooleanOptionalAction, default=False, help="If roof=True fails with pandas duplicate-column stack error inside pybdshadow, retry roof=False for that timestamp. Default False because this validation requires both ground and roof shadows.")
    p.add_argument("--pybdshadow-include-building", action=argparse.BooleanOptionalAction, default=False, help="Pass include_building to pybdshadow.bdshadow_sunlight. Default False to avoid rasterizing building outlines as shadows.")
    p.add_argument("--pybdshadow-reference", choices=["ground", "roof", "all", "topdown"], default="topdown", help="Which pybdshadow shadow type is used as the reference in metrics. Default topdown = corrected top-view shadow: outside buildings use ground shadow, inside buildings use roof shadow. 'all' keeps the raw ground+roof union only for diagnostics.")
    p.add_argument("--pybdshadow-mode", choices=["batch", "per-building"], default="batch", help="pybdshadow execution mode. batch is fast; per-building is slow but attempts/logs every building independently and writes *_per_building_status.csv.")
    p.add_argument("--pybdshadow-ensure-every-building", action="store_true", help="In per-building mode, if pybdshadow returns empty/fails for one building, generate a manual swept-footprint ground-shadow fallback and mark it in the status CSV. If used with batch mode, the script switches to per-building for that run.")
    p.add_argument("--eval-domain", choices=["ground", "roof", "all"], default="all", help="Pixel domain used for metrics: ground excludes building footprint; roof only building footprint; all uses the full grid. Default all.")
    p.add_argument("--geometry-precision", type=float, default=1e-6, help="Geometry precision cleaning before pybdshadow.")
    p.add_argument("--keep-multipart", action="store_true", help="Do not explode MultiPolygon geometries. Default explodes.")

    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Torch device for ours shadow slicing.")
    p.add_argument("--tile-size", type=int, default=0, help="Ours tile core size in pixels. 0 = full 10km raster at once.")
    p.add_argument("--tile-overlap", type=int, default=256, help="Overlap pixels if tile-size > 0.")
    p.add_argument("--min-sun-z", type=float, default=0.01, help="If sun vector z <= this, output no direct shadows for ours.")

    p.add_argument("--skip-existing", action="store_true", help="Reuse existing intermediate outputs when possible. Reused timings are NaN.")
    p.add_argument("--limit-cities", type=int, default=None, help="Process only first N city vector files for testing.")
    p.add_argument("--city-filter", type=str, default=None, help="Optional regex filter on inferred city name or file path.")
    p.add_argument("--test-one", action="store_true", help="Shortcut for debugging: process only one city and one local timestamp.")
    p.add_argument("--test-city-index", type=int, default=0, help="City index used by --test-one after optional --city-filter. Default 0.")
    p.add_argument("--test-month", type=int, default=3, help="Month used by --test-one. Default 3.")
    p.add_argument("--test-hour", type=int, default=9, help="Local hour used by --test-one. Default 9.")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    input_root = Path(args.input_root)
    out_root = ensure_dir(Path(args.out_root))
    if args.test_one:
        if not (1 <= int(args.test_month) <= 12):
            raise ValueError("--test-month must be in [1, 12]")
        if not (0 <= int(args.test_hour) <= 23):
            raise ValueError("--test-hour must be in [0, 23]")
        months = [int(args.test_month)]
        hours = [int(args.test_hour)]
    else:
        months = parse_int_list(args.months, 1, 12, "months")
        hours = parse_int_list(args.hours, 0, 23, "hours")

    city_vectors = discover_city_vectors(
        input_root=input_root,
        vector_list_csv=Path(args.vector_list_csv) if args.vector_list_csv else None,
        layer=args.layer,
    )
    if args.city_filter:
        pat = re.compile(args.city_filter)
        city_vectors = [cv for cv in city_vectors if pat.search(cv.city) or pat.search(str(cv.path))]
    if args.test_one:
        if not city_vectors:
            raise RuntimeError(f"No vector files found in {input_root}. Use --vector-list-csv or check --city-filter.")
        idx = int(args.test_city_index)
        if idx < 0 or idx >= len(city_vectors):
            raise IndexError(f"--test-city-index={idx} is out of range for {len(city_vectors)} matched city vector(s).")
        city_vectors = [city_vectors[idx]]
    elif args.limit_cities is not None:
        city_vectors = city_vectors[: int(args.limit_cities)]
    if not city_vectors:
        raise RuntimeError(f"No vector files found in {input_root}. Use --vector-list-csv or check --city-filter.")

    config_path = out_root / "run_config.json"
    config_path.write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 96)
    print("62-city center-10km pybdshadow vs ours multi-resolution validation, v12 Shapefile outputs + test-one + embedded solar")
    print("=" * 96)
    print(f"Input root : {input_root}")
    print(f"Output root: {out_root}")
    print(f"Vectors    : {len(city_vectors)}")
    print(f"Months     : {months}")
    print(f"Hours      : {hours}")
    if args.test_one:
        print(f"Test-one   : enabled; city_index={args.test_city_index}, month={months[0]}, hour={hours[0]}")
    print(f"Floor field: {args.floor_field}; height = Floor × {args.floor_height_m:g} m")
    print(f"Crop       : {args.crop_size_m:g} m × {args.crop_size_m:g} m; res={args.resolution:g} m ({resolution_tag(args.resolution)})")

    all_records: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []
    for city_vec in city_vectors:
        try:
            recs = process_city(city_vec, args, months, hours)
            all_records.extend(recs)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[FAILED] {city_vec.city}: {msg}")
            failures.append(dict(city=city_vec.city, path=str(city_vec.path), error=msg))
            pd.DataFrame(failures).to_csv(out_root / "failed_cities.csv", index=False, encoding="utf-8-sig")

        if all_records:
            df = pd.DataFrame(all_records)
            df.to_csv(out_root / "all_city_time_shadow_metrics.csv", index=False, encoding="utf-8-sig")
            try:
                df.to_excel(out_root / "all_city_time_shadow_metrics.xlsx", index=False)
            except Exception as exc:
                warnings.warn(f"Failed to write global Excel: {exc}")

    if failures:
        pd.DataFrame(failures).to_csv(out_root / "failed_cities.csv", index=False, encoding="utf-8-sig")

    print("\n[DONE]")
    print(f"Global metrics CSV : {out_root / 'all_city_time_shadow_metrics.csv'}")
    print(f"Global metrics XLSX: {out_root / 'all_city_time_shadow_metrics.xlsx'}")
    if failures:
        print(f"Failed cities      : {out_root / 'failed_cities.csv'}")


if __name__ == "__main__":
    main()
