#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
Nanjing dynamic-versus-static comparison by functional type for
physical / technical / deployable potential.

This script is adapted from the revenue comparison script, but the analysis
object is replaced by:
  1) physical potential
  2) technical potential
  3) deployable potential

For each potential stage, it produces:
  - boxplot of pixel-level potential per unit roof area
  - grouped bar plot of sum(potential) / sum(area)
  - grouped bar plot of total potential

The figures are saved in separate folders:
  OUT_DIR/figures/physical/
  OUT_DIR/figures/technical/
  OUT_DIR/figures/deployable/

The tables are saved in:
  OUT_DIR/tables/physical/
  OUT_DIR/tables/technical/
  OUT_DIR/tables/deployable/
  OUT_DIR/tables/all_potential_stage_summary.csv

Denominators
------------
The dual-denominator approach is retained; the physical stage uses dedicated rooftop-area files:
  - physical/Ours:  2.Statistic\Shadows_fixed\...\2018_roof_area_total.tif
  - physical/Static: 3.Analysis\Comparison\Shi et.al.,2025\RebuildResults\roof_area_1km_from_cbra.tif

Functional-type areas at the physical stage are the total rooftop area of each method × FR_type;
the technical / deployable stages use the denominators of the original script.

Numerators
----------
  - physical:
      Ours reads 3.Analysis\PV_Potential\Physical\Ours.tif;
      Static reads 3.Analysis\PV_Potential\Physical\Shi.tif.
      These are total physical-potential rasters; functional-type physical potential is
      allocated by type_area / total_area within each pixel.
  - technical:
      existing Nanjing 1 km technical rasters by functional type.
  - deployable:
      existing Nanjing 1 km deployable rasters by functional type.

Notes
-----
1. Potential rasters are treated as pixel totals, so alignment uses area-overlap-conserving allocation.
2. Physical rasters on a CRS different from the master grid should be reprojected to the same CRS first;
   the script handles same-CRS, north-up rasters with robust overlap alignment.
3. Box plots include only pixels with per-area > 0, so that zero-background pixels do not compress the distributions.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.features import geometry_mask

try:
    import geopandas as gpd
except Exception:
    gpd = None


# =============================================================================
# CONFIG
# =============================================================================

BASE_DIR = os.path.join(os.environ.get('SHADE_DRIVE_N', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/Comparison/Shi et.al.,2025/Nanjing_shi_vs_ours_mastergrid_v2')

# numerator potential files: dynamic output directory
# the oldone version is reproduced by setting this back to 01_ours_dynamic_areafixed_oldone.
OURS_POTENTIAL_DIR = os.path.join(BASE_DIR, "01_ours_dynamic")
SHI_DIR = os.path.join(BASE_DIR, "02_shi_static")

# denominator area files: area-fixed definition
OURS_AREA_DIR = os.path.join(BASE_DIR, "01_ours_dynamic_areafixed_oldone")

OUT_DIR = os.path.join(BASE_DIR, "05_potential_compare_by_type_dual_denom_use_total_physical_inputs")

# ----------------------------- physical inputs --------------------------------
# the physical stage reads the specified total physical-potential rasters directly.
# functional-type physical potential is allocated within this script by type_area / total_area.
PHYSICAL_OURS_TOTAL_TIF = os.path.join(os.environ.get('SHADE_DRIVE_N', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/PV_Potential/Physical/Ours.tif')
PHYSICAL_SHI_TOTAL_TIF = os.path.join(os.environ.get('SHADE_DRIVE_N', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/PV_Potential/Physical/Shi.tif')

PHYSICAL_TOTAL_FILES = {
    "ours": PHYSICAL_OURS_TOTAL_TIF,
    "shi": PHYSICAL_SHI_TOTAL_TIF,
}

# total rooftop area files for the physical stage.
# these two files are used only for physical-stage denominators and functional-type allocation;
# the technical/deployable stages use the denominators of the original script.
PHYSICAL_OURS_ROOF_TOTAL_TIF_1KM = (
    os.path.join(os.environ.get('SHADE_DRIVE_K', os.environ.get('SHADE_DATA_ROOT', '.')), '2.Statistic/Shadows_fixed/ShadowResults_1km_truearea/ShadowMaskedSunRadiation_Both_v2_utc_EULUC/OverallArea/Annual/2018_roof_area_total.tif')
)

PHYSICAL_SHI_ROOF_TOTAL_TIF_1KM = (
    os.path.join(os.environ.get('SHADE_DRIVE_N', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/Comparison/Shi et.al.,2025/RebuildResults/roof_area_1km_from_cbra.tif')
)

OURS_TECH_DIR = os.path.join(OURS_POTENTIAL_DIR, "technical", "1000m")
SHI_TECH_DIR = os.path.join(SHI_DIR, "technical", "1000m")

OURS_DEPLOY_DIR = os.path.join(OURS_POTENTIAL_DIR, "deployable", "1000m")
SHI_DEPLOY_DIR = os.path.join(SHI_DIR, "deployable", "1000m")

# Master grid. This should be the Nanjing 1 km grid used by all later products.
REF_PATH = os.path.join(OURS_TECH_DIR, "tech_ours_dynamic_total_1000m.tif")

# ----------------------------- denominators ----------------------------------
OURS_ORIGINAL_AREA_DIR = os.path.join(OURS_AREA_DIR, "original_type_area", "1000m")

# default total rooftop area for Static/Shi, set to the specified static rooftop-area file.
SHI_ROOF_TOTAL_TIF_1KM = PHYSICAL_SHI_ROOF_TOTAL_TIF_1KM

REBUILD_DIR_CANDIDATES = [
    os.path.join(os.environ.get('SHADE_DRIVE_N', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/Comparison/Shi et.al.,2025/RebuildResults_v2'),
    os.path.join(os.environ.get('SHADE_DRIVE_N', os.environ.get('SHADE_DATA_ROOT', '.')), '3.Analysis/Comparison/Shi et.al.,2025/RebuildResults'),
]

# ----------------------------- optional city mask -----------------------------
# recommended for national physical rasters; for technical/deployable rasters already clipped to Nanjing,
# the setting has little effect. CITY_NAME_FIELD is changed if the administrative field differs.
USE_CITY_MASK = True
CITY_SHP = os.path.join(os.environ.get('SHADE_DRIVE_N', os.environ.get('SHADE_DATA_ROOT', '.')), '1.SourceData/ShpRoIs/ChinaAdminDivisonSHP-master/3. City/city.shp')
CITY_NAME_FIELD = "ct_name"
CITY_NAME_KEYWORDS = ["南京", "南京市", "Nanjing"]
APPLY_CITY_MASK_TO_ALL_STAGES = True

# ----------------------------- groups and methods -----------------------------
TYPES = ["rural", "urban_residential", "industry", "public"]
GROUPS = TYPES + ["total"]
PATHS = ["ours", "shi"]
STAGES = ["physical", "technical", "deployable"]

GROUP_LABELS = {
    "rural": "Rural",
    "urban_residential": "Urban residential",
    "industry": "Industry",
    "public": "Public",
    "total": "Total",
}
PATH_LABELS = {
    "ours": "Ours",
    "shi": "Static",
}
STAGE_LABELS = {
    "physical": "Physical potential",
    "technical": "Technical potential",
    "deployable": "Deployable potential",
}

# Units only affect figure/table labels. They do not affect calculation.
STAGE_TOTAL_YLABEL = {
    "physical": "Total physical potential",
    "technical": "Total technical potential",
    "deployable": "Total deployable potential",
}
STAGE_PERAREA_YLABEL = {
    "physical": "Physical potential per roof area",
    "technical": "Technical potential per roof area",
    "deployable": "Deployable potential per roof area",
}

# ----------------------------- plotting and filtering -------------------------
RATIO_EPS = 1e-12
NODATA = -9999.0
MAX_POINTS_PER_GROUP = 30000
RANDOM_SEED = 42
FIG_DPI = 500
FONT_FAMILY = "Times New Roman"

# If False, zeros inside valid denominator are included in boxplots.
# In most rooftop potential maps, excluding zero avoids background/empty pixels
# compressing the distribution.
BOXPLOT_POSITIVE_ONLY = True

OURS_COLOR = "#F58518"
SHI_COLOR = "#4C78A8"


# =============================================================================
# BASIC UTILS
# =============================================================================

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def set_plot_style():
    plt.rcParams["font.family"] = FONT_FAMILY
    plt.rcParams["axes.unicode_minus"] = False


def maybe_downsample(values: np.ndarray, max_n: int = MAX_POINTS_PER_GROUP, seed: int = RANDOM_SEED) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size <= max_n:
        return values
    rng = np.random.default_rng(seed)
    idx = rng.choice(values.size, size=max_n, replace=False)
    return values[idx]


def clean_arr_from_dataset(ds: rasterio.DatasetReader) -> np.ndarray:
    arr = ds.read(1).astype(np.float64)
    if ds.nodata is not None:
        arr = np.where(arr == ds.nodata, 0.0, arr)
    arr = np.where(np.isclose(arr, NODATA), 0.0, arr)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr[arr < 0] = 0.0
    return arr


def read_arr(path: str) -> Tuple[np.ndarray, dict]:
    with rasterio.open(path) as ds:
        arr = clean_arr_from_dataset(ds)
        prof = ds.profile.copy()
    return arr, prof


def same_grid(ref_ds: rasterio.DatasetReader, src_ds: rasterio.DatasetReader) -> bool:
    return (
        ref_ds.crs == src_ds.crs
        and ref_ds.width == src_ds.width
        and ref_ds.height == src_ds.height
        and np.allclose(ref_ds.transform, src_ds.transform, rtol=0, atol=1e-9)
    )


def _is_north_up(transform) -> bool:
    return abs(transform.b) < 1e-12 and abs(transform.d) < 1e-12


def _bounds_from_transform(transform, width: int, height: int) -> Tuple[float, float, float, float]:
    left, top = transform.c, transform.f
    right = left + width * transform.a
    bottom = top + height * transform.e
    xmin, xmax = (left, right) if left <= right else (right, left)
    ymin, ymax = (bottom, top) if bottom <= top else (top, bottom)
    return xmin, ymin, xmax, ymax


def _cell_edges_x(transform, width: int) -> np.ndarray:
    return transform.c + np.arange(width + 1, dtype=np.float64) * transform.a


def _cell_edges_y(transform, height: int) -> np.ndarray:
    return transform.f + np.arange(height + 1, dtype=np.float64) * transform.e


def _overlap_len(a0: float, a1: float, b0: float, b1: float) -> float:
    lo = max(min(a0, a1), min(b0, b1))
    hi = min(max(a0, a1), max(b0, b1))
    return max(0.0, hi - lo)


def align_to_reference_with_zero_fill(src_path: str, ref_path: str) -> np.ndarray:
    """
    Align additive raster to reference grid.

    If grids are identical, read directly.
    If CRS is same and rasters are north-up, distribute source cell total by
    geometric overlap area. This is safer than bilinear for cell-total rasters.
    """
    with rasterio.open(ref_path) as ref, rasterio.open(src_path) as src:
        if src.crs != ref.crs:
            raise ValueError(
                f"CRS mismatch: {src.crs} vs {ref.crs}\n"
                f"Please reproject source first: {src_path}"
            )
        if not _is_north_up(src.transform) or not _is_north_up(ref.transform):
            raise ValueError("Only north-up rasters are supported.")

        if same_grid(ref, src):
            return clean_arr_from_dataset(src)

        src_arr = clean_arr_from_dataset(src)
        dst_arr = np.zeros((ref.height, ref.width), dtype=np.float64)

        src_x_edges = _cell_edges_x(src.transform, src.width)
        src_y_edges = _cell_edges_y(src.transform, src.height)
        ref_x_edges = _cell_edges_x(ref.transform, ref.width)
        ref_y_edges = _cell_edges_y(ref.transform, ref.height)

        src_bounds = _bounds_from_transform(src.transform, src.width, src.height)
        ref_bounds = _bounds_from_transform(ref.transform, ref.width, ref.height)

        inter_xmin = max(src_bounds[0], ref_bounds[0])
        inter_ymin = max(src_bounds[1], ref_bounds[1])
        inter_xmax = min(src_bounds[2], ref_bounds[2])
        inter_ymax = min(src_bounds[3], ref_bounds[3])

        if inter_xmax <= inter_xmin or inter_ymax <= inter_ymin:
            return dst_arr

        src_rows = [
            i for i in range(src.height)
            if _overlap_len(src_y_edges[i], src_y_edges[i + 1], inter_ymin, inter_ymax) > 0
        ]
        src_cols = [
            j for j in range(src.width)
            if _overlap_len(src_x_edges[j], src_x_edges[j + 1], inter_xmin, inter_xmax) > 0
        ]

        ref_col_candidates = {}
        for j in src_cols:
            cand = [
                c for c in range(ref.width)
                if _overlap_len(src_x_edges[j], src_x_edges[j + 1], ref_x_edges[c], ref_x_edges[c + 1]) > 0
            ]
            if cand:
                ref_col_candidates[j] = (cand[0], cand[-1])

        ref_row_candidates = {}
        for i in src_rows:
            cand = [
                r for r in range(ref.height)
                if _overlap_len(src_y_edges[i], src_y_edges[i + 1], ref_y_edges[r], ref_y_edges[r + 1]) > 0
            ]
            if cand:
                ref_row_candidates[i] = (cand[0], cand[-1])

        for i in src_rows:
            if i not in ref_row_candidates:
                continue
            sy0, sy1 = src_y_edges[i], src_y_edges[i + 1]
            y_span = abs(sy1 - sy0)
            r0, r1 = ref_row_candidates[i]

            for j in src_cols:
                if j not in ref_col_candidates:
                    continue
                v = src_arr[i, j]
                if not np.isfinite(v) or abs(v) <= 0:
                    continue

                sx0, sx1 = src_x_edges[j], src_x_edges[j + 1]
                x_span = abs(sx1 - sx0)
                src_area = x_span * y_span
                if src_area <= 0:
                    continue

                c0, c1 = ref_col_candidates[j]
                for rr in range(r0, r1 + 1):
                    oy = _overlap_len(sy0, sy1, ref_y_edges[rr], ref_y_edges[rr + 1])
                    if oy <= 0:
                        continue
                    for cc in range(c0, c1 + 1):
                        ox = _overlap_len(sx0, sx1, ref_x_edges[cc], ref_x_edges[cc + 1])
                        if ox <= 0:
                            continue
                        dst_arr[rr, cc] += v * ((ox * oy) / src_area)

        return dst_arr


def align_fraction_to_reference(
    src_path: str,
    ref_path: str,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    """
    Align fraction raster such as FR to reference grid.
    Fractions are clipped to [0, 1].
    """
    with rasterio.open(ref_path) as ref, rasterio.open(src_path) as src:
        if src.crs != ref.crs:
            raise ValueError(f"CRS mismatch for fraction raster: {src_path}")
        if same_grid(ref, src):
            arr = src.read(1).astype(np.float64)
            if src.nodata is not None:
                arr = np.where(arr == src.nodata, 0.0, arr)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            return np.clip(arr, 0.0, 1.0)

        dst_arr = np.zeros((ref.height, ref.width), dtype=np.float64)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst_arr,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=ref.transform,
            dst_crs=ref.crs,
            dst_nodata=0.0,
            resampling=resampling,
        )
        dst_arr = np.nan_to_num(dst_arr, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(dst_arr, 0.0, 1.0)


def _align_array_from_srcgrid_to_ref(src_arr: np.ndarray, src_grid_path: str, ref_path: str) -> np.ndarray:
    """
    Align an in-memory additive array from src_grid_path grid to ref_path grid.
    """
    with rasterio.open(src_grid_path) as src, rasterio.open(ref_path) as ref:
        if src.crs != ref.crs:
            raise ValueError("CRS mismatch")
        if not _is_north_up(src.transform) or not _is_north_up(ref.transform):
            raise ValueError("Only north-up rasters are supported")
        if same_grid(ref, src):
            return np.nan_to_num(src_arr, nan=0.0, posinf=0.0, neginf=0.0).copy()

        src_arr = np.nan_to_num(src_arr, nan=0.0, posinf=0.0, neginf=0.0)
        dst_arr = np.zeros((ref.height, ref.width), dtype=np.float64)

        src_x_edges = _cell_edges_x(src.transform, src.width)
        src_y_edges = _cell_edges_y(src.transform, src.height)
        ref_x_edges = _cell_edges_x(ref.transform, ref.width)
        ref_y_edges = _cell_edges_y(ref.transform, ref.height)

        src_bounds = _bounds_from_transform(src.transform, src.width, src.height)
        ref_bounds = _bounds_from_transform(ref.transform, ref.width, ref.height)

        inter_xmin = max(src_bounds[0], ref_bounds[0])
        inter_ymin = max(src_bounds[1], ref_bounds[1])
        inter_xmax = min(src_bounds[2], ref_bounds[2])
        inter_ymax = min(src_bounds[3], ref_bounds[3])

        if inter_xmax <= inter_xmin or inter_ymax <= inter_ymin:
            return dst_arr

        src_rows = [
            i for i in range(src.height)
            if _overlap_len(src_y_edges[i], src_y_edges[i + 1], inter_ymin, inter_ymax) > 0
        ]
        src_cols = [
            j for j in range(src.width)
            if _overlap_len(src_x_edges[j], src_x_edges[j + 1], inter_xmin, inter_xmax) > 0
        ]

        ref_col_candidates = {}
        for j in src_cols:
            sx0, sx1 = src_x_edges[j], src_x_edges[j + 1]
            cand = [
                c for c in range(ref.width)
                if _overlap_len(sx0, sx1, ref_x_edges[c], ref_x_edges[c + 1]) > 0
            ]
            if cand:
                ref_col_candidates[j] = (cand[0], cand[-1])

        ref_row_candidates = {}
        for i in src_rows:
            sy0, sy1 = src_y_edges[i], src_y_edges[i + 1]
            cand = [
                r for r in range(ref.height)
                if _overlap_len(sy0, sy1, ref_y_edges[r], ref_y_edges[r + 1]) > 0
            ]
            if cand:
                ref_row_candidates[i] = (cand[0], cand[-1])

        for i in src_rows:
            if i not in ref_row_candidates:
                continue
            sy0, sy1 = src_y_edges[i], src_y_edges[i + 1]
            y_span = abs(sy1 - sy0)
            r0, r1 = ref_row_candidates[i]

            for j in src_cols:
                if j not in ref_col_candidates:
                    continue
                v = src_arr[i, j]
                if not np.isfinite(v) or abs(v) <= 0:
                    continue

                sx0, sx1 = src_x_edges[j], src_x_edges[j + 1]
                x_span = abs(sx1 - sx0)
                src_area = x_span * y_span
                if src_area <= 0:
                    continue

                c0, c1 = ref_col_candidates[j]
                for rr in range(r0, r1 + 1):
                    oy = _overlap_len(sy0, sy1, ref_y_edges[rr], ref_y_edges[rr + 1])
                    if oy <= 0:
                        continue
                    for cc in range(c0, c1 + 1):
                        ox = _overlap_len(sx0, sx1, ref_x_edges[cc], ref_x_edges[cc + 1])
                        if ox <= 0:
                            continue
                        dst_arr[rr, cc] += v * ((ox * oy) / src_area)

        return dst_arr


def divide_by_area(arr: np.ndarray, area_arr: np.ndarray, nodata: float = NODATA) -> np.ndarray:
    out = np.full(arr.shape, nodata, dtype=np.float64)
    valid = np.isfinite(arr) & np.isfinite(area_arr) & (area_arr > RATIO_EPS)
    out[valid] = arr[valid] / area_arr[valid]
    return out


# =============================================================================
# PATHS
# =============================================================================

def get_fr_tif(typ: str) -> str:
    mp = {
        "rural": "FR_rural_1km.tif",
        "urban_residential": "FR_urban_residential_1km.tif",
        "industry": "FR_industry_1km.tif",
        "public": "FR_public_1km.tif",
    }
    for root in REBUILD_DIR_CANDIDATES:
        p = os.path.join(root, mp[typ])
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"FR tif not found for {typ} in: {REBUILD_DIR_CANDIDATES}")


def get_physical_tif(path_name: str, typ: str) -> Optional[str]:
    """
    Return configured physical total-potential raster.

    The current physical inputs are total rasters only:
      - Ours : PHYSICAL_OURS_TOTAL_TIF
      - Static/Shi : PHYSICAL_SHI_TOTAL_TIF

    For functional types, the physical potential is derived in
    build_physical_potential_arrays() by area-share allocation, so this
    function only returns a path for group="total".
    """
    if typ != "total":
        return None
    if path_name in PHYSICAL_TOTAL_FILES:
        return PHYSICAL_TOTAL_FILES[path_name]
    raise ValueError(path_name)

def get_potential_tif(stage: str, path_name: str, typ: str) -> str:
    """Return existing technical/deployable raster path."""
    if stage == "physical":
        p = get_physical_tif(path_name, typ)
        if p is None:
            raise FileNotFoundError(
                f"Physical file is not explicitly configured for path={path_name}, type={typ}."
            )
        return p

    if stage == "technical":
        if path_name == "ours":
            return os.path.join(OURS_TECH_DIR, f"tech_ours_dynamic_{typ}_1000m.tif")
        return os.path.join(SHI_TECH_DIR, f"tech_shi_static_{typ}_1000m.tif")

    if stage == "deployable":
        if path_name == "ours":
            return os.path.join(OURS_DEPLOY_DIR, f"deployable_ours_dynamic_{typ}_1000m.tif")
        return os.path.join(SHI_DEPLOY_DIR, f"deployable_shi_static_{typ}_1000m.tif")

    raise ValueError(stage)


# =============================================================================
# MASK AND DENOMINATORS
# =============================================================================

def build_city_mask(ref_path: str) -> Optional[np.ndarray]:
    if not USE_CITY_MASK:
        return None

    if gpd is None:
        raise ImportError("geopandas is required when USE_CITY_MASK=True.")

    if not os.path.exists(CITY_SHP):
        raise FileNotFoundError(CITY_SHP)

    gdf = gpd.read_file(CITY_SHP)
    if gdf.empty:
        raise RuntimeError(f"Empty city shapefile: {CITY_SHP}")

    if CITY_NAME_FIELD and CITY_NAME_FIELD in gdf.columns:
        sel = gdf[CITY_NAME_FIELD].astype(str).apply(
            lambda x: any(k in x for k in CITY_NAME_KEYWORDS)
        )
    else:
        str_cols = [
            c for c in gdf.columns
            if c != gdf.geometry.name and gdf[c].dtype == object
        ]
        if not str_cols:
            raise RuntimeError("No string field found for city selection.")
        sel = np.zeros(len(gdf), dtype=bool)
        for c in str_cols:
            sel |= gdf[c].astype(str).apply(
                lambda x: any(k in x for k in CITY_NAME_KEYWORDS)
            ).to_numpy()

    city = gdf.loc[sel].copy()
    if city.empty:
        raise RuntimeError(
            f"Cannot find city by CITY_NAME_KEYWORDS={CITY_NAME_KEYWORDS}. "
            f"Please check CITY_NAME_FIELD={CITY_NAME_FIELD}."
        )

    with rasterio.open(ref_path) as ref:
        city = city.to_crs(ref.crs)
        mask = geometry_mask(
            [city.unary_union],
            out_shape=(ref.height, ref.width),
            transform=ref.transform,
            invert=True,
            all_touched=True,
        )

    return mask.astype(bool)


def apply_mask(arr: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    if mask is None:
        return arr
    return np.where(mask, arr, 0.0)



def build_fr_type_denoms_from_roof_total(
    roof_total_tif: str,
    ref_path: str,
    mask: Optional[np.ndarray],
) -> Dict[str, np.ndarray]:
    """
    Build total and functional-type roof-area denominators from one total roof-area raster.

    total:
        aligned roof_total_tif

    functional type:
        roof_total_tif × FR_type

    The multiplication is done on the roof-area source grid first, then the
    cell-total type area is conservatively aligned to the reference grid.
    """
    if not os.path.exists(roof_total_tif):
        raise FileNotFoundError(roof_total_tif)

    out: Dict[str, np.ndarray] = {}

    with rasterio.open(roof_total_tif) as roof_ds:
        roof_arr = clean_arr_from_dataset(roof_ds)

    roof_ref = _align_array_from_srcgrid_to_ref(roof_arr, roof_total_tif, ref_path)
    out["total"] = apply_mask(roof_ref, mask)

    for typ in TYPES:
        fr_arr_srcgrid = align_fraction_to_reference(
            get_fr_tif(typ),
            roof_total_tif,
            resampling=Resampling.bilinear,
        )
        type_area_src = roof_arr * fr_arr_srcgrid
        type_area_ref = _align_array_from_srcgrid_to_ref(type_area_src, roof_total_tif, ref_path)
        out[typ] = apply_mask(type_area_ref, mask)

    return out


def build_physical_type_area_denoms(ref_path: str, mask: Optional[np.ndarray]) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Denominators used only by the physical stage.

    Ours and Static use different total roof-area sources, then split to
    functional types using the same FR maps as the rest of the script.
    """
    return {
        "ours": build_fr_type_denoms_from_roof_total(
            PHYSICAL_OURS_ROOF_TOTAL_TIF_1KM,
            ref_path,
            mask,
        ),
        "shi": build_fr_type_denoms_from_roof_total(
            PHYSICAL_SHI_ROOF_TOTAL_TIF_1KM,
            ref_path,
            mask,
        ),
    }


def build_ours_original_denoms(ref_path: str, mask: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}

    for typ in TYPES:
        p = os.path.join(OURS_ORIGINAL_AREA_DIR, f"roof_area_original_{typ}_1000m.tif")
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        out[typ] = apply_mask(align_to_reference_with_zero_fill(p, ref_path), mask)

    total_p = os.path.join(OURS_ORIGINAL_AREA_DIR, "roof_area_original_total_1000m.tif")
    if not os.path.exists(total_p):
        raise FileNotFoundError(total_p)
    out["total"] = apply_mask(align_to_reference_with_zero_fill(total_p, ref_path), mask)

    return out


def build_shi_fr_denoms(ref_path: str, mask: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
    return build_fr_type_denoms_from_roof_total(
        SHI_ROOF_TOTAL_TIF_1KM,
        ref_path,
        mask,
    )

def build_dual_type_area_denoms(ref_path: str, mask: Optional[np.ndarray]) -> Dict[str, Dict[str, np.ndarray]]:
    return {
        "ours": build_ours_original_denoms(ref_path, mask),
        "shi": build_shi_fr_denoms(ref_path, mask),
    }


# =============================================================================
# POTENTIAL ARRAYS
# =============================================================================

def build_physical_potential_arrays(
    ref_path: str,
    mask: Optional[np.ndarray],
    denom_map: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Build physical potential arrays from the two total physical-potential rasters.

    Because the configured physical inputs are total rasters rather than
    pre-split functional-type rasters, the functional-type physical potential
    is allocated pixel by pixel according to:

        physical_type = physical_total × area_type / area_total

    where area_total and area_type come from the physical-stage denominator
    map built from the method-specific roof-area raster.
    """
    out: Dict[str, Dict[str, np.ndarray]] = {"ours": {}, "shi": {}}

    for path_name in PATHS:
        p = PHYSICAL_TOTAL_FILES.get(path_name)
        if p is None or not os.path.exists(p):
            raise FileNotFoundError(
                f"Physical total file not found for path={path_name}: {p}; "
                f"please check PHYSICAL_TOTAL_FILES."
            )

        print(f"[READ] physical total {path_name}: {p}")
        total_arr = align_to_reference_with_zero_fill(p, ref_path)
        total_arr = apply_mask(total_arr, mask)
        out[path_name]["total"] = total_arr

        total_area = denom_map[path_name]["total"]
        valid = np.isfinite(total_arr) & np.isfinite(total_area) & (total_area > RATIO_EPS)

        for typ in TYPES:
            type_area = denom_map[path_name][typ]
            frac = np.zeros_like(total_arr, dtype=np.float64)
            np.divide(
                type_area,
                total_area,
                out=frac,
                where=valid & np.isfinite(type_area) & (type_area >= 0),
            )
            frac = np.nan_to_num(frac, nan=0.0, posinf=0.0, neginf=0.0)
            frac = np.clip(frac, 0.0, 1.0)
            out[path_name][typ] = total_arr * frac

    return out

def build_existing_stage_potential_arrays(stage: str, ref_path: str, mask: Optional[np.ndarray]) -> Dict[str, Dict[str, np.ndarray]]:
    out: Dict[str, Dict[str, np.ndarray]] = {"ours": {}, "shi": {}}

    for path_name in PATHS:
        for typ in GROUPS:
            p = get_potential_tif(stage, path_name, typ)
            if not os.path.exists(p):
                raise FileNotFoundError(p)
            arr = align_to_reference_with_zero_fill(p, ref_path)
            if APPLY_CITY_MASK_TO_ALL_STAGES:
                arr = apply_mask(arr, mask)
            out[path_name][typ] = arr

    return out


def build_stage_potential_arrays(
    stage: str,
    ref_path: str,
    mask: Optional[np.ndarray],
    denom_map: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    if stage == "physical":
        if denom_map is None:
            raise ValueError("physical stage requires denom_map for area-share allocation.")
        return build_physical_potential_arrays(ref_path, mask, denom_map)
    if stage in ["technical", "deployable"]:
        return build_existing_stage_potential_arrays(stage, ref_path, mask)
    raise ValueError(stage)


# =============================================================================
# PLOTS
# =============================================================================

def grouped_boxplot_compare(
    data_map: Dict[str, Dict[str, np.ndarray]],
    title: str,
    ylabel: str,
    out_png: str,
):
    set_plot_style()
    groups = [g for g in GROUPS if g in data_map]

    fig, ax = plt.subplots(figsize=(6, 3), dpi=FIG_DPI)
    positions, data, colors = [], [], []
    order = [("ours", -0.18), ("shi", 0.18)]
    step, width = 1.0, 0.28

    for i, g in enumerate(groups):
        base = i * step + 1
        for p, off in order:
            vals = maybe_downsample(data_map[g].get(p, np.array([], dtype=float)))
            if vals.size == 0:
                continue
            positions.append(base + off)
            data.append(vals)
            colors.append(OURS_COLOR if p == "ours" else SHI_COLOR)

    if not data:
        print(f"[WARN] No data for boxplot: {out_png}")
        return

    bp = ax.boxplot(data, positions=positions, widths=width, patch_artist=True, showfliers=False)

    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.65)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.2)

    ax.set_xticks([i * step + 1 for i in range(len(groups))])
    ax.set_xticklabels([GROUP_LABELS.get(g, g) for g in groups], rotation=0)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor=OURS_COLOR, alpha=0.65, label=PATH_LABELS["ours"]),
            Patch(facecolor=SHI_COLOR, alpha=0.65, label=PATH_LABELS["shi"]),
        ],
        frameon=False,
    )

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def grouped_meanbar_compare(
    mean_df: pd.DataFrame,
    value_col: str,
    title: str,
    ylabel: str,
    out_png: str,
):
    set_plot_style()
    groups = [g for g in GROUPS if g in set(mean_df["group"].unique())]

    ours = [
        float(mean_df[(mean_df["group"] == g) & (mean_df["path"] == "ours")][value_col].iloc[0])
        for g in groups
    ]
    shi = [
        float(mean_df[(mean_df["group"] == g) & (mean_df["path"] == "shi")][value_col].iloc[0])
        for g in groups
    ]

    x = np.arange(len(groups))
    w = 0.36

    fig, ax = plt.subplots(figsize=(6, 3), dpi=FIG_DPI)
    ax.bar(x - w / 2, ours, width=w, label=PATH_LABELS["ours"], alpha=0.85, color=OURS_COLOR)
    ax.bar(x + w / 2, shi, width=w, label=PATH_LABELS["shi"], alpha=0.85, color=SHI_COLOR)

    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABELS.get(g, g) for g in groups])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def grouped_totalbar_compare(
    sum_df: pd.DataFrame,
    value_col: str,
    title: str,
    ylabel: str,
    out_png: str,
):
    set_plot_style()
    groups = [g for g in GROUPS if g in set(sum_df["group"].unique())]

    ours = [
        float(sum_df[(sum_df["group"] == g) & (sum_df["path"] == "ours")][value_col].iloc[0])
        for g in groups
    ]
    shi = [
        float(sum_df[(sum_df["group"] == g) & (sum_df["path"] == "shi")][value_col].iloc[0])
        for g in groups
    ]

    x = np.arange(len(groups))
    w = 0.36

    fig, ax = plt.subplots(figsize=(6, 3), dpi=FIG_DPI)
    ax.bar(x - w / 2, ours, width=w, label=PATH_LABELS["ours"], alpha=0.85, color=OURS_COLOR)
    ax.bar(x + w / 2, shi, width=w, label=PATH_LABELS["shi"], alpha=0.85, color=SHI_COLOR)

    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABELS.get(g, g) for g in groups])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# ANALYSIS
# =============================================================================

def summarize_stage(
    stage: str,
    potential_map: Dict[str, Dict[str, np.ndarray]],
    denom_map: Dict[str, Dict[str, np.ndarray]],
    table_dir: str,
    fig_dir: str,
) -> pd.DataFrame:
    ensure_dir(table_dir)
    ensure_dir(fig_dir)

    summary_rows: List[dict] = []
    mean_rows: List[dict] = []
    box_data: Dict[str, Dict[str, np.ndarray]] = {}

    for group in GROUPS:
        box_data[group] = {}

        for path_name in PATHS:
            potential_arr = potential_map[path_name][group]
            denom = denom_map[path_name][group]

            valid_area = np.isfinite(denom) & (denom > RATIO_EPS)
            valid_potential = np.isfinite(potential_arr)

            per_m2 = divide_by_area(potential_arr, denom, nodata=NODATA)

            valid_pix = (
                np.isfinite(per_m2)
                & (per_m2 != NODATA)
                & valid_area
                & valid_potential
            )
            if BOXPLOT_POSITIVE_ONLY:
                valid_pix &= per_m2 > 0

            vals = per_m2[valid_pix]
            box_data[group][path_name] = vals

            sum_potential = float(np.nansum(potential_arr[valid_potential]))
            sum_area = float(np.nansum(denom[valid_area])) if np.any(valid_area) else np.nan
            sum_div_sum_area = (
                float(sum_potential / sum_area)
                if np.isfinite(sum_area) and sum_area > RATIO_EPS
                else np.nan
            )

            mean_rows.append({
                "stage": stage,
                "group": group,
                "path": path_name,
                "sum_potential_div_sum_area": sum_div_sum_area,
            })

            summary_rows.append({
                "stage": stage,
                "group": group,
                "path": path_name,
                "sum_potential": sum_potential,
                "sum_area_m2": sum_area,
                "sum_potential_div_sum_area": sum_div_sum_area,
                "valid_area_pixel_count": int(np.sum(valid_area)),
                "boxplot_pixel_count": int(np.sum(valid_pix)),
                "pixel_mean": float(np.nanmean(vals)) if vals.size > 0 else np.nan,
                "pixel_median": float(np.nanmedian(vals)) if vals.size > 0 else np.nan,
                "pixel_p25": float(np.nanpercentile(vals, 25)) if vals.size > 0 else np.nan,
                "pixel_p75": float(np.nanpercentile(vals, 75)) if vals.size > 0 else np.nan,
                "pixel_min": float(np.nanmin(vals)) if vals.size > 0 else np.nan,
                "pixel_max": float(np.nanmax(vals)) if vals.size > 0 else np.nan,
            })

    summary_df = pd.DataFrame(summary_rows)
    mean_df = pd.DataFrame(mean_rows)

    summary_csv = os.path.join(table_dir, f"{stage}_potential_by_type_dual_denom_summary.csv")
    mean_csv = os.path.join(table_dir, f"{stage}_potential_meanbar_summary.csv")
    pivot_csv = os.path.join(table_dir, f"{stage}_potential_total_amount_pivot.csv")

    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    mean_df.to_csv(mean_csv, index=False, encoding="utf-8-sig")

    pivot_df = summary_df.pivot(index="group", columns="path", values="sum_potential").reset_index()
    if "ours" in pivot_df.columns and "shi" in pivot_df.columns:
        pivot_df["diff_ours_minus_shi"] = pivot_df["ours"] - pivot_df["shi"]
        pivot_df["diff_ratio_ours_minus_shi_over_ours"] = np.where(
            np.abs(pivot_df["ours"]) > RATIO_EPS,
            (pivot_df["ours"] - pivot_df["shi"]) / pivot_df["ours"],
            np.nan,
        )
    pivot_df.to_csv(pivot_csv, index=False, encoding="utf-8-sig")

    # Figures
    stage_name = STAGE_LABELS.get(stage, stage)

    grouped_boxplot_compare(
        box_data,
        title=f"{stage_name} per roof area by type",
        ylabel=STAGE_PERAREA_YLABEL.get(stage, "Potential per roof area"),
        out_png=os.path.join(fig_dir, f"boxplot_{stage}_potential_per_m2roof.png"),
    )

    grouped_meanbar_compare(
        mean_df,
        value_col="sum_potential_div_sum_area",
        title=f"sum({stage_name.lower()}) / sum(area) by type",
        ylabel=STAGE_PERAREA_YLABEL.get(stage, "Potential per roof area"),
        out_png=os.path.join(fig_dir, f"meanbar_{stage}_potential_per_m2roof.png"),
    )

    grouped_totalbar_compare(
        summary_df,
        value_col="sum_potential",
        title=f"Total {stage_name.lower()} by type",
        ylabel=STAGE_TOTAL_YLABEL.get(stage, "Total potential"),
        out_png=os.path.join(fig_dir, f"totalbar_{stage}_potential_total.png"),
    )

    return summary_df


def save_denominator_summary(denom_map: Dict[str, Dict[str, np.ndarray]], out_csv: str):
    rows = []
    for path_name in PATHS:
        for group in GROUPS:
            denom = denom_map[path_name][group]
            valid = np.isfinite(denom) & (denom > RATIO_EPS)
            rows.append({
                "path": path_name,
                "group": group,
                "sum_area_m2": float(np.nansum(denom[valid])) if np.any(valid) else np.nan,
                "pixel_count": int(np.sum(valid)),
            })
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")


# =============================================================================
# MAIN
# =============================================================================

def main():
    ensure_dir(OUT_DIR)

    all_table_dir = ensure_dir(os.path.join(OUT_DIR, "tables"))
    all_fig_dir = ensure_dir(os.path.join(OUT_DIR, "figures"))

    if not os.path.exists(REF_PATH):
        raise FileNotFoundError(f"REF_PATH does not exist: {REF_PATH}")

    print("=" * 92)
    print("Nanjing potential comparison by type: physical / technical / deployable")
    print(f"OUT_DIR  : {OUT_DIR}")
    print(f"REF_PATH : {REF_PATH}")
    print("=" * 92)

    city_mask = build_city_mask(REF_PATH) if USE_CITY_MASK else None
    if city_mask is not None:
        print(f"[MASK] valid city pixels = {int(np.sum(city_mask))}")

    print("[BUILD] default dual denominator maps for technical/deployable")
    default_denom_map = build_dual_type_area_denoms(
        REF_PATH,
        city_mask if APPLY_CITY_MASK_TO_ALL_STAGES else None,
    )
    save_denominator_summary(
        default_denom_map,
        os.path.join(all_table_dir, "denominator_area_summary_default_technical_deployable.csv"),
    )

    print("[BUILD] physical-stage denominator maps from configured total roof-area files")
    physical_denom_map = build_physical_type_area_denoms(
        REF_PATH,
        city_mask if APPLY_CITY_MASK_TO_ALL_STAGES else None,
    )
    save_denominator_summary(
        physical_denom_map,
        os.path.join(all_table_dir, "denominator_area_summary_physical.csv"),
    )

    all_summary = []

    for stage in STAGES:
        print("\n" + "-" * 92)
        print(f"[STAGE] {stage}")
        print("-" * 92)

        stage_table_dir = ensure_dir(os.path.join(all_table_dir, stage))
        stage_fig_dir = ensure_dir(os.path.join(all_fig_dir, stage))

        mask_for_stage = city_mask if (stage == "physical" or APPLY_CITY_MASK_TO_ALL_STAGES) else None

        stage_denom_map = physical_denom_map if stage == "physical" else default_denom_map

        print(f"[BUILD] potential maps for {stage}")
        potential_map = build_stage_potential_arrays(
            stage,
            REF_PATH,
            mask_for_stage,
            denom_map=stage_denom_map if stage == "physical" else None,
        )

        print(f"[SUMMARIZE] {stage}")
        stage_summary = summarize_stage(
            stage=stage,
            potential_map=potential_map,
            denom_map=stage_denom_map,
            table_dir=stage_table_dir,
            fig_dir=stage_fig_dir,
        )
        all_summary.append(stage_summary)

    all_summary_df = pd.concat(all_summary, ignore_index=True)
    all_summary_df.to_csv(
        os.path.join(all_table_dir, "all_potential_stage_summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    all_summary_df.to_excel(
        os.path.join(all_table_dir, "all_potential_stage_summary.xlsx"),
        index=False,
    )

    print("\n[DONE]")
    print(f"Tables saved to : {all_table_dir}")
    print(f"Figures saved to: {all_fig_dir}")
    print("Stage-specific figures:")
    for stage in STAGES:
        print(f"  - {os.path.join(all_fig_dir, stage)}")


if __name__ == "__main__":
    main()
