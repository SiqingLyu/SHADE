# -*- coding: utf-8 -*-
r"""
evaluate_building_height_products_61cities_preprocessed_ours.py

Purpose
-------
Evaluate multiple 10 m building-height products against city-level building-floor
truth rasters, and compare product accuracy across height bins and low/mid/high
building groups.

The script expects the following data structure, e.g.:
  Truth floors: Dataset\BACKUP\10Experiments\Label_bk0_nodata0\Aomen.tif
  3DGloBFP height: Dataset\BACKUP\10Experiments\3DGloBFP\Aomen.tif
  Our preprocessed city-level product:
      Buffer\Metrics\61_WGS\WholeYearUnet_84\Aomen.tif

Main operations
---------------
1) For each city truth raster, read the corresponding preprocessed Ours raster
   and warp/resample it exactly onto the truth grid.
2) Convert floor truth and Ours floor prediction to height by multiplying by 3 m
   when OURS_INPUT_UNIT = "floor". If Ours is already in metres, set
   OURS_INPUT_UNIT = "height_m".
3) Align other height products to the truth grid.
4) Filter invalid samples: truth/prediction <= 0, non-finite, or >= 255 m are excluded.
5) Compute RMSE, MAE, Bias, R, R2, nRMSE, MAPE, etc. by city, by height bin,
   and by low/mid/high height groups.
6) Draw product-comparison plots across height bins.

Dependencies
------------
Recommended conda packages:
  conda install -c conda-forge gdal numpy pandas matplotlib openpyxl

Notes
-----
- The truth raster stores number of floors/layers. Height truth = floors * 3.
- The preprocessed Ours rasters can store either number of floors/layers or height
  in metres. Set OURS_INPUT_UNIT accordingly.
- 3DGloBFP, CMAB, CNBH and GABLE are assumed to store height directly in metres.
- Default height bins use right-closed intervals, e.g. 1-3 means 1 < h <= 3.
  This includes a 1-floor building after conversion (h = 3 m) in the first bin.
"""

from __future__ import annotations

import csv
import math
import os
import re
import sys
import glob
import shutil
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Use a non-interactive backend for batch plotting.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from osgeo import gdal, osr
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "Cannot import GDAL. Please install it first, e.g.\n"
        "  conda install -c conda-forge gdal numpy pandas matplotlib openpyxl\n"
        f"Original error: {exc}"
    )

# =============================================================================
# 0. USER CONFIGURATION
# =============================================================================

CONFIG = {
    # -------------------------------------------------------------------------
    # Input roots
    # -------------------------------------------------------------------------
    # City-level truth rasters. Each raster stores building floors/layers.
    "TRUTH_DIR": os.path.join(os.environ.get('SHADE_DRIVE_D', os.environ.get('SHADE_DATA_ROOT', '.')), 'Dataset/BACKUP/10Experiments/Label_bk0_nodata0'),

    # Product rasters. File name is assumed to be {city}.tif, e.g. Aomen.tif.
    # These products are assumed to store height in metres.
    "PRODUCT_ROOTS_HEIGHT_M": {
        "3DGloBFP": os.path.join(os.environ.get('SHADE_DRIVE_D', os.environ.get('SHADE_DATA_ROOT', '.')), 'Dataset/BACKUP/10Experiments/3DGloBFP'),
        "CMAB":     os.path.join(os.environ.get('SHADE_DRIVE_D', os.environ.get('SHADE_DATA_ROOT', '.')), 'Dataset/BACKUP/10Experiments/CMAB'),
        "CNBH":     os.path.join(os.environ.get('SHADE_DRIVE_D', os.environ.get('SHADE_DATA_ROOT', '.')), 'Dataset/BACKUP/10Experiments/CNBH'),
        "GABLE":    os.path.join(os.environ.get('SHADE_DRIVE_D', os.environ.get('SHADE_DATA_ROOT', '.')), 'Dataset/BACKUP/10Experiments/GABLE'),
    },

    # Our preprocessed city-level product. File name is assumed to be {city}.tif,
    # e.g. Buffer\Metrics\61_WGS\WholeYearUnet_84\Aomen.tif.
    #
    # OURS_INPUT_UNIT:
    #   "floor"    : raster values are building floors/layers; height = value * 3 m.
    #   "height_m" : raster values are already building height in metres.
    "OURS_PREPROCESSED_ROOT": os.path.join(os.environ.get('SHADE_DRIVE_H', os.environ.get('SHADE_DATA_ROOT', '.')), 'Buffer/Metrics/61_WGS/WholeYearUnet_84'),
    "OURS_PREPROCESSED_GLOB": "{city}.tif",
    "OURS_PRODUCT_NAME": "Ours",
    "OURS_INPUT_UNIT": "floor",

    # -------------------------------------------------------------------------
    # Output root
    # -------------------------------------------------------------------------
    "OUT_ROOT": os.path.join(os.environ.get('SHADE_DRIVE_D', os.environ.get('SHADE_DATA_ROOT', '.')), 'Dataset/BACKUP/10Experiments/height_product_accuracy_eval_outputs'),

    # If True, existing aligned rasters are reused. Set False to force regeneration.
    "USE_CACHE_ALIGNED_RASTERS": True,

    # -------------------------------------------------------------------------
    # Unit conversion and validity rules
    # -------------------------------------------------------------------------
    "FLOOR_TO_HEIGHT_M": 3.0,
    "MIN_VALID_HEIGHT_M": 0.0,
    "MAX_VALID_HEIGHT_M": 255.0,  # exclude prediction/truth >= this value
    "MIN_SAMPLES_PER_METRIC": 30, # metrics with fewer samples are reported as NaN

    # If True, all products are evaluated only on pixels where truth and all
    # available product predictions are valid in that city. This is stricter and
    # improves product-to-product comparability, but may reduce sample size.
    # Default False: each product uses its own valid prediction mask.
    "USE_COMMON_VALID_MASK_FOR_PRODUCTS": False,

    # -------------------------------------------------------------------------
    # Height bins for detailed segment-wise comparison.
    # Intervals are right-closed: (edge_i, edge_{i+1}], except the first starts
    # from > lower edge. Example: 1-3 m includes h=3 m.
    # -------------------------------------------------------------------------
    "HEIGHT_BIN_EDGES_M": [
        1, 3, 6, 9, 12, 15, 18, 21,
        24, 27, 30, 33, 36, 39, 42,
        48, 60, 80, 120, 255
    ],

    # Low/mid/high groups. Implemented as:
    #   Low-rise:  1 <= h <= 21
    #   Mid-rise:  21 < h <= 42
    #   High-rise: h > 42
    "LOW_MAX_M": 21.0,
    "MID_MAX_M": 42.0,

    # -------------------------------------------------------------------------
    # Resampling rules when aligning rasters to the truth grid
    # -------------------------------------------------------------------------
    # For continuous height products. Use "bilinear" if products are on different
    # grids/resolutions; "near" gives a strict nearest-neighbour comparison.
    "HEIGHT_PRODUCT_RESAMPLE": "near",
    # For floor/layer products. Keep nearest-neighbour because layer number is discrete.
    "FLOOR_PRODUCT_RESAMPLE": "near",

    # -------------------------------------------------------------------------
    # Plot settings
    # -------------------------------------------------------------------------
    "PLOT_METRICS": ["RMSE", "MAE", "Bias", "R", "nRMSE"],
    "PLOT_FORMATS": ["png", "pdf"],
    "DPI": 300,
    "FIGSIZE_BIN_PANEL": (18, 10),
    "FONT_FAMILY": "Times New Roman",

    # Optional city filter. Leave empty to run all truth rasters.
    # Example: ["Aomen", "Beijing"]
    "CITY_WHITELIST": [],
}

# GDAL config: safer handling of Chinese/Windows paths and many files.
gdal.UseExceptions()
gdal.SetConfigOption("GDAL_FILENAME_IS_UTF8", "YES")
gdal.SetConfigOption("SHAPE_ENCODING", "UTF-8")
gdal.SetConfigOption("GDAL_NUM_THREADS", "ALL_CPUS")
gdal.SetConfigOption("CHECK_DISK_FREE_SPACE", "FALSE")


# =============================================================================
# 1. Utility functions: paths, raster metadata, coordinate transforms
# =============================================================================

def ensure_dir(path: str | Path) -> str:
    path = str(path)
    os.makedirs(path, exist_ok=True)
    return path


def sanitize_name(name: str) -> str:
    """Make a file-system-safe city name for temporary outputs."""
    return re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", name)


def list_truth_rasters(truth_dir: str, city_whitelist: Sequence[str]) -> List[str]:
    paths = sorted(glob.glob(os.path.join(truth_dir, "*.tif")))
    if city_whitelist:
        white = {str(x) for x in city_whitelist}
        paths = [p for p in paths if Path(p).stem in white]
    if not paths:
        raise FileNotFoundError(f"No truth .tif files found in: {truth_dir}")
    return paths


def open_ds(path: str, mode: int = gdal.GA_ReadOnly) -> gdal.Dataset:
    ds = gdal.Open(path, mode)
    if ds is None:
        raise RuntimeError(f"Cannot open raster: {path}")
    return ds


def get_srs_wkt(ds: gdal.Dataset) -> str:
    wkt = ds.GetProjection()
    if not wkt:
        raise RuntimeError("Raster has empty projection. Please assign CRS first.")
    return wkt


def raster_bounds(ds: gdal.Dataset) -> Tuple[float, float, float, float]:
    """Return bounds as (xmin, ymin, xmax, ymax), robust to negative y pixel size."""
    gt = ds.GetGeoTransform()
    w, h = ds.RasterXSize, ds.RasterYSize
    corners = [
        (0, 0), (w, 0), (0, h), (w, h)
    ]
    xs, ys = [], []
    for px, py in corners:
        x = gt[0] + px * gt[1] + py * gt[2]
        y = gt[3] + px * gt[4] + py * gt[5]
        xs.append(x); ys.append(y)
    return min(xs), min(ys), max(xs), max(ys)


def srs_from_wkt(wkt: str) -> osr.SpatialReference:
    srs = osr.SpatialReference()
    srs.ImportFromWkt(wkt)
    # Prevent GDAL 3 axis-order surprises.
    try:
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    except Exception:
        pass
    return srs


def same_srs(wkt1: str, wkt2: str) -> bool:
    s1, s2 = srs_from_wkt(wkt1), srs_from_wkt(wkt2)
    try:
        return bool(s1.IsSame(s2))
    except Exception:
        return wkt1 == wkt2


def transform_bounds(
    bounds: Tuple[float, float, float, float],
    src_wkt: str,
    dst_wkt: str,
) -> Tuple[float, float, float, float]:
    """Transform a bbox to another CRS using its four corners."""
    if same_srs(src_wkt, dst_wkt):
        return bounds
    src_srs, dst_srs = srs_from_wkt(src_wkt), srs_from_wkt(dst_wkt)
    ct = osr.CoordinateTransformation(src_srs, dst_srs)
    xmin, ymin, xmax, ymax = bounds
    pts = [(xmin, ymin), (xmin, ymax), (xmax, ymin), (xmax, ymax)]
    xs, ys = [], []
    for x, y in pts:
        tx, ty, _ = ct.TransformPoint(float(x), float(y))
        xs.append(tx); ys.append(ty)
    return min(xs), min(ys), max(xs), max(ys)


def bbox_intersects(a: Tuple[float, float, float, float],
                    b: Tuple[float, float, float, float],
                    eps: float = 1e-12) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 + eps or bx2 <= ax1 + eps or ay2 <= by1 + eps or by2 <= ay1 + eps)


def read_array_float(path: str, band_index: int = 1) -> Tuple[np.ndarray, Optional[float]]:
    ds = open_ds(path)
    band = ds.GetRasterBand(band_index)
    arr = band.ReadAsArray().astype(np.float32)
    nodata = band.GetNoDataValue()
    if nodata is not None:
        arr[np.isclose(arr, nodata)] = np.nan
    # Remove common extreme placeholders.
    arr[~np.isfinite(arr)] = np.nan
    ds = None
    return arr, nodata


def copy_georef_from_match(match_ds: gdal.Dataset, out_path: str, arr: np.ndarray,
                           nodata: float = -9999.0, dtype=gdal.GDT_Float32) -> None:
    driver = gdal.GetDriverByName("GTiff")
    h, w = arr.shape
    out_ds = driver.Create(
        out_path, w, h, 1, dtype,
        options=["TILED=YES", "COMPRESS=LZW", "BIGTIFF=IF_SAFER"]
    )
    out_ds.SetGeoTransform(match_ds.GetGeoTransform())
    out_ds.SetProjection(match_ds.GetProjection())
    band = out_ds.GetRasterBand(1)
    band.SetNoDataValue(nodata)
    out_arr = np.where(np.isfinite(arr), arr, nodata).astype(np.float32)
    band.WriteArray(out_arr)
    band.FlushCache()
    out_ds.FlushCache()
    out_ds = None


# =============================================================================
# 2. Tile index and raster alignment
# =============================================================================

@dataclass
class TileRecord:
    path: str
    bounds: Tuple[float, float, float, float]
    srs_wkt: str


@dataclass
class TileIndex:
    records: List[TileRecord] = field(default_factory=list)

    @classmethod
    def build(cls, tile_root: str, pattern: str) -> "TileIndex":
        search_path = os.path.join(tile_root, pattern)
        paths = sorted(glob.glob(search_path))
        if not paths:
            raise FileNotFoundError(f"No our NoS tiles found: {search_path}")
        records: List[TileRecord] = []
        print(f"[INFO] Building tile index for {len(paths)} NoS tiles...")
        for i, p in enumerate(paths, 1):
            try:
                ds = open_ds(p)
                records.append(TileRecord(
                    path=p,
                    bounds=raster_bounds(ds),
                    srs_wkt=get_srs_wkt(ds),
                ))
                ds = None
            except Exception as exc:
                print(f"[WARN] Skip unreadable tile: {p} | {exc}")
            if i % 500 == 0:
                print(f"  indexed {i}/{len(paths)} tiles")
        print(f"[INFO] Tile index ready: {len(records)} valid tiles.")
        return cls(records=records)

    def query(self, target_bounds: Tuple[float, float, float, float],
              target_srs_wkt: str) -> List[str]:
        matched = []
        for rec in self.records:
            try:
                tb = transform_bounds(rec.bounds, rec.srs_wkt, target_srs_wkt)
                if bbox_intersects(tb, target_bounds):
                    matched.append(rec.path)
            except Exception as exc:
                print(f"[WARN] Failed to test tile overlap: {rec.path} | {exc}")
        return matched


def align_raster_to_match(
    src_path: str,
    match_ds: gdal.Dataset,
    out_path: str,
    resample_alg: str,
    src_nodata: Optional[float] = None,
    dst_nodata: float = -9999.0,
    output_type=gdal.GDT_Float32,
) -> str:
    """Warp src raster exactly to the grid of match_ds."""
    if os.path.exists(out_path):
        os.remove(out_path)

    bounds = raster_bounds(match_ds)
    xmin, ymin, xmax, ymax = bounds
    width, height = match_ds.RasterXSize, match_ds.RasterYSize
    dst_srs = get_srs_wkt(match_ds)

    warp_kwargs = dict(
        format="GTiff",
        outputBounds=(xmin, ymin, xmax, ymax),
        width=width,
        height=height,
        dstSRS=dst_srs,
        resampleAlg=resample_alg,
        dstNodata=dst_nodata,
        outputType=output_type,
        multithread=True,
        creationOptions=["TILED=YES", "COMPRESS=LZW", "BIGTIFF=IF_SAFER"],
        warpOptions=["NUM_THREADS=ALL_CPUS"],
    )
    if src_nodata is not None:
        warp_kwargs["srcNodata"] = src_nodata

    ds_out = gdal.Warp(out_path, src_path, **warp_kwargs)
    if ds_out is None:
        raise RuntimeError(f"gdal.Warp failed: {src_path} -> {out_path}")
    ds_out.FlushCache()
    ds_out = None
    return out_path


def align_ours_tiles_to_city(
    city_name: str,
    match_ds: gdal.Dataset,
    tile_index: TileIndex,
    aligned_dir: str,
    tmp_dir: str,
    use_cache: bool,
    resample_alg: str,
) -> Optional[str]:
    """Find overlapping CBRA_NoS tiles, build VRT, and align to truth grid."""
    city_safe = sanitize_name(city_name)
    out_path = os.path.join(aligned_dir, f"{city_safe}_ours_NoS_aligned_to_truth.tif")
    if use_cache and os.path.exists(out_path):
        return out_path

    target_bounds = raster_bounds(match_ds)
    target_srs_wkt = get_srs_wkt(match_ds)
    tiles = tile_index.query(target_bounds, target_srs_wkt)
    if not tiles:
        print(f"[WARN] {city_name}: no overlapping CBRA_NoS tiles found.")
        return None

    vrt_path = os.path.join(tmp_dir, f"{city_safe}_ours_NoS_source.vrt")
    if os.path.exists(vrt_path):
        os.remove(vrt_path)
    vrt = gdal.BuildVRT(vrt_path, tiles, options=gdal.BuildVRTOptions(resampleAlg="nearest"))
    if vrt is None:
        raise RuntimeError(f"BuildVRT failed for {city_name}")
    vrt.FlushCache()
    vrt = None

    try:
        return align_raster_to_match(
            src_path=vrt_path,
            match_ds=match_ds,
            out_path=out_path,
            resample_alg=resample_alg,
            src_nodata=None,
            dst_nodata=-9999.0,
            output_type=gdal.GDT_Float32,
        )
    finally:
        # The temporary VRT is removed by default.
        try:
            os.remove(vrt_path)
        except Exception:
            pass


def find_city_product_raster(
    product_root: str,
    city_name: str,
    file_template: str = "{city}.tif",
) -> Optional[str]:
    """
    Find product file for a city.

    Priority:
    1) file_template formatted with city name, e.g. "{city}.tif";
    2) direct {city}.tif;
    3) fuzzy match {city}*.tif.
    """
    if file_template:
        try:
            direct = os.path.join(product_root, file_template.format(city=city_name))
            if os.path.exists(direct):
                return direct
        except Exception:
            pass

    direct = os.path.join(product_root, f"{city_name}.tif")
    if os.path.exists(direct):
        return direct

    # Fuzzy fallback: sometimes product names have suffixes.
    candidates = sorted(glob.glob(os.path.join(product_root, f"{city_name}*.tif")))
    if candidates:
        return candidates[0]
    return None


def align_city_height_product(
    product_name: str,
    product_path: str,
    city_name: str,
    match_ds: gdal.Dataset,
    aligned_dir: str,
    use_cache: bool,
    resample_alg: str,
) -> str:
    city_safe = sanitize_name(city_name)
    prod_safe = sanitize_name(product_name)
    out_path = os.path.join(aligned_dir, f"{city_safe}_{prod_safe}_height_aligned_to_truth.tif")
    if use_cache and os.path.exists(out_path):
        return out_path

    src_ds = open_ds(product_path)
    src_nodata = src_ds.GetRasterBand(1).GetNoDataValue()
    src_ds = None
    return align_raster_to_match(
        src_path=product_path,
        match_ds=match_ds,
        out_path=out_path,
        resample_alg=resample_alg,
        src_nodata=src_nodata,
        dst_nodata=-9999.0,
        output_type=gdal.GDT_Float32,
    )


# =============================================================================
# 3. Metric accumulator
# =============================================================================

@dataclass
class MetricAccumulator:
    n: int = 0
    sum_y: float = 0.0
    sum_p: float = 0.0
    sum_y2: float = 0.0
    sum_p2: float = 0.0
    sum_yp: float = 0.0
    sum_err: float = 0.0
    sum_abs_err: float = 0.0
    sum_sq_err: float = 0.0
    sum_abs_pct_err: float = 0.0

    def update(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        y = np.asarray(y_true, dtype=np.float64).ravel()
        p = np.asarray(y_pred, dtype=np.float64).ravel()
        if y.size == 0:
            return
        err = p - y
        self.n += int(y.size)
        self.sum_y += float(np.sum(y))
        self.sum_p += float(np.sum(p))
        self.sum_y2 += float(np.sum(y * y))
        self.sum_p2 += float(np.sum(p * p))
        self.sum_yp += float(np.sum(y * p))
        self.sum_err += float(np.sum(err))
        self.sum_abs_err += float(np.sum(np.abs(err)))
        self.sum_sq_err += float(np.sum(err * err))
        # y should be > 0 after filtering, but keep it safe.
        self.sum_abs_pct_err += float(np.sum(np.abs(err) / np.maximum(np.abs(y), 1e-12)))

    def to_metrics(self, min_n: int = 30) -> Dict[str, float]:
        if self.n == 0:
            return {
                "n": 0, "MeanTruth": np.nan, "MeanPred": np.nan,
                "RMSE": np.nan, "MAE": np.nan, "Bias": np.nan,
                "R": np.nan, "R2": np.nan, "nRMSE": np.nan, "MAPE_pct": np.nan,
            }
        mean_y = self.sum_y / self.n
        mean_p = self.sum_p / self.n
        if self.n < min_n:
            return {
                "n": self.n, "MeanTruth": mean_y, "MeanPred": mean_p,
                "RMSE": np.nan, "MAE": np.nan, "Bias": np.nan,
                "R": np.nan, "R2": np.nan, "nRMSE": np.nan, "MAPE_pct": np.nan,
            }
        rmse = math.sqrt(max(self.sum_sq_err / self.n, 0.0))
        mae = self.sum_abs_err / self.n
        bias = self.sum_err / self.n
        mape = 100.0 * self.sum_abs_pct_err / self.n
        nrmse = rmse / mean_y if abs(mean_y) > 1e-12 else np.nan

        # Pearson correlation from sums.
        var_y = self.sum_y2 - (self.sum_y * self.sum_y) / self.n
        var_p = self.sum_p2 - (self.sum_p * self.sum_p) / self.n
        cov = self.sum_yp - (self.sum_y * self.sum_p) / self.n
        if var_y > 0 and var_p > 0:
            r = cov / math.sqrt(var_y * var_p)
            r = max(min(r, 1.0), -1.0)
            r2 = r * r
        else:
            r, r2 = np.nan, np.nan

        return {
            "n": self.n,
            "MeanTruth": mean_y,
            "MeanPred": mean_p,
            "RMSE": rmse,
            "MAE": mae,
            "Bias": bias,
            "R": r,
            "R2": r2,
            "nRMSE": nrmse,
            "MAPE_pct": mape,
        }


def valid_height_mask(arr_h: np.ndarray, min_h: float, max_h: float) -> np.ndarray:
    return np.isfinite(arr_h) & (arr_h > min_h) & (arr_h < max_h)


def bin_labels_from_edges(edges: Sequence[float]) -> List[str]:
    labels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        # Avoid noisy .0 in labels.
        def fmt(x):
            return str(int(x)) if float(x).is_integer() else str(x)
        labels.append(f"{fmt(lo)}-{fmt(hi)}")
    return labels


def height_bin_masks(y_true_h: np.ndarray, edges: Sequence[float]) -> List[Tuple[str, np.ndarray]]:
    labels = bin_labels_from_edges(edges)
    results = []
    for idx, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        # First bin includes values > lo and <= hi; because min valid h > 0,
        # buildings with h=3 m fall into 1-3 m.
        mask = (y_true_h > lo) & (y_true_h <= hi)
        results.append((labels[idx], mask))
    return results


def height_group_masks(y_true_h: np.ndarray, low_max: float, mid_max: float) -> List[Tuple[str, np.ndarray]]:
    return [
        (f"Low-rise_1-{int(low_max)}m", (y_true_h >= 1.0) & (y_true_h <= low_max)),
        (f"Mid-rise_{int(low_max)}-{int(mid_max)}m", (y_true_h > low_max) & (y_true_h <= mid_max)),
        (f"High-rise_gt{int(mid_max)}m", y_true_h > mid_max),
    ]


def update_acc_by_masks(
    acc_dict: Dict[Tuple[str, str], MetricAccumulator],
    product: str,
    y_true_h: np.ndarray,
    y_pred_h: np.ndarray,
    valid: np.ndarray,
    mask_items: Iterable[Tuple[str, np.ndarray]],
) -> None:
    for label, group_mask in mask_items:
        m = valid & group_mask
        if not np.any(m):
            continue
        key = (product, label)
        if key not in acc_dict:
            acc_dict[key] = MetricAccumulator()
        acc_dict[key].update(y_true_h[m], y_pred_h[m])


# =============================================================================
# 4. Output tables and plotting
# =============================================================================

def accum_dict_to_df(
    acc_dict: Dict[Tuple[str, str], MetricAccumulator],
    key2_cols: Tuple[str, str],
    min_n: int,
) -> pd.DataFrame:
    rows = []
    col1, col2 = key2_cols
    for (k1, k2), acc in sorted(acc_dict.items(), key=lambda x: (x[0][0], x[0][1])):
        row = {col1: k1, col2: k2}
        row.update(acc.to_metrics(min_n=min_n))
        rows.append(row)
    return pd.DataFrame(rows)


def save_tables(out_root: str, tables: Dict[str, pd.DataFrame]) -> None:
    table_dir = ensure_dir(os.path.join(out_root, "tables"))
    for name, df in tables.items():
        csv_path = os.path.join(table_dir, f"{name}.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"[SAVE] {csv_path}")
    # Optional Excel workbook.
    xlsx_path = os.path.join(table_dir, "building_height_accuracy_summary.xlsx")
    try:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            for name, df in tables.items():
                # Excel sheet names <=31 chars.
                sheet = re.sub(r"[^0-9A-Za-z_\u4e00-\u9fff]", "_", name)[:31]
                df.to_excel(writer, sheet_name=sheet, index=False)
        print(f"[SAVE] {xlsx_path}")
    except Exception as exc:
        print(f"[WARN] Failed to save Excel workbook; CSV files are still saved. {exc}")


def reorder_bin_df(df: pd.DataFrame, labels: List[str]) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    cat = pd.CategoricalDtype(categories=labels, ordered=True)
    df["HeightBin"] = df["HeightBin"].astype(cat)
    return df.sort_values(["Product", "HeightBin"])


def group_labels(low_max: float, mid_max: float) -> List[str]:
    return [
        f"Low-rise_1-{int(low_max)}m",
        f"Mid-rise_{int(low_max)}-{int(mid_max)}m",
        f"High-rise_gt{int(mid_max)}m",
    ]


def reorder_group_df(df: pd.DataFrame, low_max: float, mid_max: float) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    labels = group_labels(low_max, mid_max)
    cat = pd.CategoricalDtype(categories=labels, ordered=True)
    df["HeightGroup"] = df["HeightGroup"].astype(cat)
    return df.sort_values(["Product", "HeightGroup"])


def plot_metric_panels_by_height_bin(
    df_bin: pd.DataFrame,
    labels: List[str],
    products: Sequence[str],
    plot_metrics: Sequence[str],
    out_dir: str,
    cfg: Dict,
) -> None:
    if df_bin.empty:
        print("[WARN] Empty height-bin table; skip plots.")
        return
    ensure_dir(out_dir)
    plt.rcParams["font.family"] = cfg["FONT_FAMILY"]
    plt.rcParams["axes.unicode_minus"] = False

    x = np.arange(len(labels))
    n_metrics = len(plot_metrics)
    ncols = min(3, n_metrics)
    nrows = int(math.ceil(n_metrics / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=cfg["FIGSIZE_BIN_PANEL"], squeeze=False)
    axes_flat = axes.ravel()

    for ax_idx, metric in enumerate(plot_metrics):
        ax = axes_flat[ax_idx]
        for product in products:
            sub = df_bin[df_bin["Product"] == product].copy()
            # Build full y array to preserve missing bins.
            y_map = dict(zip(sub["HeightBin"].astype(str), sub[metric]))
            n_map = dict(zip(sub["HeightBin"].astype(str), sub["n"]))
            y = np.array([y_map.get(lbl, np.nan) for lbl in labels], dtype=float)
            ax.plot(x, y, marker="o", linewidth=1.8, markersize=4.5, label=product)
            # Annotate very small-sample bins lightly by not adding text; n is in CSV.
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.6) if metric.lower() == "bias" else None
        ax.set_title(metric, fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
        ax.grid(True, axis="both", linestyle="-", alpha=0.25)
        if metric == "R":
            ax.set_ylim(-1.02, 1.02)
        elif metric == "R2":
            ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Truth building height bin (m)")
        ax.set_ylabel(metric)

    for j in range(n_metrics, len(axes_flat)):
        axes_flat[j].axis("off")

    handles, legend_labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=min(len(products), 5), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Building-height product accuracy by truth-height bins", fontsize=15, fontweight="bold", y=1.055)
    fig.tight_layout(rect=(0, 0, 1, 0.98))

    for fmt in cfg["PLOT_FORMATS"]:
        out_path = os.path.join(out_dir, f"height_bin_accuracy_metric_panels.{fmt}")
        fig.savefig(out_path, dpi=cfg["DPI"], bbox_inches="tight")
        print(f"[SAVE] {out_path}")
    plt.close(fig)


def plot_low_mid_high_bars(
    df_group: pd.DataFrame,
    products: Sequence[str],
    out_dir: str,
    cfg: Dict,
) -> None:
    if df_group.empty:
        return
    ensure_dir(out_dir)
    plt.rcParams["font.family"] = cfg["FONT_FAMILY"]
    plt.rcParams["axes.unicode_minus"] = False

    metrics = ["RMSE", "MAE", "Bias", "R"]
    groups = list(df_group["HeightGroup"].drop_duplicates())
    x = np.arange(len(groups))
    width = 0.8 / max(len(products), 1)

    for metric in metrics:
        fig, ax = plt.subplots(figsize=(10, 5))
        for i, product in enumerate(products):
            sub = df_group[df_group["Product"] == product]
            y_map = dict(zip(sub["HeightGroup"], sub[metric]))
            y = np.array([y_map.get(g, np.nan) for g in groups], dtype=float)
            ax.bar(x + (i - (len(products)-1)/2) * width, y, width=width, label=product)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.6) if metric.lower() == "bias" else None
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=15, ha="right")
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} by low/mid/high truth-height groups")
        ax.grid(True, axis="y", linestyle="-", alpha=0.25)
        ax.legend(frameon=False, ncol=min(len(products), 5))
        fig.tight_layout()
        for fmt in cfg["PLOT_FORMATS"]:
            out_path = os.path.join(out_dir, f"low_mid_high_{metric}.{fmt}")
            fig.savefig(out_path, dpi=cfg["DPI"], bbox_inches="tight")
            print(f"[SAVE] {out_path}")
        plt.close(fig)


# =============================================================================
# 5. Main evaluation workflow
# =============================================================================

def evaluate_one_city(
    truth_path: str,
    cfg: Dict,
    dirs: Dict[str, str],
    global_overall_acc: Dict[Tuple[str, str], MetricAccumulator],
    global_bin_acc: Dict[Tuple[str, str], MetricAccumulator],
    global_group_acc: Dict[Tuple[str, str], MetricAccumulator],
    city_rows: List[Dict],
) -> None:
    city_name = Path(truth_path).stem
    print(f"\n[INFO] === Processing city: {city_name} ===")

    match_ds = open_ds(truth_path)
    truth_floor, _ = read_array_float(truth_path)
    truth_h = truth_floor * float(cfg["FLOOR_TO_HEIGHT_M"])
    gt_valid = valid_height_mask(truth_h, cfg["MIN_VALID_HEIGHT_M"], cfg["MAX_VALID_HEIGHT_M"])

    if not np.any(gt_valid):
        print(f"[WARN] {city_name}: no valid truth pixels after filtering; skip city.")
        match_ds = None
        return

    # -------------------------------------------------------------------------
    # Align all products to truth grid and read height arrays.
    # -------------------------------------------------------------------------
    product_height_arrays: Dict[str, np.ndarray] = {}

    # Other published height products.
    for product_name, product_root in cfg["PRODUCT_ROOTS_HEIGHT_M"].items():
        src = find_city_product_raster(product_root, city_name)
        if src is None:
            print(f"[WARN] {city_name}: missing product raster for {product_name}; skip this product.")
            continue
        try:
            aligned = align_city_height_product(
                product_name=product_name,
                product_path=src,
                city_name=city_name,
                match_ds=match_ds,
                aligned_dir=dirs["aligned_products"],
                use_cache=cfg["USE_CACHE_ALIGNED_RASTERS"],
                resample_alg=cfg["HEIGHT_PRODUCT_RESAMPLE"],
            )
            arr_h, _ = read_array_float(aligned)
            product_height_arrays[product_name] = arr_h
        except Exception as exc:
            print(f"[WARN] {city_name}: failed to align/read {product_name}: {exc}")

    # Our preprocessed city-level product.
    try:
        ours_src = find_city_product_raster(
            cfg["OURS_PREPROCESSED_ROOT"],
            city_name,
            cfg.get("OURS_PREPROCESSED_GLOB", "{city}.tif"),
        )
        if ours_src is None:
            print(f"[WARN] {city_name}: missing preprocessed Ours raster.")
        else:
            ours_unit = str(cfg.get("OURS_INPUT_UNIT", "floor")).lower().strip()
            if ours_unit in {"floor", "floors", "layer", "layers", "nos", "no_s"}:
                ours_resample = cfg["FLOOR_PRODUCT_RESAMPLE"]
            elif ours_unit in {"height", "height_m", "m", "meter", "metre"}:
                ours_resample = cfg["HEIGHT_PRODUCT_RESAMPLE"]
            else:
                raise ValueError(
                    f"Unknown OURS_INPUT_UNIT={cfg.get('OURS_INPUT_UNIT')}. "
                    "Use 'floor' or 'height_m'."
                )

            aligned = align_city_height_product(
                product_name=cfg["OURS_PRODUCT_NAME"],
                product_path=ours_src,
                city_name=city_name,
                match_ds=match_ds,
                aligned_dir=dirs["aligned_ours"],
                use_cache=cfg["USE_CACHE_ALIGNED_RASTERS"],
                resample_alg=ours_resample,
            )
            ours_arr, _ = read_array_float(aligned)

            if ours_unit in {"floor", "floors", "layer", "layers", "nos", "no_s"}:
                ours_h = ours_arr * float(cfg["FLOOR_TO_HEIGHT_M"])
            else:
                ours_h = ours_arr

            product_height_arrays[cfg["OURS_PRODUCT_NAME"]] = ours_h

            # Also save aligned Ours height raster for visual checking.
            height_out = os.path.join(
                dirs["aligned_ours"],
                f"{sanitize_name(city_name)}_ours_height_m_aligned_to_truth.tif"
            )
            if (not cfg["USE_CACHE_ALIGNED_RASTERS"]) or (not os.path.exists(height_out)):
                copy_georef_from_match(match_ds, height_out, ours_h, nodata=-9999.0)

    except Exception as exc:
        print(f"[WARN] {city_name}: failed to align/read preprocessed Ours product: {exc}")

    match_ds = None

    if not product_height_arrays:
        print(f"[WARN] {city_name}: no product predictions available; skip metrics.")
        return

    # Optional common valid mask across products.
    common_valid = gt_valid.copy()
    if cfg["USE_COMMON_VALID_MASK_FOR_PRODUCTS"]:
        for arr_h in product_height_arrays.values():
            common_valid &= valid_height_mask(arr_h, cfg["MIN_VALID_HEIGHT_M"], cfg["MAX_VALID_HEIGHT_M"])
        if not np.any(common_valid):
            print(f"[WARN] {city_name}: common valid mask is empty; skip city.")
            return

    bin_items = height_bin_masks(truth_h, cfg["HEIGHT_BIN_EDGES_M"])
    group_items = height_group_masks(truth_h, cfg["LOW_MAX_M"], cfg["MID_MAX_M"])

    for product_name, pred_h in product_height_arrays.items():
        pred_valid = valid_height_mask(pred_h, cfg["MIN_VALID_HEIGHT_M"], cfg["MAX_VALID_HEIGHT_M"])
        valid = common_valid if cfg["USE_COMMON_VALID_MASK_FOR_PRODUCTS"] else (gt_valid & pred_valid)
        n_valid = int(np.sum(valid))
        if n_valid == 0:
            print(f"[WARN] {city_name} - {product_name}: no valid paired pixels.")
            continue

        # City-level metrics.
        city_acc = MetricAccumulator()
        city_acc.update(truth_h[valid], pred_h[valid])
        city_metric = city_acc.to_metrics(min_n=cfg["MIN_SAMPLES_PER_METRIC"])
        row = {"City": city_name, "Product": product_name}
        row.update(city_metric)
        city_rows.append(row)

        # Global product-level overall metrics; use second key "Overall".
        key = (product_name, "Overall")
        if key not in global_overall_acc:
            global_overall_acc[key] = MetricAccumulator()
        global_overall_acc[key].update(truth_h[valid], pred_h[valid])

        # Global product-level metrics by truth-height detailed bins.
        update_acc_by_masks(
            acc_dict=global_bin_acc,
            product=product_name,
            y_true_h=truth_h,
            y_pred_h=pred_h,
            valid=valid,
            mask_items=bin_items,
        )

        # Global product-level metrics by low/mid/high groups.
        update_acc_by_masks(
            acc_dict=global_group_acc,
            product=product_name,
            y_true_h=truth_h,
            y_pred_h=pred_h,
            valid=valid,
            mask_items=group_items,
        )

        print(f"[OK] {city_name} - {product_name}: valid paired pixels = {n_valid:,}")


def main() -> None:
    cfg = CONFIG
    out_root = ensure_dir(cfg["OUT_ROOT"])
    dirs = {
        "aligned_products": ensure_dir(os.path.join(out_root, "aligned_products_to_truth_grid")),
        "aligned_ours": ensure_dir(os.path.join(out_root, "aligned_ours_preprocessed_to_truth_grid")),
        "tmp": ensure_dir(os.path.join(out_root, "_tmp")),
        "plots": ensure_dir(os.path.join(out_root, "plots")),
    }

    print("[INFO] Configuration:")
    for k, v in cfg.items():
        if k != "PRODUCT_ROOTS_HEIGHT_M":
            print(f"  {k}: {v}")
    print("  PRODUCT_ROOTS_HEIGHT_M:")
    for k, v in cfg["PRODUCT_ROOTS_HEIGHT_M"].items():
        print(f"    {k}: {v}")

    truth_paths = list_truth_rasters(cfg["TRUTH_DIR"], cfg["CITY_WHITELIST"])
    print(f"[INFO] Found {len(truth_paths)} city truth rasters.")

    global_overall_acc: Dict[Tuple[str, str], MetricAccumulator] = {}
    global_bin_acc: Dict[Tuple[str, str], MetricAccumulator] = {}
    global_group_acc: Dict[Tuple[str, str], MetricAccumulator] = {}
    city_rows: List[Dict] = []

    failed: List[Tuple[str, str]] = []
    for idx, truth_path in enumerate(truth_paths, 1):
        print(f"\n[INFO] Progress: {idx}/{len(truth_paths)}")
        try:
            evaluate_one_city(
                truth_path=truth_path,
                cfg=cfg,
                dirs=dirs,
                global_overall_acc=global_overall_acc,
                global_bin_acc=global_bin_acc,
                global_group_acc=global_group_acc,
                city_rows=city_rows,
            )
        except Exception as exc:
            city = Path(truth_path).stem
            failed.append((city, str(exc)))
            print(f"[ERROR] Failed city {city}: {exc}")

    # -------------------------------------------------------------------------
    # Convert accumulators to output tables.
    # -------------------------------------------------------------------------
    min_n = cfg["MIN_SAMPLES_PER_METRIC"]
    df_city = pd.DataFrame(city_rows)
    df_overall = accum_dict_to_df(global_overall_acc, ("Product", "Scope"), min_n=min_n)
    df_bin = accum_dict_to_df(global_bin_acc, ("Product", "HeightBin"), min_n=min_n)
    df_group = accum_dict_to_df(global_group_acc, ("Product", "HeightGroup"), min_n=min_n)

    bin_labels = bin_labels_from_edges(cfg["HEIGHT_BIN_EDGES_M"])
    df_bin = reorder_bin_df(df_bin, bin_labels)
    df_group = reorder_group_df(df_group, cfg["LOW_MAX_M"], cfg["MID_MAX_M"])

    # Product order: input products first, ours last.
    products = list(cfg["PRODUCT_ROOTS_HEIGHT_M"].keys()) + [cfg["OURS_PRODUCT_NAME"]]
    # Keep only products actually present in outputs.
    products = [p for p in products if (not df_overall.empty and p in set(df_overall["Product"]))]

    df_failed = pd.DataFrame(failed, columns=["City", "Error"])

    save_tables(out_root, {
        "city_product_metrics": df_city,
        "overall_product_metrics": df_overall,
        "height_bin_product_metrics": df_bin,
        "low_mid_high_product_metrics": df_group,
        "failed_cities": df_failed,
    })

    # -------------------------------------------------------------------------
    # Plots.
    # -------------------------------------------------------------------------
    plot_metric_panels_by_height_bin(
        df_bin=df_bin,
        labels=bin_labels,
        products=products,
        plot_metrics=cfg["PLOT_METRICS"],
        out_dir=dirs["plots"],
        cfg=cfg,
    )
    plot_low_mid_high_bars(
        df_group=df_group,
        products=products,
        out_dir=dirs["plots"],
        cfg=cfg,
    )

    # Clean temporary folder if empty.
    try:
        if not os.listdir(dirs["tmp"]):
            os.rmdir(dirs["tmp"])
    except Exception:
        pass

    print("\n[DONE] Building-height product accuracy evaluation finished.")
    print(f"[DONE] Outputs saved to: {out_root}")


if __name__ == "__main__":
    main()
